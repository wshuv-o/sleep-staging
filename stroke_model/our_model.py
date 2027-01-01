import copy
from functools import wraps
import json
import os
from pathlib import Path
import sys

import torch
from torch import nn

from braindecode.models import SleepFMStager
from braindecode.models.sleepfm import _check_mask, check_ch_mask, deprecated_forward_kwargs


class PerModSleepFMStager(SleepFMStager):

    @wraps(SleepFMStager.__init__)
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.extra_patch_embeddings = nn.ModuleList(
            copy.deepcopy(self.patch_embedding) for _ in self._modality_sizes[1:]
        )

    @property
    def tokenizers(self):
        return (self.patch_embedding, *self.extra_patch_embeddings)

    @deprecated_forward_kwargs(
        channel_mask=("ch_mask", torch.logical_not),
        old_positional=("channel_mask", "return_features", "temporal_mask"),
    )
    def forward(self, x, return_features=False, temporal_mask=None, ch_mask=None):
        n = self.patch_embedding.patchify.n_patches(x.shape[-1])
        padded = _check_mask(temporal_mask, [x.shape[0], n], x, "temporal_mask")
        real = check_ch_mask(ch_mask, x)
        mask = (~real if real is not None else
                torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device))
        order, sizes = self._channel_order, self._modality_sizes
        signals = x.index_select(1, order).split(sizes, 1)
        masks = mask.index_select(1, order).split(sizes, 1)
        chunk = self.encoder_chunk_patches
        full = (n // chunk) * chunk
        embeddings, missing_groups = [], []
        for tokenizer, signal, group_mask in zip(self.tokenizers, signals, masks, strict=True):
            missing = group_mask.all(1)
            token_mask = None
            if real is not None or padded is not None:
                token_mask = group_mask.unsqueeze(2).expand(-1, -1, n)
                if padded is not None:
                    token_mask = token_mask | padded.unsqueeze(1)
            tokens = tokenizer(signal, token_mask)
            tokens = self.spatial_pooling.per_patch(tokens, group_mask & ~missing[:, None])
            parts = []
            for start, stop, count in ((0, full, n // chunk), (full, n, 1)):
                if start == stop:
                    continue
                b = x.shape[0] * count
                key_mask = None
                if padded is not None:
                    p = padded[:, start:stop].reshape(b, -1)
                    key_mask = p & ~p.all(1, keepdim=True)
                part = tokens[:, start:stop].reshape(b, -1, tokens.size(-1))
                part = self.layer_norm(part + self.positional_encoding[:, :part.size(1)])
                part = self.transformer_encoder(part, src_key_padding_mask=key_mask)
                parts.append(part.reshape(x.size(0), -1, part.size(-1)))
            empty = missing[:, None].expand(-1, n)
            if padded is not None:
                empty = empty | padded
            embeddings.append(torch.cat(parts, dim=1).masked_fill(empty[..., None], 0.))
            missing_groups.append(missing)
        while len(embeddings) < 4:
            embeddings.append(torch.zeros_like(embeddings[0]))
            missing_groups.append(torch.ones_like(missing_groups[0]))
        features = self.staging_head(torch.stack(embeddings, 1),
                                     torch.stack(missing_groups, 1), padded)
        if return_features:
            return {"features": features, "cls_token": None}
        return self.final_layer(features).transpose(1, 2)


def checkpoint_arch(path):
    file = Path(path).with_name("arch.json")
    if not file.exists():
        return "sfm"
    item = json.loads(file.read_text(encoding="utf-8-sig"))
    arch = item.get("arch") if isinstance(item, dict) else item
    if arch not in ("sfm", "permod"):
        raise ValueError(f"Unknown architecture in {file}: {arch!r}")
    return arch


def scratch_model(path, modality, device):
    arch = checkpoint_arch(path)
    cls = PerModSleepFMStager if arch == "permod" else SleepFMStager
    model = cls(n_chans=14, n_outputs=5, sfreq=128, n_times=20 * 3840,
                channel_modalities=modality).to(device)
    return model, arch

import argparse, json, os, sys, time
import numpy as np, torch, torch.nn as nn
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from run_resp_raw_baseline import FOLDS, SUBJECTS
from run_multichannel_10fold import MM, P7
DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUTDIR = os.environ.get("PSG_OUT", os.path.join(os.path.dirname(HERE), "results", "revision", "runs", "psg"))
NCH, SAMP = 14, 3000
SEQ = {"usleep": 35, "chambon": 20, "blanco": 20, "resnetse14": 20, "seres14": 20, "attnsleep14": 20, "deepsleepnet14": 20, "atbilstm14": 20, "tinysleepnet14": 20, "sleeptransformer14": 21}
BS = {"usleep": 8, "chambon": 16, "blanco": 16, "resnetse14": 16, "seres14": 8, "attnsleep14": 8, "deepsleepnet14": 4, "atbilstm14": 16, "tinysleepnet14": 16, "sleeptransformer14": 16}


def load():
    data = {}
    for sid in SUBJECTS:
        d = np.load(os.path.join(MM, "SN%d.npz" % sid), allow_pickle=True)
        e = np.load(os.path.join(P7, "SN%d.npz" % sid))["x"].astype(np.float32)
        c = np.repeat(d["card"].astype(np.float32), 4, axis=2)[:, :, :SAMP]
        x = np.concatenate([e, c], 1)
        x = (x - x.mean((0, 2), keepdims=True)) / (x.std((0, 2), keepdims=True) + 1e-6)
        y = d["y"].astype(np.int64); assert len(y) == len(x), sid
        data[sid] = (torch.from_numpy(np.nan_to_num(x).astype(np.float16)), y)
    return data


class ChambonCtx(nn.Module):
    def __init__(self):
        super().__init__()
        from braindecode.models import SleepStagerChambon2018
        self.f = SleepStagerChambon2018(n_chans=NCH, sfreq=100, input_window_seconds=30, n_outputs=5, return_feats=True)
        nf = self.f(torch.zeros(2, NCH, SAMP)).shape[-1]
        self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(3 * nf, 5))
    def forward(self, x):
        B, L = x.shape[:2]; e = self.f(x.reshape(B * L, NCH, SAMP)).reshape(B, L, -1)
        p = torch.nn.functional.pad(e.transpose(1, 2), (1, 1), mode="replicate").transpose(1, 2)
        return self.head(torch.cat([p[:, :-2], p[:, 1:-1], p[:, 2:]], -1))


class Blanco(nn.Module):
    def __init__(self):
        super().__init__()
        from braindecode.models import SleepStagerBlanco2020
        self.f = SleepStagerBlanco2020(n_chans=NCH, sfreq=100, input_window_seconds=30, n_outputs=5)
    def forward(self, x):
        B, L = x.shape[:2]; return self.f(x.reshape(B * L, NCH, SAMP)).reshape(B, L, 5)


class USleepW(nn.Module):
    def __init__(self):
        super().__init__()
        from braindecode.models import USleep
        self.f = USleep(n_chans=NCH, sfreq=100, input_window_seconds=30, n_outputs=5)
    def forward(self, x):
        B, L = x.shape[:2]
        o = self.f(x.permute(0, 2, 1, 3).reshape(B, NCH, L * SAMP))
        return o.transpose(1, 2)


def resnetse14():
    from run_recent_baselines import ResNetSELSTM
    m = ResNetSELSTM()
    m.enc[0] = nn.Conv1d(NCH, 32, 49, stride=6, padding=24, bias=False)
    class W(nn.Module):
        def __init__(s): super().__init__(); s.m = m
        def forward(s, x):
            B, L = x.shape[:2]; e = s.m.enc(x.reshape(B * L, NCH, SAMP)).mean(-1).reshape(B, L, -1)
            return s.m.head(s.m.lstm(e)[0])
    return W()


def seres14():
    import run_bose_seresnet as RB
    class W(nn.Module):
        def __init__(s):
            super().__init__(); s.cnn = RB.ResNet(in_channel=NCH)
            s.lstm = nn.LSTM(RB.EMB, RB.HIDDEN, RB.LSTM_LAYERS, dropout=RB.DROPOUT, batch_first=True, bidirectional=True)
            s.head = nn.Sequential(nn.Dropout(RB.DROPOUT), nn.Linear(2 * RB.HIDDEN, 2000), nn.Linear(2000, 200), nn.Linear(200, 5))
        def forward(s, x):
            B, L = x.shape[:2]; e = s.cnn(x.reshape(B * L, NCH, SAMP)).reshape(B, L, -1)
            return s.head(s.lstm(e)[0])
    return W()


def widen(mod):
    for name, v in list(mod.named_modules()):
        if isinstance(v, (nn.Conv1d, nn.Conv2d)) and v.in_channels == 1:
            new = type(v)(NCH, v.out_channels, v.kernel_size, v.stride, v.padding, v.dilation, v.groups, v.bias is not None)
            parent = mod.get_submodule(name.rsplit(".", 1)[0]) if "." in name else mod
            setattr(parent, name.rsplit(".", 1)[-1], new)
    return mod


class PerEpoch(nn.Module):
    def __init__(self, f, four_d=False):
        super().__init__(); self.f, self.four_d = f, four_d
    def forward(self, x):
        B, L = x.shape[:2]; z = x.reshape(B * L, NCH, SAMP)
        return self.f(z.unsqueeze(2) if self.four_d else z).reshape(B, L, 5)


def attnsleep14():
    from braindecode.models import AttnSleep
    return PerEpoch(widen(AttnSleep(n_chans=1, sfreq=100, n_times=SAMP, n_outputs=5)))


def deepsleepnet14():
    from braindecode.models import DeepSleepNet
    return PerEpoch(widen(DeepSleepNet(n_chans=1, sfreq=100, n_times=SAMP, n_outputs=5)), four_d=True)


def atbilstm14():
    from run_recent_baselines import ATBiLSTM
    m = ATBiLSTM(); m.enc[0] = nn.Conv1d(NCH, 64, 49, stride=6, padding=24, bias=False)
    class W(nn.Module):
        def __init__(s): super().__init__(); s.m = m
        def forward(s, x):
            B, L = x.shape[:2]; e = s.m.enc(x.reshape(B * L, NCH, SAMP)).mean(-1).reshape(B, L, -1)
            h, _ = s.m.lstm(e); a = torch.softmax(s.m.att_v(torch.tanh(s.m.att_w(h))), dim=1)
            return s.m.head(torch.cat([h, (a * h).sum(1, keepdim=True).expand_as(h)], -1))
    return W()


class TinySleepNet14(nn.Module):
    def __init__(s):
        super().__init__()
        def cb(i, o, k, st=1): return [nn.Conv1d(i, o, k, st, padding=k // 2, bias=False), nn.BatchNorm1d(o), nn.ReLU()]
        s.cnn = nn.Sequential(*cb(NCH, 128, 50, 6), nn.MaxPool1d(8, 8), nn.Dropout(0.5), *cb(128, 128, 8), *cb(128, 128, 8),
                              *cb(128, 128, 8), nn.MaxPool1d(4, 4), nn.Flatten(), nn.Dropout(0.5))
        nf = s.cnn(torch.zeros(2, NCH, SAMP)).shape[-1]
        s.lstm = nn.LSTM(nf, 128, 1, batch_first=True); s.drop = nn.Dropout(0.5); s.fc = nn.Linear(128, 5)
    def forward(s, x):
        B, L = x.shape[:2]; e = s.cnn(x.reshape(B * L, NCH, SAMP)).reshape(B, L, -1)
        return s.fc(s.drop(s.lstm(e)[0]))


class _PosEnc(nn.Module):
    def __init__(s, d, n=64):
        super().__init__(); pos = torch.arange(n)[:, None]; div = torch.exp(torch.arange(0, d, 2) * (-np.log(10000.0) / d))
        pe = torch.zeros(n, d); pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div); s.register_buffer("pe", pe)
    def forward(s, x): return x + s.pe[: x.shape[1]]


class SleepTransformer14(nn.Module):
    def __init__(s, d=128, blocks=4, heads=8, ff=1024, drop=0.1):
        super().__init__()
        s.register_buffer("win", torch.hamming_window(200, periodic=False))
        s.proj = nn.Linear(NCH * 129, d)
        lay = lambda: nn.TransformerEncoderLayer(d, heads, ff, drop, batch_first=True)
        s.pe1, s.ep = _PosEnc(d), nn.TransformerEncoder(lay(), blocks)
        s.att_w, s.att_v = nn.Linear(d, d), nn.Linear(d, 1, bias=False)
        s.pe2, s.sq = _PosEnc(d), nn.TransformerEncoder(lay(), blocks)
        s.head = nn.Sequential(nn.Linear(d, 1024), nn.ReLU(), nn.Dropout(drop), nn.Linear(1024, 1024), nn.ReLU(), nn.Dropout(drop), nn.Linear(1024, 5))
    def forward(s, x):
        B, L = x.shape[:2]
        with torch.amp.autocast("cuda", enabled=False):
            z = torch.nn.functional.pad(x.reshape(B * L * NCH, SAMP).float(), (0, 56))
            S = torch.stft(z, 256, hop_length=100, win_length=200, window=s.win, center=False, return_complex=True)
            S = torch.log(S.abs() + 1e-6)
        S = S.reshape(B * L, NCH, 129, -1).permute(0, 3, 1, 2).reshape(B * L, S.shape[-1], NCH * 129)
        h = s.ep(s.pe1(s.proj(S)))
        a = torch.softmax(s.att_v(torch.tanh(s.att_w(h))), 1); e = (a * h).sum(1).reshape(B, L, -1)
        return s.head(s.sq(s.pe2(e)))


BUILD = {"usleep": USleepW, "chambon": ChambonCtx, "blanco": Blanco, "resnetse14": resnetse14, "seres14": seres14,
         "attnsleep14": attnsleep14, "deepsleepnet14": deepsleepnet14, "atbilstm14": atbilstm14,
         "tinysleepnet14": TinySleepNet14, "sleeptransformer14": SleepTransformer14}


def starts(n, L, stride):
    if n <= L: return [0]
    s = list(range(0, n - L + 1, stride))
    return s + ([n - L] if s[-1] != n - L else [])


def get(data, s, st, L):
    x, y = data[s]; n = len(y); xs = x[st:st + L]; ys = y[st:st + L]; k = len(ys)
    if k < L:
        xs = torch.cat([xs, torch.zeros(L - k, NCH, SAMP, dtype=xs.dtype)]); ys = np.concatenate([ys, np.full(L - k, -1)])
    return xs, ys


@torch.no_grad()
def probs(model, data, subs, L, bs):
    model.eval(); out = {}
    for s in subs:
        n = len(data[s][1]); acc = np.zeros((n, 5)); cnt = np.zeros(n)
        st = starts(n, L, max(1, L // 2))
        for i in range(0, len(st), bs):
            xb = torch.stack([get(data, s, a, L)[0] for a in st[i:i + bs]]).to(DEV).float()
            with torch.amp.autocast("cuda", enabled=DEV == "cuda"):
                p = torch.softmax(model(xb).float(), -1).cpu().numpy()
            for j, a in enumerate(st[i:i + bs]):
                k = min(L, n - a); acc[a:a + k] += p[j, :k]; cnt[a:a + k] += 1
        out[s] = acc / cnt[:, None]
    return out


def run_fold(name, data, tr, va, te, seed, epochs=30, patience=6):
    torch.manual_seed(seed); np.random.seed(seed)
    L, bs = SEQ[name], BS[name]
    model = BUILD[name]().to(DEV)
    if os.environ.get("PSG_INIT"):
        model.load_state_dict(torch.load(os.path.join(os.environ["PSG_INIT"], name + ".pt"), map_location=DEV))
        print("    init from", os.environ["PSG_INIT"], flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=float(os.environ.get("PSG_LR", "1e-3")), weight_decay=1e-4)
    cnt = np.bincount(np.concatenate([data[s][1] for s in tr]), minlength=5)
    ce = nn.CrossEntropyLoss(weight=torch.tensor((cnt.sum() / np.maximum(cnt, 1)) ** 0.5, dtype=torch.float32, device=DEV), ignore_index=-1)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
    best, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        model.train(); t0 = time.time()
        items = [(s, a) for s in tr for a in starts(len(data[s][1]), L, L)]
        off = np.random.randint(0, L)
        items = [(s, min(a + off, max(0, len(data[s][1]) - L))) for s, a in items]
        perm = np.random.permutation(len(items))
        for i in range(0, len(perm) - bs + 1, bs):
            b = [get(data, *items[j], L) for j in perm[i:i + bs]]
            xb = torch.stack([u[0] for u in b]).to(DEV).float(); yb = torch.tensor(np.stack([u[1] for u in b]), device=DEV)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=DEV == "cuda"):
                loss = ce(model(xb).float().reshape(-1, 5), yb.reshape(-1))
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0); scaler.step(opt); scaler.update()
        pv = probs(model, data, va, L, bs * 2)
        acc = accuracy_score(np.concatenate([data[s][1] for s in va]), np.concatenate([pv[s].argmax(1) for s in va]))
        print("    pass %2d val acc %.4f [%.1f min]" % (ep + 1, acc, (time.time() - t0) / 60), flush=True)
        if acc > best:
            best, bad = acc, 0; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    model.load_state_dict(best_state)
    return probs(model, data, te, L, bs * 2), sum(p.numel() for p in model.parameters())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--folds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--seed", type=int, default=42); a = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)
    if os.path.exists(os.path.join(OUTDIR, "SKIP_" + a.model)): print("skipped: runs elsewhere"); return
    data = load()
    print("%s | %d patients | folds %s | %s" % (a.model, len(data), a.folds, DEV), flush=True); t0 = time.time()
    for fi in a.folds:
        out = os.path.join(OUTDIR, "%s_fold%d.npz" % (a.model, fi))
        if os.path.exists(out): print("  skip fold", fi); continue
        tr_all, te = FOLDS[fi]; rng = np.random.RandomState(100 + fi); tr_all = list(tr_all); rng.shuffle(tr_all)
        nv = max(8, len(tr_all) // 9)
        P, npar = run_fold(a.model, data, tr_all[nv:], tr_all[:nv], te, a.seed)
        yt = np.concatenate([data[s][1] for s in te]); yp = np.concatenate([P[s].argmax(1) for s in te])
        r = dict(acc=float(accuracy_score(yt, yp)), mf1=float(f1_score(yt, yp, average="macro")), kappa=float(cohen_kappa_score(yt, yp)))
        np.savez_compressed(out, **{"SN%03d" % s: P[s].astype(np.float32) for s in te}, **{"Y%03d" % s: data[s][1] for s in te})
        print("RESULT %s fold %d acc %.4f mF1 %.4f k %.4f params %.2fM [%.1f min]" % (a.model, fi, r["acc"], r["mf1"], r["kappa"], npar / 1e6, (time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()

# Automated sleep staging after ischemic stroke

Code, trained weights and fold assignments for

> **Automated sleep staging after ischemic stroke: clinical sleep measures and patterns of disagreement with expert
> scoring.** Manuscript submitted to *Sleep Medicine* (2027).

The model stages 30-s epochs of full polysomnography (PSG) from 14 signals: six EEG derivations, two EOG, chin EMG,
ECG, thoracic and abdominal effort, airflow and nasal pressure. It follows the multimodal SleepFM architecture
(per-modality tokenizers and transformer), pretrained by us on 2,084 general sleep-laboratory nights (HSP and
PhysioNet/CinC 2018), fully fine-tuned on stroke PSG, and topped by a sequence head over 60 epochs.

| Result (iSLEEPS, 99 recordings / 86 patients, patient-grouped 10-fold CV, test folds) | Value |
|---|---|
| Epoch accuracy, mean ± SD over the 10 test folds | 79.31 ± 2.51 % |
| Cohen's κ, pooled over all test epochs | 0.707 |
| 11-signal variant (three respiratory signals removed), mean over test folds | 78.71 % |
| ICC with expert scoring: total sleep time / sleep efficiency / N3 proportion | 0.90 / 0.87 / 0.77 |

Per-fold test results are in `results/` (`result.json`, key `te` = test-fold accuracy, `va` = validation-fold
accuracy). External cohorts (within-cohort fine-tuning and testing): `results/external_cohorts/`.

## Repository layout

| Folder | Contents |
|---|---|
| `common/preprocessing/` | Rebuild iSLEEPS from the public releases, channel mapping, aligned signal caches, descriptors |
| `stroke_model/` | iSLEEPS encoder input (`extract.py` → `extract_al.py` → `make_labels_fix.py`), patient-grouped folds, model, fine-tuning/export (`train_stroke.py`), sequence head (`train_head.py`) |
| `pretraining/` | Conversion of HSP and CinC 2018 nights, pretraining (`pretrain.py`), list of held-out pretraining nights |
| `comparators/` | The 14-signal comparator networks on the same folds (`common/foundation/run_psg_models.py`), their pretraining (`pre_cmp.py`) and the corrected-label switch (`labfix_patch/`, `make_labfix_comparators.py`) |
| `external_cohorts/` | ISRUC-Sleep subgroup I and CAP Sleep Database preparation, fine-tuning, head and scoring |
| `analysis/` | Every number, table and figure of the paper from the stored predictions |
| `metadata/` | Fold assignment, record-to-patient grouping, per-recording clock offsets |
| `scripts/` | End-to-end run scripts |
| `results/` | Per-fold results of the final model and the 11-signal variant; external-cohort scores |

## Data

No PSG signals or stage labels are distributed here.

* **iSLEEPS** (ischemic stroke PSG, NIMHANS): Figshare article 29253068 and Zenodo record 14873844.
  `common/preprocessing/rebuild_data.py` downloads and rebuilds the recordings into `data/`.
* **Pretraining**: Human Sleep Project (Brain Data Science Platform, data use agreement required) and
  PhysioNet/Computing in Cardiology Challenge 2018 (open).
* **External cohorts**: ISRUC-Sleep and the CAP Sleep Database (PhysioNet), both open.

## Setup

```bash
pip install -r requirements.txt      # Python 3.11+, PyTorch with CUDA for training
```

## Reproducing the paper

```bash
# 1. iSLEEPS
python common/preprocessing/rebuild_data.py
python common/preprocessing/build_aligned_caches.py
python stroke_model/extract.py
python stroke_model/extract_al.py stroke_model/data_al
python stroke_model/make_labels_fix.py        # corrected labels -> stroke_model/data_al1

# 2. Pretraining (or use the released pretrained encoder)
DATA=/path/to/converted_nights bash scripts/run_pretraining.sh

# 3. Stroke-adapted model, ten folds (or use the released fold weights and skip fine-tuning)
bash scripts/run_stroke_model.sh
bash scripts/run_ablations.sh                 # 11-signal variant, no pretraining

# 4. Comparators on the same folds and signals
python comparators/make_labfix_comparators.py
PYTHONPATH=comparators/labfix_patch SSP_LABFIX=comparators/labfix.npz \
SSP_GROUPED=metadata/grouped_folds_comparators.json \
python comparators/common/foundation/run_psg_models.py tinysleepnet14     # also usleep, resnetse14, atbilstm14, ...

# 5. Numbers, tables and figures
python analysis/main_numbers.py
python analysis/clinical_measures_a.py stroke_model/ftf_test analysis/out/clinical_measures_a.json
python analysis/assisted_scoring.py analysis/out/assisted_scoring.json
```

## Weights

Attached to the GitHub release `v1.0`:

| File | Description |
|---|---|
| `pretrained_encoder.pt` + `arch.json` | Encoder pretrained on 2,084 general sleep-laboratory nights |
| `stroke_model_fold{0-9}.pt` | Fully fine-tuned stroke model of each cross-validation fold |
| `random_init_encoder.pt` | Same architecture, random initialisation (no-pretraining ablation) |
| `comparator_{tinysleepnet14,usleep,resnetse14,atbilstm14}_pretrained.pt` | Comparators pretrained on the same 2,084 nights |

Place them in `weights/`. `MD5SUMS` lists the checksums.

## Folds

`metadata/folds_stroke_model.json` gives the validation, training and test recordings of every fold. All recordings of
a patient stay in the same partition (`patients_with_several_recordings`). The comparators use the same test folds
(`metadata/grouped_folds_comparators.json`).

## License

MIT (see `LICENSE`). The adapted SleepFM forward pass in `our_model.py` derives from braindecode code distributed
under CC BY-NC 4.0, which applies to those parts.

# Automated sleep staging after ischemic stroke

Code, trained weights, fold assignments and figures for the manuscript

> **Automated sleep staging after ischemic stroke: clinical sleep measures and patterns of disagreement with expert
> scoring.** Submitted to *Sleep Medicine* (2027).

Every number, table and figure in the manuscript has the script that produced it in this repository, and every trained
model it reports is attached to the [`v1.0` release](https://github.com/wshuv-o/sleep-staging/releases/tag/v1.0).

<p align="center">
  <img src="figures/figS2_architecture.png" width="100%" alt="Model architecture">
</p>

---

## What the model does

Sleep architecture matters after ischemic stroke, but whether automated staging reproduces the clinical sleep measures
used in this population had not been established. The model scores every 30-s epoch of a full clinical polysomnogram
from 14 raw signals: F4, F3, C4, C3, O2 and O1 EEG, E1 and E2 EOG, chin EMG, ECG, oronasal airflow, nasal pressure,
and thoracic and abdominal effort.

* **Sleep encoder.** The multimodal SleepFM architecture (one tokenizer per signal group, transformer, attention
  pooling), initialized from scratch and pretrained by us on 2,084 general sleep-laboratory nights (Human Sleep
  Project and PhysioNet/CinC 2018). The released SleepFM weights are not used.
* **Stroke adaptation.** The whole encoder is fine-tuned on the training patients of each fold.
* **Sequence head.** A BiLSTM over 60-epoch (30-min) windows that adds 202 physiological descriptors per epoch
  (188 EEG/EOG/EMG, 14 cardiorespiratory including SpO<sub>2</sub> and pulse). Stage changes and respiratory-event
  onsets are auxiliary targets during training only.

**iSLEEPS, 99 recordings from 86 patients, patient-grouped ten-fold cross-validation, test folds:**

| | |
|---|---|
| Epoch accuracy (mean ± SD over test folds) | **79.3 ± 2.5 %** |
| Cohen's κ (mean ± SD over test folds) | **0.707 ± 0.036** |
| Margin over the strongest matched pretrained comparator (pooled, 95% CI) | **+3.3 points** (2.3–4.3) |
| ICC with expert scoring: total sleep time / sleep efficiency / N3 proportion | **0.90 / 0.87 / 0.77** |
| Mean bias: total sleep time / sleep efficiency / N3 proportion | −6.6 min / −1.2 / −0.2 points |
| Error rate at epochs adjacent to an expert stage change vs elsewhere | 43.0 % vs 16.3 % |
| REM sensitivity vs relative REM chin-EMG activity (Spearman, 95% CI) | ρ = −0.28 (−0.47 to −0.07) |
| Recalibration with 2 % of reference labels per night (remaining epochs) | 81.3 % |

---

## Clinical sleep measures

<p align="center">
  <img src="figures/fig2_bland_altman.png" width="92%" alt="Bland-Altman plots">
</p>

**Fig. 2.** Bland–Altman plots for (A) total sleep time, (B) sleep efficiency, (C) N3, (D) REM, (E) wake after sleep
onset and (F) sleep-onset latency, 99 recordings, test folds. Solid line, mean bias; dashed lines, 95 % limits of
agreement.

## Where the model and the expert disagree

<table>
<tr>
<td width="50%"><img src="figures/fig3_confusion_matrix.png" alt="Confusion matrix"></td>
<td width="50%"><img src="figures/fig4_rem_chin_emg.png" alt="REM sensitivity and chin EMG"></td>
</tr>
<tr>
<td><b>Fig. 3.</b> Confusion matrix against the expert hypnogram, 92,560 test epochs of 99 recordings from 86
patients, row-normalized by expert stage.</td>
<td><b>Fig. 4.</b> REM sensitivity against relative REM chin-EMG activity, 92 recordings of 82 patients with at least
20 expert REM epochs.</td>
</tr>
</table>

<p align="center">
  <img src="figures/figS4_scoring_example.png" width="80%" alt="Example of automated scoring">
</p>

**Fig. S4.** A 30-min excerpt of the recording with the median per-night agreement: six of the 14 input signals, the
stage probabilities and the expert and automated hypnograms.

---

## Comparison on identical folds

All algorithms receive the same 14 signals and are scored on the same patient-grouped test folds.

| Algorithm | Training | Accuracy | κ | Δ accuracy, points [95% CI] |
|---|---|---|---|---|
| DeepSleepNet | random init | 0.677 ± 0.044 | 0.540 ± 0.060 | 11.7 [10.1, 13.2] |
| AttnSleep | random init | 0.689 ± 0.045 | 0.562 ± 0.061 | 10.5 [8.9, 12.2] |
| SleepTransformer | random init | 0.697 ± 0.054 | 0.579 ± 0.077 | 9.6 [7.4, 12.0] |
| 1D-ResNet-SE-LSTM | random init | 0.731 ± 0.042 | 0.625 ± 0.056 | 6.1 [4.7, 7.7] |
| 1D-ResNet-SE-LSTM | pretrained on the same 2,084 nights | 0.741 ± 0.029 | 0.639 ± 0.042 | 5.2 [4.2, 6.3] |
| AT-BiLSTM | pretrained on the same 2,084 nights | 0.749 ± 0.027 | 0.655 ± 0.038 | 4.4 [3.4, 5.5] |
| U-Sleep | pretrained on the same 2,084 nights | 0.756 ± 0.033 | 0.662 ± 0.046 | 3.7 [2.7, 4.8] |
| TinySleepNet | pretrained on the same 2,084 nights | 0.760 ± 0.029 | 0.669 ± 0.041 | 3.3 [2.3, 4.3] |
| **Stroke-adapted model** | pretrained, fine-tuned | **0.793 ± 0.025** | **0.707 ± 0.036** | reference |

Accuracy and κ: mean ± SD over the ten test folds. Δ: pooled accuracy of the stroke-adapted model minus that of the
row, patient-cluster bootstrap 95 % CI. Selected rows; the full table, with every comparator, macro-F1, the 11-signal variant
and the no-pretraining ablation, is Table 3 of the manuscript.

---

## Layout

```
stroke_model/        iSLEEPS encoder input, patient-grouped folds, model, fine-tuning, sequence head
pretraining/         HSP and CinC 2018 conversion, encoder pretraining, held-out pretraining nights
comparators/         the 14-signal comparator networks on the same folds, their pretraining,
                     and the corrected-label switch
external_cohorts/    ISRUC-Sleep subgroup I and CAP Sleep Database: preparation, fine-tuning, scoring
common/              iSLEEPS rebuild from the public releases, channel mapping, descriptors
analysis/            every number, table and figure of the manuscript
metadata/            fold assignment, record-to-patient grouping, per-recording clock offsets
results/             per-fold results of the final model and the 11-signal variant, external cohorts
figures/             the figures of the manuscript and its supplement
scripts/             end-to-end run scripts
```

---

## Reproducing the paper

```bash
pip install -r requirements.txt
```

**1. Rebuild iSLEEPS** from the public release and cut each epoch at its true clock time.

```bash
python common/preprocessing/rebuild_data.py
python common/preprocessing/build_aligned_caches.py
python stroke_model/extract.py
python stroke_model/extract_al.py stroke_model/data_al
python stroke_model/make_labels_fix.py
```

**2. Pretrain the encoder**, or download `pretrained_encoder.pt` from the release.

```bash
DATA=/path/to/converted_nights bash scripts/run_pretraining.sh
```

**3. Adapt to stroke in ten folds**, or download `stroke_model_fold{0-9}.pt` and skip fine-tuning. Then run the
11-signal variant and the no-pretraining ablation.

```bash
bash scripts/run_stroke_model.sh
bash scripts/run_ablations.sh
```

**4. Comparators** on the same folds and signals (`tinysleepnet14`, `usleep`, `resnetse14`, `atbilstm14`, ...).

```bash
python comparators/make_labfix_comparators.py
PYTHONPATH=comparators/labfix_patch SSP_LABFIX=comparators/labfix.npz \
SSP_GROUPED=metadata/grouped_folds_comparators.json \
python comparators/common/foundation/run_psg_models.py tinysleepnet14
```

**5. Numbers, tables and figures** from the stored test predictions, on CPU.

```bash
python analysis/main_numbers.py
python analysis/clinical_measures_a.py stroke_model/ftf_test analysis/out/clinical_measures_a.json
python analysis/assisted_scoring.py analysis/out/assisted_scoring.json
python analysis/figures/figs_default.py
```

---

## Where each result comes from

| Script | What it backs |
|---|---|
| `analysis/main_numbers.py` | epoch-level agreement, per-stage results, the headline numbers |
| `analysis/clinical_measures_a.py`, `clinical_measures_b.py`, `clinical_measures_c.py` | Table 2, ICC and Bland–Altman (Fig. 2), REM timing, calibration |
| `analysis/bench/` | Table 3, the comparison on identical folds |
| `analysis/no_pretraining_delta.py`, `ablation_ci.py`, `ft11_metrics.py` | the no-pretraining ablation and the 11-signal variant |
| `analysis/n3_boundary.py` | the N3 boundary analysis |
| `analysis/subgroups.py`, `patient_stats.py` | subgroups and the per-patient tests |
| `analysis/assisted_scoring.py` | recalibration with 2 % of reference labels |
| `analysis/cohort_per_patient.py` | Table 1 |
| `analysis/make_supp_tables.py` | the supplementary REM-timing and calibration tables |
| `analysis/figures/fig_flow_stard.py` | Fig. 1, flow of recordings (STARD 2015 layout) |
| `analysis/figures/figs_default.py` | Figs. 2–4 and S1, S3–S5 |
| `analysis/figures/fig_arch_ftf.py` | Fig. S2, the architecture |
| `external_cohorts/ext_score.py` | Table 4, ISRUC-Sleep and CAP Sleep Database (`results/external_cohorts/`) |

---

## Weights

Attached to the [`v1.0` release](https://github.com/wshuv-o/sleep-staging/releases/tag/v1.0) as plain PyTorch state
dicts. Place them in `weights/` and check them with `md5sum -c MD5SUMS`.

| File | Description |
|---|---|
| `pretrained_encoder.pt` + `arch.json` | Encoder pretrained on 2,084 general sleep-laboratory nights |
| `stroke_model_fold{0-9}.pt` | Fully fine-tuned stroke model of each cross-validation fold |
| `random_init_encoder.pt` | Same architecture, random initialization (no-pretraining ablation) |
| `comparator_{tinysleepnet14,usleep,resnetse14,atbilstm14}_pretrained.pt` | Comparators pretrained on the same 2,084 nights |

---

## Folds

`metadata/folds_stroke_model.json` gives the validation, training and test recordings of every fold. All recordings of
a patient stay in the same partition (`patients_with_several_recordings`), and the comparators use the same test
folds (`metadata/grouped_folds_comparators.json`). One recording pair in the public release is a duplicate (SN28); it
is dropped throughout, which is why the cohort is 99 recordings and not 100.

---

## Data

No PSG signals or stage labels are distributed here.

* **iSLEEPS**: Maiti S, Sharma SK, Mythirayee S, Rajendran S, Bapi RS. Polysomnography dataset for sleep analysis in
  ischemic stroke patients. *Scientific Data* 13:421 (2026).
  [doi:10.1038/s41597-026-06747-w](https://doi.org/10.1038/s41597-026-06747-w). Data:
  [Zenodo 14873844](https://doi.org/10.5281/zenodo.14873844) (CC BY 4.0).
  `common/preprocessing/rebuild_data.py` downloads and rebuilds the recordings into `data/`.
* **Pretraining**: Human Sleep Project (Brain Data Science Platform, data use agreement required) and
  PhysioNet/Computing in Cardiology Challenge 2018 (open).
* **External cohorts**: ISRUC-Sleep and the CAP Sleep Database (PhysioNet), both open.

---

## What this repository does not contain

Exploratory runs, abandoned branches and superseded figures. If it is not reported in the manuscript or its
supplement, it is not here.

---

## License

MIT (see `LICENSE`). The adapted SleepFM forward pass in `our_model.py` derives from braindecode code distributed
under CC BY-NC 4.0, which applies to those parts.

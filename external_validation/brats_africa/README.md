# `brats_africa/` — BraTS-Africa External Validation

This is the frozen-model validation on the **BraTS-Africa Glioma** cohort: 95 patients and 7,058 tumour slices at 128 × 128. The models were trained only on Adult BraTS 2023 (see [`../README.md`](../README.md) for the shared protocol).

## Scripts

Run the scripts from the repository root, in this order. Scripts 01–03 default to the group-cluster paths. To run elsewhere, set `CAMUF_PROJECT_ROOT` to your checkout (`export CAMUF_PROJECT_ROOT="$(pwd)"`). Scripts 04–10 use paths relative to the repository root.

| # | Script | Purpose | Output |
|---|---|---|---|
| 01 | `01_preprocess_africa_128.py` | Preprocess the raw `95_Glioma` NIfTI cases into 4-channel 128 × 128 slices | `processed_128/{images,masks}/` |
| 02 | `02_segmentation_sanity_128.py` | Frozen-U-Net segmentation check, with best / median / worst patient figures | `figures/segmentation/` |
| 03 | `03_external_uncertainty_128.py` | MC Dropout, Enhanced TTA and Deep Ensemble (seeds 42, 123, 456) | `results/uncertainty/{mc,tta,ensemble}/` |
| 04 | `04_frozen_camuf_external_128.py` | Applies the adult calibrators, scaler and CAMUF-MLP (`results/calibrators/`, `results/camuf/models/`) | `results/camuf_frozen/probabilities/` |
| 05 | `05_evaluate_frozen_camuf_128.py` | First evaluation pass, superseded by 06 | `results/camuf_frozen/evaluation/` |
| 06 | `06_evaluate_camuf_weighted_128.py` | Final evaluation: 200 pixels per class per slice, weighted back to the full-cohort prevalence (seed 42); weighted ECE with 15 bins | `results/camuf_frozen/evaluation_weighted/` |
| 07 | `07_patient_bootstrap_auprc.py` | 1,000 patient-level bootstrap resamples of AUPRC, including the CAMUF − DE difference | `results/camuf_frozen/bootstrap/` |
| 08 | `08_selective_review_analysis.py` | Error capture at review budgets of 0.1 %, 0.25 %, 0.5 %, 1 %, 2 %, 5 % and 10 % of pixels | `results/camuf_frozen/selective_review/` |
| 09 | `09_select_qualitative_cases.py` | Picks representative slices for the qualitative figure | `results/camuf_frozen/qualitative/selected_cases.csv` |
| 10 | `10_make_qualitative_figure.py` | Publication figure with columns FLAIR, Ground Truth, DE Prediction, Actual Error, MC Dropout, TTA, Deep Ensemble and CAMUF | `results/camuf_frozen/qualitative/africa_camuf_qualitative_*.{png,pdf}` |

`processed_128/`, `results/uncertainty/` and `results/camuf_frozen/probabilities/` are git-ignored.

## Results

Error target: Deep Ensemble segmentation error at threshold 0.5. Error prevalence: 0.54 %, which is 628,675 of 115.6 M pixels.

| Method | AUROC | AUPRC | AUPRC lift | Brier | ECE |
|---|---|---|---|---|---|
| MC Dropout (raw) | 0.986 | 0.265 | 48.8× | – | – |
| Enhanced TTA (raw) | 0.986 | 0.261 | 48.1× | – | – |
| Deep Ensemble (raw) | **0.987** | 0.317 | 58.4× | – | – |
| MC Dropout (calibrated) | 0.986 | 0.266 | 48.9× | 0.0044 | 0.0010 |
| Enhanced TTA (calibrated) | 0.986 | 0.258 | 47.4× | 0.0044 | 0.0007 |
| Deep Ensemble (calibrated) | 0.987 | 0.314 | 57.7× | **0.0042** | **0.0002** |
| **CAMUF (frozen)** | 0.981 | **0.342** | **63.0×** | 0.0042 | 0.0080 |

- **Bootstrap:** the CAMUF AUPRC 95 % CI is 0.330 – 0.357. CAMUF − DE (raw) = +0.025 (95 % CI 0.009 – 0.041), and CAMUF beats DE in 100 % of the 1,000 resamples.
- **At the frozen adult threshold (0.268):** CAMUF flags 0.70 % of pixels, with precision 0.375, recall 0.485 and F1 0.423.

Sources: `results/camuf_frozen/evaluation_weighted/global_weighted_metrics.csv`, `camuf_frozen_threshold.json`, `results/camuf_frozen/bootstrap/patient_bootstrap_auprc_summary.csv`.

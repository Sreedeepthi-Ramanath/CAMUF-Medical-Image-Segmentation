# `external_evaluation/` — Controlled Evaluations on the Adult Test Cohort

Despite the folder name, these scripts do **not** use external data. They re-score the 128 × 128 adult BraTS 2023 test cohort (251 patients, 16,434 tumour slices, about 269 million pixels) under one controlled protocol, so that MC Dropout, Enhanced TTA, Deep Ensemble and CAMUF are compared on equal terms. The external cohorts (BraTS-Africa, BraTS-PEDs) are in [`external_validation/`](../external_validation/README.md).

The protocol is the same in every script:

- **One error target for all methods:** a pixel is an error where the Deep Ensemble reference segmentation disagrees with the ground truth.
- **Scores:** the raw uncertainty of MC Dropout, TTA and Deep Ensemble, and the CAMUF error probability.
- **Thresholds** (U-E only) are chosen on validation data and frozen before the test set is touched. CAMUF uses its validation threshold 0.268023.
- **Streaming histograms** instead of holding every pixel score in memory at once.

## Running

All paths in the scripts are relative to the repository root, so run them from there:

```bash
python external_evaluation/evaluate_controlled_auroc_auprc.py
```

They need NumPy (and Matplotlib for the plot), plus the prediction caches below. The caches are not in git; without them each script stops with a "no .npz files found" error.

| Input folder | Contents | Produced by |
|---|---|---|
| `results/uncertainty_cache/{mc_dropout,tta,deep_ensemble}/` | Test-set uncertainty maps and predictions | `notebooks/06` (MC Dropout, TTA), `notebooks/08` (Deep Ensemble) |
| `results/uncertainty_cache_calibration/{mc_dropout,tta,deep_ensemble}/` | The same for the validation patients (threshold selection) | `notebooks/10` |
| `results/camuf_test_cache/` | CAMUF test-set error probabilities | `notebooks/15` |

## Scripts

| Script | What it measures | Output |
|---|---|---|
| `evaluate_controlled_auroc_auprc.py` | AUROC and AUPRC for all four methods (1,000,000-bin histograms) | `results/evaluation/controlled_auroc_auprc_sensitivity.csv` |
| `evaluate_controlled_auroc_auprc_log.py` | The same on `log1p(score / 1e-10)`, which keeps the ranking but resolves the many scores close to zero (500,000 bins) | `results/evaluation/controlled_auroc_auprc_log_sensitivity.csv` |
| `plot_final_precision_recall.py` | Precision–recall curves with the same log transform and bins | `results/figures/final_report/controlled_precision_recall_curve.{png,pdf,svg}` |
| `evaluate_controlled_ue.py` | U-E (Dice between the thresholded uncertainty region and the error region) with validation-selected thresholds | Printed only |
| `evaluate_ue_threshold_sensitivity.py` | U-E with threshold search at 5,000, 10,000 and 20,000 bins | `results/evaluation/li2025_ue_threshold_sensitivity.csv` |
| `evaluate_controlled_ucm.py` | UCM (Li et al. 2025, Eq. 12): overlap of the uncertainty distributions of correct and incorrect pixels, 1,000 bins | Printed only |
| `evaluate_li2025_camuf.py` | UCM for CAMUF alone, over all pixels and at the frozen threshold | Printed only |
| `evaluate_li2025_ue.py` | U-E for CAMUF at the frozen threshold | Printed only |
| `evaluate_li2025_ucm_sensitivity.py` | Stability of CAMUF's UCM across 100 to 5,000 histogram bins | `results/evaluation/li2025_ucm_histogram_sensitivity.csv` |

U-E and UCM follow Li et al. (2025) and Jungo & Reyes; [`docs/README.md`](../docs/README.md) explains both metrics. The tracked output files are described in [`results/README.md`](../results/README.md).

The log-histogram AUPRC values differ from the full-test evaluation in `results/final_results/` for the baselines (TTA 0.188 here against 0.208 there), because the two evaluations were computed separately with different approximations. CAMUF is 0.325 in both and ranks first in both.

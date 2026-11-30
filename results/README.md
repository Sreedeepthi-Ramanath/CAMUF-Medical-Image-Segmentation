# `results/` — 128 × 128 Metrics and Figures

This folder holds the lightweight, version-controlled outputs of the Adult BraTS 2023 128 × 128 experiments. The large artifacts written here during the experiments are not tracked. These are `uncertainty_cache/`, `uncertainty_cache_calibration/`, `camuf_test_cache/`, `calibrators/`, `camuf/models/`, `models/` and `history/`, which hold `.npz`, `.npy`, `.joblib` and `.pth` files excluded by `.gitignore`.

The 240 × 240 results are in `experiments/resolution_240/results/`, and the external-validation results are in `external_validation/*/results/`.

## `final_results/` — Held-out Test Cohort

These are the headline numbers reported in the main README. All methods are scored against the same Deep Ensemble reference error target, on 16,434 test slices.

| File(s) | Contents |
|---|---|
| `full_test_roc_summary.csv`, `full_test_precision_recall_summary.csv`, `full_test_calibration_comparison.csv` | AUROC, AUPRC, ECE and Brier score for MC Dropout, TTA, Deep Ensemble and CAMUF-MLP |
| `*_roc_curve.csv`, `*_precision_recall_curve.csv`, `*_reliability_data.csv` | Curve points for each method (used to plot the figures) |
| `camuf_mlp_exact_metrics.{csv,json}`, `camuf_mlp_exact_full_test_summary.json` | Exact CAMUF-MLP metrics over all ≈269 M test pixels |
| `camuf_mlp_full_test_reliability.csv` | CAMUF reliability bins |
| `sensitivity_at_fixed_false_positive_rates.csv` | Error-detection sensitivity at 0.1 %, 0.25 %, 0.5 %, … false-positive rate |
| `camuf_clinical_review_operating_points.csv`, `camuf_error_capture_review_curve.csv` | Share of errors captured against share of pixels reviewed |
| `camuf_feature_ablation_results.csv` | CAMUF performance as feature groups are added (3 → 13 features) |

## `evaluation/` — Calibration, Model Selection and Sensitivity

| File(s) | Produced by | Contents |
|---|---|---|
| `mc_tta_multimodal_evaluation.json` | `notebooks/06` | MC Dropout and TTA baseline evaluation |
| `uncertainty_method_comparison.{csv,json}` | `notebooks/09` | Dice, global/regional AUROC and error-vs-correct uncertainty ratios per method |
| `calibration_cache_generation.json` | `notebooks/10` | Calibration-cache run log |
| `uncertainty_calibration_comparison.csv`, `selected_uncertainty_calibrators.json` | `notebooks/11` | Isotonic vs logistic calibrators per method. Isotonic was selected for all three. |
| `camuf_lr_*` | `notebooks/13` | Logistic-regression CAMUF: coefficients, thresholds, validation comparison |
| `camuf_mlp_validation_*`, `camuf_mlp_threshold_analysis.csv` | `notebooks/14` | CAMUF-MLP validation results and threshold selection |
| `camuf_mlp_final_test_summary.json` | `notebooks/15` | Final CAMUF-MLP test summary |
| `controlled_auroc_auprc_sensitivity.csv` | `external_evaluation/evaluate_controlled_auroc_auprc.py` | AUROC/AUPRC against histogram resolution |
| `controlled_auroc_auprc_log_sensitivity.csv` | `external_evaluation/evaluate_controlled_auroc_auprc_log.py` | The same, with log1p-scaled histograms |
| `li2025_ucm_histogram_sensitivity.csv` | `external_evaluation/evaluate_li2025_ucm_sensitivity.py` | Stability of the CAMUF UCM score across histogram bin counts |
| `li2025_ue_threshold_sensitivity.csv` | `external_evaluation/evaluate_ue_threshold_sensitivity.py` | U-E scores with validation-selected thresholds |

## `camuf/` — Feature Analysis

`camuf_feature_metadata.json`, `camuf_feature_statistics.csv` and `camuf_feature_separation.csv` describe the 13 CAMUF features and how well each separates error from correct pixels (`notebooks/12`).

## `figures/`

| Location | Contents |
|---|---|
| `fig1`–`fig8_*.png` | Early figures: visual comparison, uncertainty ratios, validation metrics, error/correct distributions, AUROC, risk-coverage curve, triage simulation. Only `fig1` is saved by code in this repository (`notebooks/04`); the code for `fig2`–`fig8` is not included. |
| `deep_ensemble/` | Deep Ensemble example (`notebooks/08`) |
| `final_report/figure_01`–`figure_15*` | Final report figures (`notebooks/16`; `figure5_global_method_comparison.png` has no generating code in the repository): baselines, clinical example, error capture vs review coverage, reliability, PR/ROC curves, probability distributions, feature ablation, clinical workflow |
| `final_report/controlled_precision_recall_curve.{png,pdf,svg}` | `external_evaluation/plot_final_precision_recall.py` |

`mc_dropout_uncertainty_example.png` and `uncertainty_example.png` at the top level of this folder are early single-slice examples (`notebooks/03`).

# `notebooks/` — 128 × 128 Research Notebooks

These are the main research notebooks for the Adult BraTS 2023 experiments at 128 × 128. Run them in numeric order from the **repository root**, so that relative paths such as `data/processed_multimodal/` and `results/` resolve. Exceptions: `03` and `04` use paths relative to `notebooks/` (`../src`, `../data/processed`, `../results`), so start those from inside `notebooks/`; `01` uses hard-coded cluster paths. There is no notebook `02`.

The file name ` 07_train_deep_ensemble.ipynb` starts with a space.

## Notebook Overview

| # | Notebook | What it does | Main outputs |
|---|---|---|---|
| 01 | `01_data_visualization.ipynb` | Runs or checks preprocessing, then visualizes the multimodal slices and masks | `data/processed_multimodal/` |
| 03 | `03_train_unet.ipynb` | First U-Net training run (20 epochs) | `results/unet_baseline.pth`, `results/{mc_dropout_uncertainty_example,uncertainty_example}.png` |
| 04 | `04_compare_uncertainty_methods.ipynb` | Early single-channel comparison of MC Dropout, TTA and Deep Ensemble | `results/figures/fig1_uncertainty_visual_comparison.png` |
| 05 | `05_train_multimodal_unet.ipynb` | Patient-level split, a 3-epoch smoke test, then 20-epoch training of the 4-channel U-Net (seed 42, batch size 8) | `data/splits/{train,calibration,test}_patients.npy`, `results/models/unet_multimodal_best.pth`, `results/history/` |
| 06 | `06_multimodal_uncertainty_baselines.ipynb` | MC Dropout and Enhanced TTA on the test split, plus error-detection AUROC | `results/uncertainty_cache/{mc_dropout,tta}/`, `results/evaluation/mc_tta_multimodal_evaluation.json` |
| 07 | ` 07_train_deep_ensemble.ipynb` | Copies the notebook-05 model as the seed-42 member and trains two more (seeds 123 and 456; up to 20 epochs, early-stopping patience 5) | `results/models/ensemble/unet_multimodal_seed_*.pth` |
| 08 | `08_deep_ensemble_evaluation.ipynb` | Deep Ensemble inference and evaluation on the test split | `results/uncertainty_cache/deep_ensemble/`, `results/figures/deep_ensemble/` |
| 09 | `09_compare_uncertainty_methods.ipynb` | Side-by-side comparison of the three estimators | `results/evaluation/uncertainty_method_comparison.{csv,json}` |
| 10 | `10_generate_calibration_uncertainty_caches.ipynb` | Splits the 125 calibration patients into 87 CAMUF-training and 38 CAMUF-validation patients, then generates MC/TTA/DE caches for them | `data/splits/camuf_{train,validation}_patients.npy`, `results/uncertainty_cache_calibration/` |
| 11 | `11_uncertainty_calibration.ipynb` | Fits logistic (Platt-style) and isotonic calibrators that map each method's uncertainty to an error probability. Isotonic was selected for all three methods. | `results/calibrators/*.joblib`, `results/evaluation/selected_uncertainty_calibrators.json` |
| 12 | `12_build_camuf_feature_dataset.ipynb` | Builds the 13-feature pixel dataset for CAMUF and analyses how well each feature separates errors from correct pixels | `results/camuf/camuf_feature_{metadata.json,statistics.csv,separation.csv}` |
| 13 | `13_camuf_logistic_regression.ipynb` | Logistic-regression CAMUF (the interpretable baseline) | `results/evaluation/camuf_lr_*` |
| 14 | `14_camuf_mlp.ipynb` | CAMUF-MLP: 13 → 32 → 16 → 1 with ReLU and dropout 0.2 | `results/camuf/models/`, `results/evaluation/camuf_mlp_*` |
| 15 | `15_final_camuf_test_evaluation.ipynb` | One-time evaluation of the frozen CAMUF-MLP on the untouched test cohort | `results/camuf_test_cache/`, `results/evaluation/camuf_mlp_final_test_summary.json` |
| 16 | `16_final_results_and_comparison.ipynb` | Full-test comparison, reliability, ROC/PR, ablation and clinical-review figures | `results/final_results/`, `results/figures/final_report/` |

## CAMUF Features (notebook 12)

| Group | Features |
|---|---|
| Calibrated uncertainty | `mc_calibrated_error_probability`, `tta_calibrated_error_probability`, `ensemble_calibrated_error_probability` |
| Reference confidence | `reference_segmentation_probability`, `reference_entropy`, `reference_confidence_margin` |
| Disagreement | `prediction_disagreement`, `calibrated_uncertainty_disagreement` |
| Boundary | `boundary_proximity` |
| Local context | `local_mean_mc_probability`, `local_mean_tta_probability`, `local_mean_ensemble_probability` |
| Image | `flair_gradient_magnitude` |

These groups correspond to the feature-ablation steps in `results/final_results/camuf_feature_ablation_results.csv`.

## Data Hygiene

- The **test** patients are used only for baseline evaluation (06, 08, 09) and for the single final CAMUF evaluation (15, 16).
- Calibrators, CAMUF features and CAMUF models are fitted on the **calibration** patients only, split into CAMUF-train and CAMUF-validation.
- Thresholds and model selection use the CAMUF-validation patients.

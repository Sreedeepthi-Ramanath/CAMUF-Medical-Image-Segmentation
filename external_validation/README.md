# `external_validation/` — Generalization Under Dataset Shift

These experiments test whether the adult-trained pipeline transfers to other BraTS cohorts **without any retraining, recalibration or threshold tuning**. Everything is frozen at the settings selected on the Adult BraTS 2023 validation data:

- the multimodal U-Net and Deep Ensemble checkpoints,
- the isotonic calibrators,
- the CAMUF-MLP and its feature scaler (`results/camuf/models/`),
- the CAMUF decision threshold (0.268023).

| Folder | Cohort | Role | Details |
|---|---|---|---|
| [`brats_africa/`](brats_africa/README.md) | BraTS-Africa Glioma, 95 patients, 7,058 slices | Main external validation | Same disease (adult glioma), different population and scanners |
| [`brats_peds/`](brats_peds/README.md) | BraTS-PEDs v1, 30-patient pilot, 1,534 slices | Exploratory stress test | Pediatric tumours: a much larger domain shift |

## Shared Protocol

1. Preprocess to 128 × 128 4-channel slices, the same way as the adult data (FLAIR, T1, T1ce, T2; z-score; tumour slices only).
2. Check segmentation quality with the frozen U-Net and save best / median / worst example figures.
3. Generate MC Dropout, Enhanced TTA and Deep Ensemble uncertainty caches.
4. Run frozen CAMUF. The error target is the Deep Ensemble reference prediction (≥ 0.5) disagreeing with the ground truth.
5. Evaluate AUROC, AUPRC (with lift over prevalence), Brier score and ECE (15 bins) for the raw methods, the calibrated methods and CAMUF.

## Summary

| Cohort | Error prevalence | Best raw AUPRC | Calibrated DE AUPRC | CAMUF AUPRC |
|---|---|---|---|---|
| BraTS-Africa | 0.54 % | 0.317 (DE) | 0.314 | **0.342** |
| BraTS-PEDs pilot | 7.43 % | **0.410** (MC) | 0.333 | 0.408 |

On BraTS-Africa, CAMUF transfers well and keeps its AUPRC advantage. On BraTS-PEDs, the frozen U-Net itself fails (mean patient Dice 0.26), and CAMUF only matches raw MC Dropout. See the subfolder READMEs for details.

Like the adult data, raw images, preprocessed arrays, uncertainty caches and probability maps are git-ignored. Only metrics, metadata and figures are tracked.

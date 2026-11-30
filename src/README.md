# `src/` — Core Library

Reusable building blocks for the 128 × 128 Adult BraTS 2023 pipeline. The 128 × 128 notebooks add `src/` to the Python path and import from it (`from unet import UNet`); the external-validation scripts use `from src.unet import UNet`. The 240 × 240 scripts define their own deeper `UNet240` and do not import the model from here.

## Preprocessing

| Script | Input | Output |
|---|---|---|
| `preprocess_brats.py` | FLAIR (`*-t2f.nii.gz`) + segmentation | Single-channel slices in `data/processed/` |
| `preprocess_brats_multimodal.py` | `t2f`, `t1n`, `t1c`, `t2w` + segmentation | 4-channel slices in `data/processed_multimodal/{images,masks}/` |
| `preprocess_brats_val_multimodal.py` | BraTS 2023 GLI validation data | 4-channel slices in `data/validation_multimodal/` |

All three scripts:

- Z-score each volume with the mean and standard deviation of its non-zero voxels (`normalize_mri`). `preprocess_brats_multimodal.py` normalizes only the brain voxels, keeps the background at 0 and clips to [-5, 5]; the other two scripts apply the z-score to the whole volume, background included.
- Binarize the segmentation into a whole-tumour mask (`label > 0`).
- Keep only tumour-containing axial slices and resize them to 128 × 128.
- Save one `.npy` file per slice, named `<patient>_slice_<idx>.npy`.

The channel order of the multimodal arrays is **FLAIR, T1, T1ce, T2** (`t2f, t1n, t1c, t2w`).

Input and output default to the group-cluster paths. To override them, set `CAMUF_BRATS_TRAIN_DIR` (or `CAMUF_BRATS_VAL_DIR` for the validation script) to the raw BraTS folder, and `CAMUF_PROJECT_ROOT` to your checkout. Output is written to `$CAMUF_PROJECT_ROOT/data/...`.

```bash
export CAMUF_PROJECT_ROOT="$(pwd)"
export CAMUF_BRATS_TRAIN_DIR=/path/to/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData
python src/preprocess_brats_multimodal.py
```

## Model and Training

| File | Contents |
|---|---|
| `unet.py` | `UNet(in_channels=1, out_channels=1, dropout=0.2)`. Three encoder stages (64 → 128 → 256), a 512-channel bottleneck and a symmetric decoder with skip connections. Every `DoubleConv` block has a `Dropout2d` between its two convolutions, which MC Dropout reuses at inference time. |
| `train.py` | `DiceBCELoss` (BCE-with-logits + soft Dice) and a thresholded `dice_score` metric |
| `dataset.py` | `BraTSDataset(image_files, mask_files)`. Loads paired `.npy` slices as `float32` tensors and adds a channel axis to 2-D arrays. |

The training loops themselves are in `notebooks/03_train_unet.ipynb`, `05_train_multimodal_unet.ipynb` and ` 07_train_deep_ensemble.ipynb`.

## Uncertainty Methods (`uncertainty_methods/`)

MC Dropout, TTA and Deep Ensemble return `(mean_prediction, uncertainty, all_predictions)`, where the uncertainty is the per-pixel variance (`unbiased=False`) of the sigmoid probabilities across samples. `rule_based_amuf` returns `(ensemble_prediction, fused_uncertainty)`, a min–max-normalized fused map rather than a variance.

| Function | Samples | Description |
|---|---|---|
| `mc_dropout.mc_dropout_prediction` | 30 by default | Keeps dropout layers active at inference (`enable_dropout`) while the rest of the model stays in eval mode |
| `tta.tta_prediction` | 2 | Basic test-time augmentation: original + horizontal flip |
| `tta.enhanced_tta_prediction` | 6 | Original, horizontal flip (reversed after prediction), brightness ×1.05 and ×0.95, plus two Gaussian-noise passes (σ = 0.03) |
| `deep_ensemble.ensemble_prediction` | One per member | Independently trained U-Nets, loaded with `load_ensemble_model`. Accepts both raw `state_dict` checkpoints and `{"model_state_dict": ...}` checkpoints. |
| `adaptive_hybrid.rule_based_amuf` | – | Rule-based fusion (AMUF). Takes the maximum of the normalized MC/TTA/ensemble uncertainties, boosts it by inter-method disagreement and by a tumour-boundary map, then renormalizes. |

The learned CAMUF fusion models (logistic regression and MLP) are not here. They are built in `notebooks/12`–`15` and in `experiments/resolution_240/11`–`13`.

## Evaluation (`evaluation/`)

`uncertainty_metrics.uncertainty_quality(mean_pred, uncertainty, mask)` returns two ratios: mean uncertainty inside vs outside the tumour, and mean uncertainty on misclassified vs correctly classified pixels.

`auroc.py`, `clinical_triage.py`, `risk_coverage.py`, `segmentation_metrics.py` and `visualization/plots.py` are empty placeholders. The corresponding analyses are implemented in the notebooks and in the top-level `evaluate_*.py` scripts.

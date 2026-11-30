# `experiments/resolution_240/` — 240 × 240 Native-Resolution Experiment

This folder repeats the full CAMUF pipeline at the native BraTS in-plane resolution of 240 × 240. It uses the same 251 test patients (16,434 slices) as the 128 × 128 experiment and the same CAMUF settings, so the resolution can be compared directly (Experiment D in the main README).

Most scripts are self-contained and resolve paths relative to this folder (`EXPERIMENT_DIR = Path(__file__).resolve().parent`). They expect:

```text
resolution_240/
├── data/{images,masks}/      # Preprocessed 240 × 240 slices (git-ignored)
├── splits/                   # train/test/calibration patient lists, incl. test_patients.npy (git-ignored)
├── checkpoints/              # unet_240_best.pth, unet_240_ensemble_seed{123,999}.pth (git-ignored)
├── caches/, caches_calibration/  # Test and calibration uncertainty caches (git-ignored)
└── results/                  # Lightweight metrics, tables and figures (tracked)
```

The `server1_versions/01` and `02` scripts write their outputs to `$CAMUF_PROJECT_ROOT/resolution_240_experiment/{data,splits,checkpoints}`, not to this folder; on the cluster `resolution_240_experiment/` was the same directory. Copy or link those folders here before running steps 04 onwards.

## Pipeline

| Step | Script | Purpose |
|---|---|---|
| 1 | `server1_versions/01_preprocess_240.py` | 4-channel (FLAIR, T1, T1ce, T2) tumour slices at 240 × 240, without resizing |
| 2 | `server1_versions/02_train_unet_240.py` | U-Net training (seed 42, 20 epochs). `--smoke-test` runs a single short epoch. |
| 3 | `server1_versions/03_evaluate_segmentation_240.py` | Slice- and patient-level segmentation metrics |
| 4 | `02b_train_ensemble_240.py` | Two further ensemble members (seeds 123, 999), trained on the same patient partition |
| 5 | `04_generate_uncertainty_240.py` | MC Dropout test cache (30 samples) |
| 6 | `05_generate_tta_240.py` | Enhanced TTA test cache |
| 7 | `06_generate_ensemble_240.py` | Deep Ensemble test cache (3 members: `unet_240_best` + seeds 123, 999) |
| 8 | `07`–`09_generate_calibration_*_240.py` | MC / TTA / DE caches on the calibration patients |
| 9 | `10_calibrate_uncertainty_240.py` | Fits the calibrators and selects one per method |
| 10 | `11_extract_camuf_features_240.py` | The 13 CAMUF features (same definitions as `notebooks/12`) |
| 11 | `12_train_camuf_mlp_240.py` | CAMUF-MLP training with the original 128 × 128 hyperparameters |
| 12 | `13_final_camuf_test_240.py` | One-time held-out test evaluation of CAMUF-MLP |
| 13 | `14_evaluate_240_baselines.py` | MC / TTA / DE baselines on the same error target |
| 14 | `15_generate_final_figures.py` | 128 vs 240 tables and figures in `results/final_comparison/` |

`scripts/gpu_check.py` is a small CUDA sanity check that runs before the GPU jobs.

## Cluster Jobs

The `*.json` files are Kubernetes `batch/v1` Job specs. Each one runs a single step in the `abrainone/ai-linux:cu12.6.3-latest` image, with the experiment folder mounted at `/a/mm` and one GPU:

| Job file | Runs |
|---|---|
| `gpu-check.json` | `scripts/gpu_check.py` |
| `ensemble-train-240.json` | `02b_train_ensemble_240.py` |
| `mc-dropout-240.json` | `04_generate_uncertainty_240.py` |
| `tta-240.json` | `05_generate_tta_240.py` |
| `ensemble-cache-240.json` | `06_generate_ensemble_240.py` |
| `calibration-mc-240.json` / `-tta-` / `-ensemble-` | `07` / `08` / `09_generate_calibration_*_240.py` |

```bash
kubectl apply -f mc-dropout-240.json
```

## Results

| Metric | 128 × 128 | 240 × 240 |
|---|---|---|
| Deep Ensemble Dice | 0.849 | 0.860 |
| CAMUF-MLP AUROC | 0.982 | 0.989 |
| CAMUF-MLP AUPRC | 0.325 | 0.317 |
| CAMUF-MLP F1 (validation-selected threshold) | 0.405 | 0.396 |

The single 240 × 240 U-Net reaches a global test Dice of 0.937 (mean slice Dice 0.857, mean patient Dice 0.918).

| Folder | Contents |
|---|---|
| `results/metrics/` | Ensemble-member training histories, cache-generation logs, calibrator selection |
| `results/camuf/` | CAMUF feature statistics and separation |
| `results/evaluation/` | CAMUF-MLP training history, validation and final-test summaries, threshold analysis |
| `results/final_comparison/` | Baseline test metrics, `tables/` and `figures/` (fig1–fig8). `source_128/` holds the 128 × 128 numbers the comparison reads. |

## Earlier Versions

- `server1_versions/` contains the scripts as they were run on the first server. Their paths default to `/home/pa_ss26_fayaz_group3/...` and can be overridden with `CAMUF_PROJECT_ROOT` and `CAMUF_BRATS_TRAIN_DIR` (see the main README). The exception is `03_evaluate_segmentation_240.py`, which resolves its paths relative to `server1_versions/` itself. Its `*_files.txt` lists record the exact train/test/calibration slice files. `05_train_camuf_240.py`, `06_evaluate_camuf_240.py` and `07_compare_128_vs_240.py` there are empty placeholders, replaced by steps 10–14 above.
- `04_generate_uncertainty_240_original.py` is identical to `server1_versions/04_generate_uncertainty_240.py`. The top-level `04_generate_uncertainty_240.py` is the version tuned for the larger RTX 3090 GPU.
- `11_extract_camuf_features_240.py.save` is an editor backup of step 10.

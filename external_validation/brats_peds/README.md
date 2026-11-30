# `brats_peds/` — Exploratory BraTS-PEDs Pilot

This is a stress test of the frozen adult pipeline on **pediatric** brain tumours. It uses a 30-patient pilot from BraTS-PEDs v1 (1,534 tumour slices at 128 × 128). The patient IDs are listed in `pilot30/BraTS-PEDs-External30/selected_patients.txt`.

The results are reported as **exploratory**. The frozen adult U-Net does not segment pediatric tumours reliably, so the uncertainty comparison is made against a very different error distribution from the adult and BraTS-Africa cohorts.

## Scripts

Run them from the repository root. Most scripts default to the group-cluster paths. To run elsewhere, set `CAMUF_PROJECT_ROOT` to your checkout (`export CAMUF_PROJECT_ROOT="$(pwd)"`).

| Script | Purpose | Output (under `pilot30/`) |
|---|---|---|
| `inspect_peds.py` | Prints shape and intensity information for each modality and the segmentation of the first pilot patient | – |
| `preprocess_peds_128.py` | Same preprocessing as for the adult data (FLAIR, T1, T1ce, T2; z-score; tumour slices; 128 × 128) | `processed_128/{images,masks}/` |
| `02_segmentation_sanity_128.py` | Frozen U-Net segmentation, with best / median / worst patient figures | `results/segmentation/`, `figures/segmentation/` |
| `03_external_uncertainty_128.py` | MC Dropout, Enhanced TTA and Deep Ensemble caches | `results/uncertainty/` |
| `04_evaluate_raw_uncertainty_128.py` | Error-detection AUROC/AUPRC of the raw uncertainty maps, each against its own method's error | `results/raw_uncertainty_evaluation/` |
| `05_diagnose_unet_segmentation.py` | Per-patient precision, recall and predicted/true volume ratio, to explain the low Dice | `results/segmentation_diagnosis/` |
| `06_adult_unet_control.py` | Re-runs the same metric code on the 251 adult test patients, as a control | `../adult_control/adult_test_patient_metrics.csv` |
| `07_frozen_camuf_external_128.py` | Frozen calibrators, scaler and CAMUF-MLP | `results/camuf_frozen/probabilities/`, `run_metadata.json` |
| `08_evaluate_frozen_camuf_128.py` | Comparison of raw, calibrated and CAMUF scores on the same DE-reference error target | `results/camuf_frozen/evaluation/` |

## Results

### Segmentation

| Cohort | Patients | Mean patient Dice | Median patient Dice |
|---|---|---|---|
| Adult BraTS 2023 test (control) | 251 | 0.921 | 0.946 |
| BraTS-PEDs pilot | 30 | 0.264 | 0.183 |

The diagnosis in step 05 shows **heavy over-segmentation** on pediatric cases. Mean recall is high (0.85), but mean precision is only 0.18, and the median predicted tumour volume is 7.3 × the true volume. The adult control confirms that the metric code is not the cause.

### Error Detection (same DE-reference target, error prevalence 7.43 %)

| Method | AUROC | AUPRC | Brier | ECE |
|---|---|---|---|---|
| MC Dropout (raw) | **0.914** | **0.410** | – | – |
| Enhanced TTA (raw) | 0.865 | 0.276 | – | – |
| Deep Ensemble (raw) | 0.896 | 0.330 | – | – |
| MC Dropout (calibrated) | 0.914 | 0.401 | 0.053 | **0.013** |
| Enhanced TTA (calibrated) | 0.865 | 0.281 | 0.062 | 0.044 |
| Deep Ensemble (calibrated) | 0.896 | 0.333 | 0.058 | 0.029 |
| CAMUF (frozen) | 0.863 | 0.408 | 0.053 | 0.018 |

Under this large domain shift, CAMUF roughly matches raw MC Dropout on AUPRC, has a lower AUROC, and no longer gives the clear gain seen on adult and BraTS-Africa data. The adult calibrators are also visibly miscalibrated here (ECE 0.013–0.044, against ≤ 0.001 on BraTS-Africa).

Sources: `pilot30/results/segmentation/summary.txt`, `pilot30/results/segmentation_diagnosis/`, `pilot30/results/camuf_frozen/evaluation/global_same_target_metrics.csv`.

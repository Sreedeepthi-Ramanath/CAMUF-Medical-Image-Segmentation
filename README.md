# CAMUF: Calibrated Adaptive Multi-source Uncertainty Fusion

### Uncertainty-Aware Brain Tumor Segmentation Using Multi-Modal MRI

**Research Project | Medical Image Processing | Julius-Maximilians-Universität Würzburg**

CAMUF is a research project focused on improving the reliability and interpretability of deep learning-based brain tumor segmentation through uncertainty estimation, calibration, and multi-source uncertainty fusion.

The project investigates whether combining complementary uncertainty estimators can improve the identification of segmentation errors and help prioritize potentially unreliable regions for human review.

---

## For Reviewers

A quick guide to the submission.

| What | Where |
|---|---|
| **Handover** (all links: presentation, report, report ZIP, datasets, models, code) | [`HANDOVER.md`](HANDOVER.md) |
| **Project report** (PDF and LaTeX source) | [`CAMUF_Report_Revised/thesis.pdf`](CAMUF_Report_Revised/thesis.pdf) (LaTeX source in the same folder) |
| **Presentation** | [`CAMUF_Presentation_Final_draft.pdf`](CAMUF_Presentation_Final_draft.pdf) (PDF) · [`CAMUF_Presentation_Final_draft.pptx`](CAMUF_Presentation_Final_draft.pptx) (PowerPoint) |
| **Headline results** | [Key Results](#key-results) below, with source files for every number |
| **Dashboard** | Screenshots in [Dashboard Preview](#dashboard-preview); to run it yourself, see [Viewing the Dashboard](#viewing-the-dashboard) (about five minutes, no GPU) |
| **Code**, in execution order | [Running the Pipeline](#running-the-pipeline); each folder has its own README |
| **Literature survey** | [`docs/README.md`](docs/README.md) |

**In one sentence:** fusing calibrated MC Dropout, test-time augmentation and Deep Ensemble uncertainty with a small MLP (CAMUF) gives the best segmentation-error detection by AUPRC: 0.325 on the adult BraTS 2023 test cohort, 0.317 at 240 × 240 and 0.342 on BraTS-Africa without retraining. On the adult test cohort, reviewing the 1% most suspicious pixels finds about 74% of all segmentation errors (about 60% on BraTS-Africa).

[![CAMUF dashboard home page](docs/dashboard/01-home.png)](#dashboard-preview)

### Viewing the Dashboard

**Without installing anything:** the screenshots under [Dashboard Preview](#dashboard-preview) show every overview page.

**Live on your own computer:** about five minutes and 600 MB of disk space. No GPU and no PyTorch are needed. You need Python 3.10 or newer; the steps were tested on Windows with Python 3.10 and 3.12.

1. Get the code. On this GitLab page, click **Code → Download source code → zip** and unzip it, or clone the repository:

   ```bash
   git clone https://github.com/Sreedeepthi-Ramanath/Uncertainity_aware_Medical_imaage_segmentation.git
   ```

2. Open a terminal in the project folder (the folder that contains this README) and create a virtual environment:

   ```bash
   python -m venv .venv
   ```

3. Activate it. On Windows run `.venv\Scripts\activate`; on macOS or Linux run `source .venv/bin/activate`.

4. Install the dashboard's packages. This uses the small dashboard-only list, not the full training environment:

   ```bash
   python -m pip install -r camuf_dashboard/requirements.txt
   ```

5. Start the dashboard from the project folder:

   ```bash
   python -m streamlit run camuf_dashboard/app.py
   ```

6. The browser opens at `http://localhost:8501`; if it does not, open that address yourself. Press `Ctrl+C` in the terminal to stop the dashboard. Next time, only steps 3 and 5 are needed.

**What you will see:** Home and Results Overview work straight away, with every chart. The four Case explorer pages show individual MRI slices from data caches that are too large for Git; without them, each page lists the files it is missing, and the BraTS-Africa page still shows its cohort-level tables (see [Reproducibility](#reproducibility)).

**If something goes wrong:**

- **`python` is not found.** On Windows use `py -3.10` or `py -3.12` instead of `python` in step 2; on macOS use `python3`.
- **`WinError 206: The filename or extension is too long`** during step 4 (Windows). The project folder sits in too deep a path for one of Streamlit's files. Move the project to a short path such as `C:\camuf`, delete `.venv` and repeat from step 2.
- **Port 8501 is already in use.** Add `--server.port 8502` to the command in step 5 and open `http://localhost:8502`.

---

## Contents

- [For Reviewers](#for-reviewers)
  - [Viewing the Dashboard](#viewing-the-dashboard)
- [Project Overview](#project-overview)
- [Research Objectives](#research-objectives)
- [Key Results](#key-results)
- [Datasets](#datasets)
- [Methodology](#methodology)
- [Experimental Design](#experimental-design)
- [Evaluation Metrics](#evaluation-metrics)
- [Installation](#installation)
- [Running the Pipeline](#running-the-pipeline)
- [Repository Structure](#repository-structure)
- [Interactive Streamlit Dashboard](#interactive-streamlit-dashboard)
- [Reproducibility](#reproducibility)
- [Research Status and Future Work](#research-status-and-future-work)
- [Intended Use and Limitations](#intended-use-and-limitations)
- [Acknowledgments](#acknowledgments)

---

## Project Overview

Deep learning models have demonstrated strong performance in medical image segmentation. However, a model can produce a confident-looking prediction even when the segmentation is incorrect.

In medical imaging, segmentation accuracy alone does not fully describe the reliability of a prediction. Estimating uncertainty can provide additional information about regions where a model's output may require closer examination.

This project uses a U-Net-based segmentation framework and investigates three uncertainty estimation techniques:

- **Monte Carlo Dropout (MC Dropout)**
- **Enhanced Test-Time Augmentation (TTA)**
- **Deep Ensemble**

The proposed research framework, **CAMUF (Calibrated Adaptive Multi-source Uncertainty Fusion)**, combines information from these methods through uncertainty calibration and learned fusion.

The goal is to investigate whether fused uncertainty estimates can better identify segmentation errors than individual uncertainty estimation methods.

## Research Objectives

The main objectives of this project are:

1. Develop a brain tumor segmentation pipeline using multi-modal MRI.
2. Implement and evaluate multiple uncertainty estimation methods.
3. Investigate uncertainty calibration before fusion.
4. Develop learned multi-source uncertainty fusion (CAMUF).
5. Evaluate uncertainty quality and segmentation error detection.
6. Compare experiments at 128 × 128 and 240 × 240 image resolutions.
7. Investigate generalization through external validation.
8. Explore uncertainty-guided review strategies for potential clinical decision support.

## Key Results

Pixel-level segmentation-error detection on the held-out Adult BraTS 2023 test cohort (128 × 128, 16,434 slices, ≈269 M pixels, error rate ≈0.31 %). All methods are scored against the same Deep Ensemble reference segmentation-error target.

| Method | AUROC | AUPRC | ECE | Brier |
|---|---|---|---|---|
| MC Dropout | 0.989 | 0.286 | 0.0002 | 0.0025 |
| Enhanced TTA | 0.989 | 0.208 | 0.0001 | 0.0026 |
| Deep Ensemble | **0.991** | 0.307 | 0.0002 | **0.0024** |
| **CAMUF-MLP** | 0.982 | **0.325** | 0.0076 | 0.0025 |

- CAMUF-MLP achieves the highest AUPRC, the most informative metric given the strong class imbalance of error pixels.
- The single-method baselines keep a slightly higher AUROC and lower ECE than CAMUF on the test cohort.
- Reviewing the 1 % of pixels with the highest CAMUF error probability captures ≈74 % of all segmentation-error pixels; reviewing 2 % captures ≈89 %.

Sources: `results/final_results/full_test_*_summary.csv`, `results/final_results/full_test_calibration_comparison.csv`, `results/final_results/camuf_clinical_review_operating_points.csv`.

**Why the report shows 0.330 for CAMUF-MLP:** this table scores all four methods with the same approximate full-test evaluation, so they can be compared with each other. The report's resolution table uses `results/evaluation/camuf_mlp_final_test_summary.json` instead, which evaluates CAMUF-MLP alone on class-stratified, weighted pixel samples and gives AUPRC 0.330 / AUROC 0.9816. Both describe the same model on the same 251 test patients. Compare methods only within one protocol.

### Resolution Comparison (128 × 128 vs 240 × 240)

| Resolution | Method | Dice | AUROC | AUPRC |
|---|---|---|---|---|
| 128 × 128 | MC Dropout | 0.844 | 0.989 | 0.286 |
| 128 × 128 | Enhanced TTA | 0.847 | 0.989 | 0.208 |
| 128 × 128 | Deep Ensemble | 0.849 | 0.991 | 0.307 |
| 128 × 128 | CAMUF-MLP | – | 0.982 | **0.325** |
| 240 × 240 | MC Dropout | 0.856 | 0.987 | 0.309 |
| 240 × 240 | Enhanced TTA | 0.857 | 0.990 | 0.305 |
| 240 × 240 | Deep Ensemble | 0.860 | 0.990 | 0.291 |
| 240 × 240 | CAMUF-MLP | – | 0.989 | **0.317** |

Higher resolution improves Dice for all segmentation models. CAMUF-MLP remains the best error detector by AUPRC at both resolutions.

Source: `experiments/resolution_240/results/final_comparison/tables/`.

### External Validation: BraTS-Africa

The adult-trained segmentation, uncertainty and CAMUF models were applied frozen, without retraining.

| Method | AUROC | AUPRC | Patient-bootstrap 95 % CI (AUPRC) |
|---|---|---|---|
| MC Dropout (raw) | 0.986 | 0.265 | 0.244 – 0.289 |
| Enhanced TTA (raw) | 0.986 | 0.261 | 0.241 – 0.284 |
| Deep Ensemble (raw) | 0.987 | 0.317 | 0.297 – 0.339 |
| **CAMUF (frozen)** | 0.981 | **0.342** | 0.330 – 0.357 |

The AUPRC gain of CAMUF over the raw Deep Ensemble is +0.025 (95 % CI 0.009 – 0.041).

Source: `external_validation/brats_africa/results/camuf_frozen/`.

### External Validation: BraTS-PEDs (exploratory)

On a 30-patient pediatric pilot, the frozen adult U-Net reaches a mean patient Dice of only 0.26 (median 0.18). This large domain shift is why the PEDs uncertainty results are treated as exploratory diagnostics, not as a headline comparison.

Source: `external_validation/brats_peds/pilot30/results/`.

## Datasets

### BraTS 2023 Adult Glioma

The primary dataset is the Brain Tumor Segmentation (BraTS) 2023 Adult Glioma dataset.

The segmentation experiments use four MRI modalities:

| Modality | Description |
|---|---|
| T1 | T1-weighted MRI |
| T1ce | Contrast-enhanced T1-weighted MRI |
| T2 | T2-weighted MRI |
| FLAIR | T2-FLAIR MRI |

The project includes binary tumor segmentation experiments using preprocessed two-dimensional MRI slices.

Preprocessing details (`src/preprocess_brats_multimodal.py`):

- **Target:** all tumour sub-regions are merged into one whole-tumour mask (`label > 0`).
- **Normalization:** per-volume z-score over non-zero brain voxels, separately for each modality, then clipped to [-5, 5].
- **Slices:** only axial slices containing tumour are kept. Each slice is resized to 128 × 128 and stored as a 4-channel `.npy` array. The 240 × 240 experiment keeps the native BraTS in-plane resolution.
- **Patient-level split** (`notebooks/05_train_multimodal_unet.ipynb`): 875 training, 125 calibration/validation and 251 test patients, out of 1,251. Slices from one patient never appear in more than one split. The test cohort has 16,434 slices.

### External Validation

Additional experiments investigate performance on datasets with different characteristics:

- **BraTS-Africa:** External validation of the frozen segmentation and uncertainty estimation framework.
- **BraTS-PEDs:** Exploratory external validation on pediatric brain tumor MRI.

These experiments help investigate how segmentation and uncertainty estimation behave under dataset shifts.

**Dataset availability:** MRI datasets and large preprocessed arrays are not included in this GitLab repository. Dataset access must be obtained separately through the appropriate providers.

## Methodology

### Brain Tumor Segmentation

A U-Net-based convolutional neural network is used as the segmentation backbone.

The pipeline includes:

- Multi-modal MRI loading and preprocessing
- Intensity normalization
- Image resizing and slice extraction
- Segmentation model training
- Binary tumor mask prediction
- Segmentation performance evaluation

### Monte Carlo Dropout

MC Dropout estimates predictive uncertainty by performing multiple stochastic forward passes with dropout enabled during inference.

Variation across predictions provides a measure of uncertainty.

### Enhanced Test-Time Augmentation

Test-Time Augmentation applies transformations to the input image during inference.

Predictions are transformed back to their original spatial alignment and combined to investigate prediction consistency.

### Deep Ensemble

Deep Ensemble uncertainty estimation uses multiple independently trained segmentation models.

Differences between their predictions provide information about model variability.

### Uncertainty Calibration

Uncertainty calibration is investigated to improve the relationship between uncertainty estimates and observed segmentation errors.

Calibration is applied before combining uncertainty sources in the learned fusion framework.

### CAMUF: Proposed Fusion Framework

CAMUF combines information from multiple uncertainty estimators to estimate segmentation error probability.

The research workflow consists of:

1. Generate segmentation predictions.
2. Calculate uncertainty maps using MC Dropout, Enhanced TTA, and Deep Ensemble.
3. Calibrate uncertainty estimates.
4. Extract multi-source uncertainty features.
5. Train a learned fusion model.
6. Generate pixel-level error-probability estimates.
7. Evaluate error detection, calibration, and review prioritization.

The experiments use a learned fusion model based on a multilayer perceptron (MLP). An early rule-based fusion (`rule_based_amuf` in `src/adaptive_hybrid`) was explored on a few slices but was not evaluated, and is not part of the report.

## Experimental Design

The repository contains multiple stages of research experimentation.

### Experiment A: Uncertainty Estimation Baselines

Compare MC Dropout, Enhanced TTA, and Deep Ensemble.

### Experiment B: Uncertainty Calibration

Investigate calibration techniques and their effects on uncertainty estimation.

### Experiment C: Learned CAMUF Fusion

Train and evaluate learned fusion models using features derived from multiple uncertainty estimators.

### Experiment D: Resolution Comparison

Compare segmentation and uncertainty estimation experiments at:

- 128 × 128 pixels
- 240 × 240 pixels

### Experiment E: External Validation

Evaluate the trained framework on additional BraTS datasets, including BraTS-Africa and exploratory BraTS-PEDs experiments.

The external validation experiments investigate generalization without assuming that performance on the primary dataset transfers directly to other populations or acquisition settings.

## Evaluation Metrics

### Segmentation Performance

- Dice similarity coefficient
- Additional segmentation performance summaries

### Uncertainty and Error Detection

- Area Under the Receiver Operating Characteristic Curve (AUROC)
- Area Under the Precision-Recall Curve (AUPRC)
- Uncertainty distribution analysis
- Error localization analysis

### Calibration

- Brier score
- Expected Calibration Error (ECE)
- Reliability analysis

### Review Prioritization

- Risk-coverage analysis
- Error capture versus review coverage
- Selective review experiments
- Uncertainty-guided triage analysis

Evaluation summaries and selected figures are available in the repository's `results/` directories.

**Note:** Results from different resolutions, datasets, prediction targets, or evaluation protocols should be interpreted separately unless a controlled comparison is explicitly provided.

## Installation

The code was developed with **Python 3.10.12**, PyTorch 2.5.1 and CUDA 12.1 (environment `brats_env`). A CUDA-capable GPU is strongly recommended for training and uncertainty generation. The dashboard and evaluation scripts can run on CPU.

```bash
git clone https://github.com/Sreedeepthi-Ramanath/Uncertainity_aware_Medical_imaage_segmentation.git
cd uncertainty-aware-medical-image-segmentation

python3.10 -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

`requirements.txt` pins the exact versions used in the experiments: PyTorch/torchvision, NumPy, pandas, SciPy, nibabel, OpenCV, albumentations, Pillow, scikit-learn, joblib, Matplotlib, tqdm, Streamlit 1.58 with Altair, and Jupyter.

`torch==2.5.1+cu121` and `torchvision==0.20.1+cu121` are not on PyPI. They are only published on the PyTorch package index, for Linux x86-64 and Windows with Python 3.10. Without `--extra-index-url`, pip fails with `No matching distribution found for torch==2.5.1+cu121`.

On a machine without an NVIDIA GPU (Linux, Windows, or an Apple Silicon Mac), install the standard PyTorch build first, then everything else:

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1
grep -v '^torch' requirements.txt > requirements-no-torch.txt
python -m pip install -r requirements-no-torch.txt
```

**Intel Macs** cannot install this environment: PyTorch stopped publishing macOS x86-64 builds after 2.2.2, so `torch==2.5.1` has no matching distribution there. The dashboard does not need PyTorch, so on an Intel Mac use `camuf_dashboard/requirements.txt` as described in [Viewing the Dashboard](#viewing-the-dashboard), and run training and uncertainty generation on Linux or Windows.

## Running the Pipeline

Scripts and notebooks are numbered in execution order. Run them from the repository root unless stated otherwise. Several scripts use relative paths such as `results/uncertainty_cache/`.

### 1. Adult BraTS 2023, 128 × 128 (notebooks)

| Step | Notebook / script | Purpose |
|---|---|---|
| Preprocessing | `src/preprocess_brats_multimodal.py`, `src/preprocess_brats_val_multimodal.py` | Convert BraTS NIfTI volumes (FLAIR, T1, T1ce, T2) to normalized 2D slices |
| 01 | `notebooks/01_data_visualization.ipynb` | Inspect modalities and tumour masks |
| 03, 05 | `notebooks/03_train_unet.ipynb`, `notebooks/05_train_multimodal_unet.ipynb` | Train single- and multi-modal U-Nets |
| 04, 06 | `notebooks/04_compare_uncertainty_methods.ipynb`, `notebooks/06_multimodal_uncertainty_baselines.ipynb` | MC Dropout and TTA baselines |
| 07, 08 | `notebooks/ 07_train_deep_ensemble.ipynb`, `notebooks/08_deep_ensemble_evaluation.ipynb` | Train and evaluate the Deep Ensemble |
| 09 | `notebooks/09_compare_uncertainty_methods.ipynb` | Compare the three uncertainty estimators |
| 10, 11 | `notebooks/10_generate_calibration_uncertainty_caches.ipynb`, `notebooks/11_uncertainty_calibration.ipynb` | Generate calibration caches and fit calibrators |
| 12 – 14 | `notebooks/12_build_camuf_feature_dataset.ipynb`, `13_camuf_logistic_regression.ipynb`, `14_camuf_mlp.ipynb` | Build CAMUF features; train the logistic-regression and MLP fusion models |
| 15, 16 | `notebooks/15_final_camuf_test_evaluation.ipynb`, `16_final_results_and_comparison.ipynb` | Final held-out test evaluation and figures |

The file name `notebooks/ 07_train_deep_ensemble.ipynb` starts with a space. Quote the path when you use it on the command line.

### 2. Controlled evaluations (`external_evaluation/`)

These scripts score every method against the same Deep Ensemble reference error target on the adult test cohort. Their paths are relative to the repository root, so run them from there:

```bash
python external_evaluation/evaluate_controlled_auroc_auprc.py       # AUROC / AUPRC
python external_evaluation/evaluate_controlled_auroc_auprc_log.py   # log-histogram sensitivity
python external_evaluation/evaluate_controlled_ue.py                # U-E with validation-selected thresholds
python external_evaluation/evaluate_controlled_ucm.py               # UCM
python external_evaluation/evaluate_li2025_camuf.py                 # Li et al. (2025) protocol for CAMUF
python external_evaluation/evaluate_li2025_ue.py
python external_evaluation/evaluate_li2025_ucm_sensitivity.py
python external_evaluation/evaluate_ue_threshold_sensitivity.py
python external_evaluation/plot_final_precision_recall.py           # final precision-recall figure
```

They read `results/uncertainty_cache/`, `results/uncertainty_cache_calibration/` and `results/camuf_test_cache/`. These folders are not part of the repository. See [external_evaluation/README.md](external_evaluation/README.md) for each script's inputs and outputs.

### 3. 240 × 240 experiment (`experiments/resolution_240/`)

1. `server1_versions/01_preprocess_240.py` → `02_train_unet_240.py` → `03_evaluate_segmentation_240.py`: preprocessing, U-Net training and segmentation evaluation
2. `02b_train_ensemble_240.py`: additional ensemble members (seeds 123 and 999)
3. `04_generate_uncertainty_240.py`, `05_generate_tta_240.py`, `06_generate_ensemble_240.py`: test uncertainty caches
4. `07`–`09_generate_calibration_*_240.py` → `10_calibrate_uncertainty_240.py`: calibration caches and calibrator selection
5. `11_extract_camuf_features_240.py` → `12_train_camuf_mlp_240.py` → `13_final_camuf_test_240.py`: CAMUF training and test evaluation
6. `14_evaluate_240_baselines.py` → `15_generate_final_figures.py`: baseline evaluation and comparison figures

The top-level `*.json` files in this folder (`mc-dropout-240.json`, `tta-240.json`, …) are Kubernetes `batch/v1` Job specifications used to run each step on the GPU cluster. `*_original.py` and `*.py.save` are earlier versions kept for reference.

### 4. External validation (`external_validation/`)

- **BraTS-Africa:** `brats_africa/01_preprocess_africa_128.py` through `10_make_qualitative_figure.py`. Covers preprocessing, segmentation sanity check, uncertainty generation, frozen CAMUF inference, weighted evaluation, patient bootstrap, selective review and qualitative figures.
- **BraTS-PEDs:** `brats_peds/preprocess_peds_128.py`, then `02_segmentation_sanity_128.py` through `08_evaluate_frozen_camuf_128.py`. `inspect_peds.py` and `06_adult_unet_control.py` are diagnostic helpers.

**Path configuration:** the scripts in `src/`, `experiments/resolution_240/server1_versions/` and `external_validation/` default to the paths of the group cluster they were run on. To run them elsewhere, set these environment variables. You don't need to edit any code.

| Variable | Used by | Default (cluster) |
|---|---|---|
| `CAMUF_PROJECT_ROOT` | All scripts below | `/home/pa_ss26_fayaz_group3/Uncertainity_aware_Medical_imaage_segmentation` |
| `CAMUF_BRATS_TRAIN_DIR` | `src/preprocess_brats*.py`, `server1_versions/01_preprocess_240.py` | `/home/pa_ss26_fayaz_group3/brats_data/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData` |
| `CAMUF_BRATS_VAL_DIR` | `src/preprocess_brats_val_multimodal.py` | `/home/pa_ss26_fayaz_group3/brats_val_data/ASNR-MICCAI-BraTS2023-GLI-Challenge-ValidationData` |

```bash
export CAMUF_PROJECT_ROOT="$(pwd)"
export CAMUF_BRATS_TRAIN_DIR=/path/to/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData
```

On Windows PowerShell, use `$env:CAMUF_PROJECT_ROOT = (Get-Location).Path`. If a variable is not set, the script uses the original cluster path. Other folders are derived from `CAMUF_PROJECT_ROOT`: `data/`, `resolution_240_experiment/`, and the BraTS-Africa / BraTS-PEDs raw and processed folders.

## Repository Structure

```text
uncertainty-aware-medical-image-segmentation/
│
├── src/                                 # Core library code (128 × 128 pipeline)
│   ├── preprocess_brats.py              # Single-modality preprocessing
│   ├── preprocess_brats_multimodal.py   # FLAIR/T1/T1ce/T2 training preprocessing
│   ├── preprocess_brats_val_multimodal.py
│   ├── dataset.py                       # PyTorch dataset
│   ├── unet.py                          # U-Net architecture
│   ├── train.py                         # Dice + BCE loss and Dice score
│   ├── uncertainty_methods/             # mc_dropout, tta, deep_ensemble, adaptive_hybrid
│   ├── evaluation/                      # uncertainty_metrics.py; the other modules
│   │                                    # (auroc, risk_coverage, ...) are empty placeholders
│   └── visualization/plots.py
│
├── notebooks/                           # 01–16: end-to-end research notebooks
├── docs/                                # Literature survey notebook, dashboard screenshots
│
├── experiments/
│   └── resolution_240/                  # 240 × 240 replication of the full pipeline
│       ├── server1_versions/            # Preprocessing, U-Net training, segmentation eval
│       ├── scripts/gpu_check.py
│       └── results/                     # camuf/, evaluation/, metrics/, final_comparison/
│
├── external_validation/
│   ├── brats_africa/                    # Frozen-model validation on BraTS-Africa
│   └── brats_peds/                      # Exploratory pediatric pilot (30 patients)
│
├── results/                             # 128 × 128 metrics and figures
│   ├── camuf/                           # CAMUF feature statistics
│   ├── evaluation/                      # Calibration, LR/MLP and sensitivity analyses
│   ├── final_results/                   # Final test ROC/PR/reliability data
│   └── figures/                         # Figures, including final_report/
│
├── camuf_dashboard/                     # Multi-page Streamlit dashboard
│   ├── app.py                           # Entry point and navigation
│   ├── home.py
│   ├── requirements.txt                 # Dashboard-only dependencies (no PyTorch)
│   ├── pages/                           # 01–05 dashboard pages
│   ├── utils/                           # Theme, charts, result loaders, config
│   ├── assets/                          # Logos and the home-page MRI tiles
│   └── archived_pages/                  # Retired pages kept for reference
│
├── external_evaluation/                 # Controlled and Li et al. (2025) evaluations,
│                                        # final precision-recall figure (adult test cohort)
│
├── CAMUF_Report_Revised/                # Report: LaTeX source and thesis.pdf
├── CAMUF_Presentation_Final_draft.pdf   # Final presentation (PDF)
├── CAMUF_Presentation_Final_draft.pptx  # Final presentation (PowerPoint)
├── HANDOVER.md                          # Deliverables and where the trained models live
├── brats2023_2017_gli_mapping.xlsx      # BraTS 2023 GLI ↔ 2017–2021 case IDs, cohort, site
├── synapse_metadata_manifest.tsv        # Synapse manifest for the BraTS 2023 GLI data archives
├── requirements.txt
└── README.md
```

Large data, model checkpoints and prediction caches are excluded through `.gitignore` (see [Reproducibility](#reproducibility)).

Each main folder has its own README with script-level details:

| Folder | README |
|---|---|
| Core library | [src/README.md](src/README.md) |
| 128 × 128 notebooks | [notebooks/README.md](notebooks/README.md) |
| 128 × 128 results | [results/README.md](results/README.md) |
| Controlled evaluations | [external_evaluation/README.md](external_evaluation/README.md) |
| 240 × 240 experiment | [experiments/resolution_240/README.md](experiments/resolution_240/README.md) |
| External validation | [external_validation/README.md](external_validation/README.md), [brats_africa](external_validation/brats_africa/README.md), [brats_peds](external_validation/brats_peds/README.md) |
| Dashboard | [camuf_dashboard/README.md](camuf_dashboard/README.md) |
| Literature survey | [docs/README.md](docs/README.md) |

## Interactive Streamlit Dashboard

A Streamlit dashboard has been developed to explore the project's experimental results.

The dashboard has six pages in two groups. The **Overview** pages read only result files that are tracked in git, so they work right after cloning. The **Case explorer** pages show individual MRI slices and need the git-ignored caches.

| Group | Page | Functionality |
|---|---|---|
| Overview | Home | Project summary, headline results, CAMUF workflow and architecture |
| Overview | Results Overview | Interactive PR/ROC curves, calibration, review efficiency, feature ablation, resolution study, external validation and report figures |
| Case explorer | Dataset Explorer | MRI images and segmentation masks |
| Case explorer | Uncertainty Comparison | Comparison of uncertainty estimation methods on one slice |
| Case explorer | Resolution Comparison | Comparison of 128 × 128 and 240 × 240 experiments |
| Case explorer | BraTS-Africa Validation | BraTS-Africa predictions and uncertainty visualization |

See [camuf_dashboard/README.md](camuf_dashboard/README.md) for the files each page needs.

### Dashboard Features

- MRI slice visualization
- Ground-truth segmentation display
- Predicted tumor segmentation
- MC Dropout uncertainty heatmaps
- Enhanced TTA uncertainty heatmaps
- Deep Ensemble uncertainty heatmaps
- CAMUF uncertainty visualization
- Qualitative comparison of segmentation errors
- Experimental performance summaries

### Dashboard Preview

Full-page screenshots of the dashboard, taken from the result files in this repository. Click an image to open it at full size.

| | |
|---|---|
| **Home:** headline results, results at a glance, one real case from MRI to review map, the CAMUF pipeline, the data and the team<br>[![Home](docs/dashboard/01-home.png)](docs/dashboard/01-home.png) | **Error detection:** AUPRC, AUROC, precision–recall, ROC and sensitivity at fixed false-positive rates<br>[![Error detection](docs/dashboard/02-results-error-detection.png)](docs/dashboard/02-results-error-detection.png) |
| **Calibration:** reliability diagram, ECE and Brier score<br>[![Calibration](docs/dashboard/03-results-calibration.png)](docs/dashboard/03-results-calibration.png) | **Review efficiency:** errors captured vs pixels reviewed<br>[![Review efficiency](docs/dashboard/04-results-review-efficiency.png)](docs/dashboard/04-results-review-efficiency.png) |
| **Feature ablation:** contribution of each feature group<br>[![Feature ablation](docs/dashboard/05-results-feature-ablation.png)](docs/dashboard/05-results-feature-ablation.png) | **Resolution study:** 128 × 128 vs 240 × 240<br>[![Resolution study](docs/dashboard/06-results-resolution.png)](docs/dashboard/06-results-resolution.png) |
| **External validation:** BraTS-Africa with bootstrap confidence intervals and the BraTS-PEDs pilot<br>[![External validation](docs/dashboard/07-results-external-validation.png)](docs/dashboard/07-results-external-validation.png) | |

### Running the Dashboard

The full environment from [Installation](#installation) includes everything the dashboard needs. To run only the dashboard, the much smaller `camuf_dashboard/requirements.txt` is enough (no PyTorch, no GPU); [Viewing the Dashboard](#viewing-the-dashboard) has the step-by-step guide. Start the dashboard from the project root:

```bash
python -m streamlit run camuf_dashboard/app.py
```

Streamlit prints a local URL (by default `http://localhost:8501`). The dashboard theme is set in `.streamlit/config.toml` at the repository root. Streamlit reads it from the folder you start in, so start from the root as shown.

**Important:** The dashboard visualizes saved research predictions and experimental outputs. It does not run fresh MRI inference.

Pages that show images and uncertainty maps need local artifacts that are not in GitLab:

| Page | Local data required |
|---|---|
| Dataset Explorer | `data/processed_multimodal/{images,masks}/` |
| Uncertainty Comparison | `data/processed_multimodal/images/`, `results/uncertainty_cache/{mc_dropout,tta,deep_ensemble}/`, `results/camuf_test_cache/` |
| Resolution Comparison | `data/processed_multimodal/images/`, `results/camuf_test_cache/`, `resolution_240_experiment/results/camuf_test_cache_240/` |
| External Validation | `external_validation/brats_africa/processed_128/images/`, `.../results/uncertainty/{mc,tta,ensemble}/`, `.../results/camuf_frozen/probabilities/` |

When these files are missing, each page lists what it needs instead of failing. The Home and Results Overview pages use only `results/final_results/`, `results/evaluation/`, `results/figures/final_report/`, `experiments/resolution_240/results/` and `external_validation/*/results/`, which are all included in the repository.

## Reproducibility

This repository provides:

- Preprocessing and training code
- Uncertainty estimation implementations
- Calibration and fusion experiments
- Evaluation scripts
- Research notebooks
- Selected experimental metrics and figures
- Streamlit dashboard source code

The following large artifacts are stored separately:

- Original MRI datasets
- Preprocessed image arrays
- Trained U-Net checkpoints
- Deep Ensemble checkpoints
- Calibration models
- Learned CAMUF model artifacts
- Cached segmentation predictions
- Uncertainty maps and intermediate feature arrays

The existing code and dashboard use directory structures established during the experiments.

Researchers reproducing the results will need to configure their dataset and artifact paths accordingly.

### Expected Local Layout

The code expects the git-ignored artifacts at these locations relative to the repository root:

```text
<RAW_DATA_DIR>/                                     # Raw BraTS 2023 GLI download (set CAMUF_BRATS_TRAIN_DIR / CAMUF_BRATS_VAL_DIR)
data/processed_multimodal/{images,masks}/           # Preprocessed 128 × 128 slices (.npy)
results/uncertainty_cache/{mc_dropout,tta,deep_ensemble}/
results/uncertainty_cache_calibration/              # Validation caches for calibration/thresholds
results/camuf_test_cache/                           # CAMUF test-set error probabilities (.npz)
results/calibrators/, results/camuf/models/         # Fitted calibrators and CAMUF models (.joblib)
resolution_240_experiment/                          # 240 × 240 artifacts (symlink to cluster backup)
external_validation/brats_africa/processed_128/
external_validation/brats_africa/results/uncertainty/
external_validation/brats_africa/results/camuf_frozen/probabilities/
```

Model weights (`*.pth`, `*.pt`, `*.ckpt`), fitted models (`*.joblib`, `*.pkl`), arrays (`*.npy`, `*.npz`) and NIfTI volumes (`*.nii`, `*.nii.gz`) are always excluded by `.gitignore`.

The BraTS 2023 GLI data can be requested through [Synapse](https://www.synapse.org/). `synapse_metadata_manifest.tsv` lists the archives that were used.

A complete environment specification and end-to-end reproduction guide are planned as future improvements.

## Research Status and Future Work

The consolidated repository contains implementations and experimental results for uncertainty estimation, calibration, learned fusion, resolution comparison, and external validation.

Future improvements include:

- Improving code modularity and reproducibility
- Consolidating configuration and artifact paths
- Expanding experiment documentation
- Improving model and dataset portability
- Extending uncertainty evaluation
- Investigating robustness under additional dataset shifts
- Exploring clinical review workflows and interpretability

## Intended Use and Limitations

This project is intended exclusively for academic research and experimentation.

It is not a certified medical device and has not been validated for routine clinical use.

Uncertainty estimates and error-probability maps should not be interpreted as guarantees of segmentation correctness.

The methods are intended to support research into model reliability and potential human-review prioritization, not autonomous clinical decision-making.


---
## Contributors

This project was developed collaboratively as part of a university research practicum at Julius-Maximilians-Universität Würzburg.

- Sreedeepthi Ramanath
- Roshan Kumar Gupta
- Manisha Samal

**Supervisor:** Fayaz Ali

## Acknowledgements

We acknowledge the University of Würzburg and the BraTS research community for providing the academic environment and datasets supporting this research.

**CAMUF — Towards more reliable and uncertainty-aware medical image segmentation.**

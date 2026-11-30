# `camuf_dashboard/` — CAMUF Research Dashboard

A multi-page Streamlit app for exploring the CAMUF results, predictions and uncertainty maps. It does **not** run model inference.

- **Overview** pages read only small result files that are committed to git, so they work on any machine.
- **Case explorer** pages show individual MRI slices and need the large git-ignored caches produced by the notebooks and experiment scripts. Without them, each page explains which files are missing.

Screenshots of every Overview page are in [`docs/dashboard/`](../docs/dashboard/) and in the main README's [Dashboard Preview](../README.md#dashboard-preview).

## Running

From the repository root, in a virtual environment with Python 3.10 or newer:

```bash
python -m pip install -r camuf_dashboard/requirements.txt
python -m streamlit run camuf_dashboard/app.py
```

`camuf_dashboard/requirements.txt` lists only what the dashboard imports (Streamlit, Altair, NumPy, pandas, SciPy, scikit-learn, joblib, Matplotlib, Pillow), at the same versions as the main `requirements.txt`, so it installs without PyTorch or a GPU. It also pins Starlette 1.3.1 and uvicorn 0.49.0, Streamlit's web server: with the newer Starlette 1.10, Streamlit 1.58 logs `Expected ASGI message 'http.response.start'` tracebacks. The full environment from the main `requirements.txt` also contains everything the dashboard imports, but does not pin Starlette. The main README's [Viewing the Dashboard](../README.md#viewing-the-dashboard) is a step-by-step guide for first-time users, with fixes for common problems.

`app.py` builds the navigation with `st.Page` / `st.navigation`, which needs Streamlit 1.36 or later (both requirement files pin 1.58).

The theme lives in `.streamlit/config.toml`. Streamlit only reads that file from the folder you start it in, so there are two identical copies: one at the repository root and one in `camuf_dashboard/.streamlit/`, for starting from inside this folder. Keep them in sync. The shared look (hero and page headers, KPI cards, numbered sections, empty states, method colours) comes from `utils/theme.py`, which `app.py` applies to every page.

## Pages

| Group | Page | File | Shows | Needs locally (git-ignored) |
|---|---|---|---|---|
| Overview | Home | `home.py` | Hero with an example error map, headline cards, then six numbered sections: results at a glance (AUPRC across the three cohorts, CAMUF gain over the best baseline, errors caught vs pixels reviewed), one real case from MRI to review map with the four uncertainty maps side by side, the six-step pipeline and architecture diagram, the data (patient split donut, cohort sizes), the experiments, and the project team | – |
| Overview | Results Overview | `pages/05_Results_Overview.py` | Error detection (AUPRC bars, AUROC dot plot, PR/ROC curves, sensitivity at fixed FPR), calibration (reliability diagram, ECE bars, Brier dots), review efficiency (curve and budget columns), feature ablation (dot plot and gain/loss bars), 128 vs 240 (AUPRC and Dice dumbbells), BraTS-Africa (bootstrap CIs, review curves, lift over chance), BraTS-PEDs (per-patient Dice distribution), and the final report figures | – |
| Case explorer | Dataset Explorer | `pages/01_Dataset_Explorer.py` | The four MRI modalities, tumour annotation and a patient slice overview | `data/processed_multimodal/{images,masks}/` |
| Case explorer | Uncertainty Comparison | `pages/02_Uncertainty_Comparison.py` | Segmentation, MC/TTA/DE uncertainty and CAMUF maps for a chosen slice, plus controlled evaluation results | `data/processed_multimodal/images/`, `results/uncertainty_cache/{mc_dropout,tta,deep_ensemble}/`, `results/camuf_test_cache/` |
| Case explorer | Resolution Comparison | `pages/03_Resolution_Comparison.py` | CAMUF maps and summary metrics at 128 × 128 vs 240 × 240 | `data/processed_multimodal/images/`, `resolution_240_experiment/data/images/`, `results/camuf_test_cache/`, `resolution_240_experiment/results/camuf_test_cache_240/` and `resolution_240_experiment/results/evaluation/camuf_mlp_240_final_test_summary.json` |
| Case explorer | BraTS-Africa Validation | `pages/04_External_Validation.py` | External MRI, uncertainty and frozen-CAMUF maps, plus weighted metrics and bootstrap CIs. Without the caches it still shows the cohort-level metrics. | `external_validation/brats_africa/processed_128/images/`, `.../results/uncertainty/{mc,tta,ensemble}/`, `.../results/camuf_frozen/probabilities/` |

The sidebar's **Local data status** panel shows which of the git-ignored data sources are present.

The controlled evaluation numbers on page 02 are written into the page source. Page 03 reads the 128 × 128 summary from `results/final_results/camuf_mlp_final_test_summary.json`. That file is not tracked, but the same summary is in the repository at `results/evaluation/camuf_mlp_final_test_summary.json`. Likewise, the 240 × 240 summary it reads from the git-ignored `resolution_240_experiment/` is tracked at `experiments/resolution_240/results/evaluation/camuf_mlp_240_final_test_summary.json`.

### Which evaluation the Results Overview shows

The error-detection tab uses the full-test evaluation in `results/final_results/`. The controlled histogram-based evaluation (`external_evaluation/evaluate_controlled_auroc_auprc_log.py`, used for the report's *controlled precision recall curve*) gives slightly different baseline values: for example, Enhanced TTA has AUPRC 0.188 there and 0.208 in `final_results`. CAMUF's AUPRC is 0.325 under both. The page explains this in an expandable note.

## Utilities (`utils/`)

| Module | Contents |
|---|---|
| `config.py` | All data, cache, model and result paths, relative to the repository root |
| `theme.py` | Dashboard CSS (teal theme), home hero and page headers, numbered section titles, KPI cards with icons, deltas and mini bars, info cards, the pipeline diagram, the case gallery, team cards, note callouts, chart panel headings, the "data not available" panel, the sidebar project card and data status, table formatting and the fixed method colours |
| `results.py` | Cached loaders for the tracked result files (metrics, PR/ROC and reliability curves, review curve, ablation, resolution tables, BraTS-Africa and BraTS-PEDs) |
| `charts.py` | Altair chart builders in one style: method lines with hover, zero-based bars and columns, method dot plot, interval dots, ablation dot plot, cohort comparison lines, donut, gain/loss bars, dumbbells and a jittered distribution plot |
| `data_loader.py` | Parses `<patient>_slice_<idx>` file names, discovers slices per patient, loads multimodal slices and masks, normalizes images for display |
| `uncertainty_loader.py` | Finds cache files common to all methods, loads `.npz` / `.joblib` files, applies the saved calibrators, computes robust colour limits |
| `feature_engineering.py` | Recomputes the 13 CAMUF feature maps (entropy, FLAIR gradient, boundary proximity, …). Used only by the archived pages. |
| `validation.py` | Path-existence checks and `.npz` counting |

### Interface colours

The sidebar, hero, page headers, case gallery and footer use a dark teal gradient (`#062223` to `#0f6466`). Everything else is white panels on a light grey-green background, with one teal accent (`#0e7c7b`) for icons, section numbers, the active tab and the selected menu item. Charts that do not show methods (patient split, cohort sizes, resolution dumbbells) use teal steps from the same family. Titles and KPI values use the Newsreader serif font. These interface colours are kept separate from the data colours below.

### Method colours

Each method keeps one colour on every chart: MC Dropout `#2a78d6` (blue), Enhanced TTA `#eb6834` (orange), Deep Ensemble `#1baf7a` (aqua) and CAMUF `#6250d6` (violet). This order passes colour-vision-deficiency checks for adjacent pairs. Charts also have a legend or direct labels, so identity never relies on colour alone.

## Assets

`assets/camuf_logo_light.svg` is the sidebar logo (`st.logo`, white text for the dark sidebar) and `assets/camuf_icon.svg` its collapsed icon; the icon is also the browser-tab icon. `assets/camuf_logo.svg` is the same logo with dark text, for light backgrounds.

`assets/case/` holds nine 360 × 360 tiles of one adult BraTS slice (BraTS-GLI-00028-000, slice 62), cut from the report figures `figure_03_camuf_clinical_example.png`, `figure_03b_camuf_clinical_overlay.png` and `figure_08b_uncertainty_overlays.png` in `results/figures/final_report/`. The home page uses them for the hero image and the case gallery.

## Archived Pages

`archived_pages/` holds earlier pages that are no longer in the navigation: `03_CAMUF_Features`, `04_Quantitative_Results`, `05_Clinical_Utility` and `06_Ablation_and_Gallery`. They need the fitted calibrators and CAMUF models in `results/calibrators/` and `results/camuf/models/`. `pages/02_Uncertainty_Comparison_backup.txt` is an earlier copy of page 02.

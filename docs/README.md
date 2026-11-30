# `docs/` — Literature Survey and Background

This folder holds the research background behind the CAMUF design choices and screenshots of the dashboard. It contains documentation only; no code here is part of the pipeline.

| File | Contents |
|---|---|
| `00_literature_survey.ipynb` | Literature survey written as a markdown-only notebook (47 cells, no code) |
| `dashboard/` | Full-page screenshots of the CAMUF dashboard (Home and every Results Overview tab except Report figures), shown in the main README |

## What the Survey Covers

1. **Research question:** can several uncertainty sources be combined into a better estimate of where a brain-tumour segmentation is wrong?
2. **Why uncertainty matters:** segmentation is used in diagnosis, radiotherapy planning, tumour-volume estimation and surgical planning. Uncertainty shows reviewers which regions to check.
3. **U-Net as backbone:** the project studies uncertainty, not new architectures. U-Net is used as a well-established baseline so that the uncertainty methods can be compared fairly.
4. **The three uncertainty estimators used in the project:**
   - MC Dropout (Gal & Ghahramani, 2016): epistemic uncertainty from stochastic forward passes
   - Deep Ensemble (Lakshminarayanan et al., 2017): disagreement between independently trained models
   - Test-Time Augmentation: prediction variance under input transformations
5. **Research gap:** most work evaluates a single uncertainty method and reports Dice only. Few studies combine several sources in a lightweight framework, or evaluate uncertainty quality with AUROC, error detection and risk-coverage analysis.
6. **Proposed contribution:** the multi-source fusion idea that became CAMUF. The survey's title still uses the earlier name AMUF (Adaptive Multi-Source Uncertainty Fusion); the text itself uses CAMUF. The AMUF name also survives in `src/uncertainty_methods/adaptive_hybrid.py`.
7. **First results discussion:** interpretation of the baseline comparison from `notebooks/09_compare_uncertainty_methods.ipynb`. Deep Ensemble is the strongest single baseline. The notebook also covers pairwise correlations between MC Dropout, TTA and Deep Ensemble.

## Papers Compared in the Survey

| Paper | Year | Method | Strength | Limitation |
|---|---|---|---|---|
| U-Net | 2015 | CNN segmentation | Excellent segmentation | No uncertainty |
| MC Dropout | 2016 | Bayesian approximation | Simple | Slow inference |
| Deep Ensemble | 2017 | Multiple networks | High-quality uncertainty | Computationally expensive |
| TTA | 2019 | Augmentation variance | No retraining | Limited uncertainty type |
| Medical uncertainty review | 2024 | Survey | Comprehensive | No new method |
| SURE | 2025 | Evidential uncertainty | Robust uncertainty | Requires a new training strategy |
| SU-ASM | 2025 | Shape-aware uncertainty | Uses structural priors | Complex pipeline |

## Related Evaluation Protocols

The `evaluate_li2025_*.py`, `evaluate_controlled_ue.py` and `evaluate_controlled_ucm.py` scripts in [`external_evaluation/`](../external_evaluation/) implement two metrics from Li et al. (2025), following Jungo & Reyes. They apply both to CAMUF and the baselines:

- **U-E:** the Dice overlap between the thresholded high-uncertainty region and the actual segmentation-error region. Higher is better, and it equals binary error-detection F1.
- **UCM** (Li et al., Eq. 12): the overlap between the uncertainty distributions of incorrect and correct pixels, approximated with histograms. Lower is better, because it means less confusion between the two.

See [Running the Pipeline](../README.md#running-the-pipeline) in the main README for how to run them.

Open the notebook with Jupyter, or directly in the GitLab web view:

```bash
jupyter notebook docs/00_literature_survey.ipynb
```

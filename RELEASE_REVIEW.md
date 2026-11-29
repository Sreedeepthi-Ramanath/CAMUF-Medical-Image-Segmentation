# CAMUF final release — staging checklist

This branch stages the November 2026 collaborative university research project. The final implementation has not yet been imported.

## Research scope

Calibrated Adaptive Multi-source Uncertainty Fusion (CAMUF) combines calibrated MC Dropout, enhanced test-time augmentation and deep ensemble uncertainty using an MLP for pixel-level segmentation error detection. The final project includes adult BraTS 2023 experiments at 128 and 240 pixels, frozen external validation on BraTS-Africa, and exploratory BraTS-PEDs evaluation.

## Release checklist

- [ ] Import final implementation, notebooks and dependency specifications while preserving paths.
- [ ] Retain aggregate results and verify README metrics against their source files.
- [ ] Review dataset redistribution terms, patient-level tables, manifests, qualitative images and notebook outputs before publication.
- [ ] Remove private university paths, credentials and internal links from public-facing files.
- [ ] Credit all contributors and supervisor; confirm rights for report and presentation.
- [ ] Test dashboard and document missing data/model dependencies.
- [ ] Review changes before merging into main.

Research prototype only; not validated for clinical use.

import cv2
import numpy as np


def normalize_map(x, eps=1e-8):
    x = x.astype(np.float32)
    return (x - x.min()) / (x.max() - x.min() + eps)


def get_boundary_map(binary_pred, kernel_size=3, iterations=2):
    pred = binary_pred.astype(np.uint8)

    kernel = np.ones((kernel_size, kernel_size), np.uint8)

    dilated = cv2.dilate(pred, kernel, iterations=iterations)
    eroded = cv2.erode(pred, kernel, iterations=iterations)

    boundary = dilated - eroded
    return boundary.astype(np.float32)


def rule_based_amuf(mc_pred, mc_unc, tta_pred, tta_unc, ens_pred, ens_unc):
    """
    Rule-based Adaptive Multi-Source Uncertainty Fusion.

    Combines:
    - MC Dropout uncertainty
    - TTA uncertainty
    - Deep Ensemble uncertainty
    - Method disagreement
    - Boundary uncertainty
    """

    mc_unc = normalize_map(mc_unc)
    tta_unc = normalize_map(tta_unc)
    ens_unc = normalize_map(ens_unc)

    # disagreement between mean predictions of all methods
    method_preds = np.stack([mc_pred, tta_pred, ens_pred], axis=0)
    disagreement = normalize_map(np.var(method_preds, axis=0))

    # boundary from ensemble prediction
    binary_pred = (ens_pred > 0.5).astype(np.float32)
    boundary = normalize_map(get_boundary_map(binary_pred))

    # adaptive rule 1: all uncertainty sources agree
    agreement_uncertainty = np.maximum.reduce([mc_unc, tta_unc, ens_unc])

    # adaptive rule 2: disagreement increases uncertainty
    disagreement_boost = agreement_uncertainty * (1.0 + disagreement)

    # adaptive rule 3: tumor boundary regions are structurally uncertain
    boundary_boost = disagreement_boost * (1.0 + boundary)

    final_uncertainty = normalize_map(boundary_boost)

    return ens_pred, final_uncertainty
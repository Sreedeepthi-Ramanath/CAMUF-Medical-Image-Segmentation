from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    distance_transform_edt,
    uniform_filter,
)


FEATURE_NAMES = [
    "mc_calibrated_error_probability",
    "tta_calibrated_error_probability",
    "ensemble_calibrated_error_probability",
    "reference_segmentation_probability",
    "reference_entropy",
    "reference_confidence_margin",
    "prediction_disagreement",
    "calibrated_uncertainty_disagreement",
    "boundary_proximity",
    "local_mean_mc_probability",
    "local_mean_tta_probability",
    "local_mean_ensemble_probability",
    "flair_gradient_magnitude",
]


FEATURE_GROUPS = {
    "mc_calibrated_error_probability": "Calibrated uncertainty",
    "tta_calibrated_error_probability": "Calibrated uncertainty",
    "ensemble_calibrated_error_probability": "Calibrated uncertainty",
    "reference_segmentation_probability": "Reference confidence",
    "reference_entropy": "Reference confidence",
    "reference_confidence_margin": "Reference confidence",
    "prediction_disagreement": "Method disagreement",
    "calibrated_uncertainty_disagreement": "Method disagreement",
    "boundary_proximity": "Spatial information",
    "local_mean_mc_probability": "Local context",
    "local_mean_tta_probability": "Local context",
    "local_mean_ensemble_probability": "Local context",
    "flair_gradient_magnitude": "Image information",
}


FEATURE_DISPLAY_NAMES = {
    "mc_calibrated_error_probability":
        "MC Dropout calibrated error probability",
    "tta_calibrated_error_probability":
        "TTA calibrated error probability",
    "ensemble_calibrated_error_probability":
        "Deep Ensemble calibrated error probability",
    "reference_segmentation_probability":
        "Reference segmentation probability",
    "reference_entropy":
        "Reference entropy",
    "reference_confidence_margin":
        "Reference confidence margin",
    "prediction_disagreement":
        "Segmentation prediction disagreement",
    "calibrated_uncertainty_disagreement":
        "Calibrated uncertainty disagreement",
    "boundary_proximity":
        "Tumor-boundary proximity",
    "local_mean_mc_probability":
        "Local mean MC probability",
    "local_mean_tta_probability":
        "Local mean TTA probability",
    "local_mean_ensemble_probability":
        "Local mean Ensemble probability",
    "flair_gradient_magnitude":
        "FLAIR gradient magnitude",
}


FEATURE_DESCRIPTIONS = {
    "mc_calibrated_error_probability": (
        "Estimated segmentation-error probability obtained by "
        "calibrating MC Dropout uncertainty."
    ),
    "tta_calibrated_error_probability": (
        "Estimated segmentation-error probability obtained by "
        "calibrating Test-Time Augmentation uncertainty."
    ),
    "ensemble_calibrated_error_probability": (
        "Estimated segmentation-error probability obtained by "
        "calibrating Deep Ensemble uncertainty."
    ),
    "reference_segmentation_probability": (
        "Deep Ensemble probability that the selected pixel belongs "
        "to the tumor."
    ),
    "reference_entropy": (
        "Uncertainty of the Deep Ensemble segmentation probability. "
        "Entropy is largest near probability 0.5."
    ),
    "reference_confidence_margin": (
        "Distance of the reference probability from 0.5. A value "
        "near one indicates a confident prediction."
    ),
    "prediction_disagreement": (
        "Variation between MC Dropout, TTA, and Deep Ensemble "
        "segmentation probabilities."
    ),
    "calibrated_uncertainty_disagreement": (
        "Variation between the three calibrated error-probability "
        "estimates."
    ),
    "boundary_proximity": (
        "Spatial closeness to the boundary of the Deep Ensemble "
        "segmentation. Segmentation mistakes frequently occur near "
        "tumor boundaries."
    ),
    "local_mean_mc_probability": (
        "Average calibrated MC Dropout error probability within the "
        "local neighborhood."
    ),
    "local_mean_tta_probability": (
        "Average calibrated TTA error probability within the local "
        "neighborhood."
    ),
    "local_mean_ensemble_probability": (
        "Average calibrated Deep Ensemble error probability within "
        "the local neighborhood."
    ),
    "flair_gradient_magnitude": (
        "Local change in FLAIR intensity. Strong gradients may "
        "indicate anatomical or lesion boundaries."
    ),
}


def binary_entropy(
    probability: np.ndarray,
    epsilon: float = 1e-7,
) -> np.ndarray:
    probability = np.clip(
        probability.astype(np.float32),
        epsilon,
        1.0 - epsilon,
    )

    entropy = -(
        probability * np.log(probability)
        + (1.0 - probability)
        * np.log(1.0 - probability)
    )

    return entropy.astype(np.float32)


def calculate_gradient_magnitude(
    image: np.ndarray,
) -> np.ndarray:
    image = image.astype(np.float32)

    gradient_y, gradient_x = np.gradient(
        image
    )

    magnitude = np.sqrt(
        np.square(gradient_x)
        + np.square(gradient_y)
    ).astype(np.float32)

    finite_values = magnitude[
        np.isfinite(magnitude)
    ]

    if finite_values.size == 0:
        return np.zeros_like(
            magnitude,
            dtype=np.float32,
        )

    scale = float(
        np.percentile(
            finite_values,
            99.5,
        )
    )

    if scale <= 0:
        return np.zeros_like(
            magnitude,
            dtype=np.float32,
        )

    normalized = magnitude / scale

    return np.clip(
        normalized,
        0.0,
        1.0,
    ).astype(np.float32)


def calculate_boundary_proximity(
    binary_segmentation: np.ndarray,
) -> np.ndarray:
    binary_segmentation = (
        binary_segmentation > 0
    )

    dilated = binary_dilation(
        binary_segmentation
    )

    eroded = binary_erosion(
        binary_segmentation
    )

    boundary = np.logical_xor(
        dilated,
        eroded,
    )

    if not np.any(boundary):
        return np.ones(
            binary_segmentation.shape,
            dtype=np.float32,
        )

    distance = distance_transform_edt(
        ~boundary
    ).astype(np.float32)

    proximity = 1.0 / (
        1.0 + distance
    )

    return proximity.astype(np.float32)


def build_camuf_feature_maps(
    *,
    mc_prediction: np.ndarray,
    tta_prediction: np.ndarray,
    ensemble_prediction: np.ndarray,
    mc_calibrated: np.ndarray,
    tta_calibrated: np.ndarray,
    ensemble_calibrated: np.ndarray,
    reference_threshold: float,
    flair: np.ndarray,
    local_window_size: int = 5,
) -> Dict[str, np.ndarray]:
    reference_probability = (
        ensemble_prediction
        .astype(np.float32)
    )

    reference_binary = (
        reference_probability
        >= reference_threshold
    ).astype(np.uint8)

    entropy = binary_entropy(
        reference_probability
    )

    confidence_margin = (
        2.0
        * np.abs(
            reference_probability - 0.5
        )
    ).astype(np.float32)

    prediction_stack = np.stack(
        [
            mc_prediction,
            tta_prediction,
            ensemble_prediction,
        ],
        axis=0,
    )

    prediction_disagreement = np.std(
        prediction_stack,
        axis=0,
    ).astype(np.float32)

    calibrated_stack = np.stack(
        [
            mc_calibrated,
            tta_calibrated,
            ensemble_calibrated,
        ],
        axis=0,
    )

    calibrated_disagreement = np.std(
        calibrated_stack,
        axis=0,
    ).astype(np.float32)

    boundary_proximity = (
        calculate_boundary_proximity(
            reference_binary
        )
    )

    local_mc = uniform_filter(
        mc_calibrated,
        size=local_window_size,
        mode="nearest",
    ).astype(np.float32)

    local_tta = uniform_filter(
        tta_calibrated,
        size=local_window_size,
        mode="nearest",
    ).astype(np.float32)

    local_ensemble = uniform_filter(
        ensemble_calibrated,
        size=local_window_size,
        mode="nearest",
    ).astype(np.float32)

    flair_gradient = (
        calculate_gradient_magnitude(
            flair
        )
    )

    feature_maps = {
        "mc_calibrated_error_probability":
            mc_calibrated.astype(np.float32),
        "tta_calibrated_error_probability":
            tta_calibrated.astype(np.float32),
        "ensemble_calibrated_error_probability":
            ensemble_calibrated.astype(np.float32),
        "reference_segmentation_probability":
            reference_probability,
        "reference_entropy":
            entropy,
        "reference_confidence_margin":
            confidence_margin,
        "prediction_disagreement":
            prediction_disagreement,
        "calibrated_uncertainty_disagreement":
            calibrated_disagreement,
        "boundary_proximity":
            boundary_proximity,
        "local_mean_mc_probability":
            local_mc,
        "local_mean_tta_probability":
            local_tta,
        "local_mean_ensemble_probability":
            local_ensemble,
        "flair_gradient_magnitude":
            flair_gradient,
    }

    return feature_maps


def extract_pixel_feature_vector(
    feature_maps: Dict[str, np.ndarray],
    row: int,
    column: int,
) -> np.ndarray:
    values = [
        float(
            feature_maps[feature_name][
                row,
                column,
            ]
        )
        for feature_name in FEATURE_NAMES
    ]

    return np.asarray(
        values,
        dtype=np.float32,
    )


def create_feature_stack(
    feature_maps: Dict[str, np.ndarray],
) -> np.ndarray:
    return np.stack(
        [
            feature_maps[feature_name]
            for feature_name in FEATURE_NAMES
        ],
        axis=-1,
    ).astype(np.float32)

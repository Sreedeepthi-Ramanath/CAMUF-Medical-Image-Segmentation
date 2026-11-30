from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.ndimage import (
    binary_erosion,
    distance_transform_edt,
    uniform_filter,
    sobel,
)


# ============================================================
# CONFIGURATION
# ============================================================

EXPERIMENT_DIR = Path(__file__).resolve().parent

IMAGE_DIR = (
    EXPERIMENT_DIR
    / "data"
    / "images"
)

CALIBRATION_CACHE_ROOT = (
    EXPERIMENT_DIR
    / "caches_calibration"
)

CACHE_DIRS = {
    "mc_dropout":
        CALIBRATION_CACHE_ROOT
        / "mc_dropout",

    "tta":
        CALIBRATION_CACHE_ROOT
        / "tta",

    "deep_ensemble":
        CALIBRATION_CACHE_ROOT
        / "deep_ensemble",
}

CALIBRATOR_DIR = (
    EXPERIMENT_DIR
    / "results"
    / "calibrators"
)

CAMUF_TRAIN_PATIENTS_PATH = (
    EXPERIMENT_DIR
    / "splits"
    / "camuf_train_patients.npy"
)

CAMUF_VALIDATION_PATIENTS_PATH = (
    EXPERIMENT_DIR
    / "splits"
    / "camuf_validation_patients.npy"
)

OUTPUT_DIR = (
    EXPERIMENT_DIR
    / "results"
    / "camuf"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# Exact settings from original 128x128 CAMUF
RANDOM_SEED = 42

TRAIN_SAMPLES_PER_CLASS = 150
VALIDATION_SAMPLES_PER_CLASS = 200

REFERENCE_THRESHOLD = 0.5
LOCAL_WINDOW_SIZE = 5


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


# ============================================================
# GENERAL HELPERS
# ============================================================

def get_patient_id(filename):
    return (
        filename
        .replace(".npz", "")
        .split("_slice_")[0]
    )


def squeeze_map(array):

    array = np.asarray(array)
    array = np.squeeze(array)

    if array.ndim != 2:
        raise ValueError(
            f"Expected HxW array, got {array.shape}"
        )

    return array.astype(
        np.float32
    )


def read_prediction(data):

    # Compatibility with both cache conventions.
    if "mean_prediction" in data.files:
        return squeeze_map(
            data["mean_prediction"]
        )

    if "mean_probability" in data.files:
        return squeeze_map(
            data["mean_probability"]
        )

    raise KeyError(
        "Cache contains neither "
        "'mean_prediction' nor "
        "'mean_probability'."
    )


# ============================================================
# EXACT ORIGINAL FEATURE FUNCTIONS
# ============================================================

def binary_entropy(
    probability,
    epsilon=1e-7,
):

    probability = np.clip(
        probability,
        epsilon,
        1.0 - epsilon,
    )

    entropy = -(
        probability
        * np.log(probability)
        +
        (1.0 - probability)
        * np.log(
            1.0 - probability
        )
    )

    # Original CAMUF normalization.
    return (
        entropy
        / np.log(2.0)
    ).astype(
        np.float32
    )


def calculate_boundary_proximity(
    binary_prediction,
    decay_scale=5.0,
):

    binary_prediction = (
        binary_prediction > 0
    )

    if not binary_prediction.any():

        return np.zeros(
            binary_prediction.shape,
            dtype=np.float32,
        )

    eroded = binary_erosion(
        binary_prediction,
        iterations=1,
        border_value=0,
    )

    boundary = np.logical_xor(
        binary_prediction,
        eroded,
    )

    if not boundary.any():

        return np.zeros(
            binary_prediction.shape,
            dtype=np.float32,
        )

    distance = (
        distance_transform_edt(
            ~boundary
        )
    )

    proximity = np.exp(
        -distance
        / decay_scale
    )

    return proximity.astype(
        np.float32
    )


def calculate_gradient_magnitude(
    image,
):

    # Exact axis convention from original CAMUF.
    gradient_x = sobel(
        image,
        axis=1,
        mode="nearest",
    )

    gradient_y = sobel(
        image,
        axis=0,
        mode="nearest",
    )

    magnitude = np.sqrt(
        gradient_x ** 2
        + gradient_y ** 2
    )

    scale = np.percentile(
        magnitude,
        99,
    )

    if scale > 0:
        magnitude = (
            magnitude / scale
        )

    magnitude = np.clip(
        magnitude,
        0,
        1,
    )

    return magnitude.astype(
        np.float32
    )


# ============================================================
# CALIBRATOR APPLICATION
# ============================================================

def apply_saved_calibrator(
    bundle,
    uncertainty,
):

    uncertainty = np.asarray(
        uncertainty,
        dtype=np.float64,
    )

    original_shape = (
        uncertainty.shape
    )

    flattened = (
        uncertainty.reshape(-1)
    )

    calibrator_type = bundle[
        "calibrator_type"
    ]

    calibrator = bundle[
        "calibrator"
    ]

    if calibrator_type == "isotonic":

        calibrated = (
            calibrator.predict(
                flattened
            )
        )

    elif calibrator_type == "logistic":

        calibrated = (
            calibrator.predict_proba(
                flattened.reshape(
                    -1,
                    1,
                )
            )[:, 1]
        )

    else:

        raise ValueError(
            "Unknown calibrator type: "
            f"{calibrator_type}"
        )

    calibrated = np.asarray(
        calibrated,
        dtype=np.float32,
    )

    calibrated = np.clip(
        calibrated,
        0.0,
        1.0,
    )

    return calibrated.reshape(
        original_shape
    )


# ============================================================
# PRIOR-CORRECTED WEIGHTS
# ============================================================

def compute_prior_corrected_weights(
    labels,
    true_error_rate,
):

    labels = np.asarray(
        labels,
        dtype=np.uint8,
    )

    sampled_error_rate = (
        labels.mean()
    )

    sampled_correct_rate = (
        1.0
        - sampled_error_rate
    )

    true_correct_rate = (
        1.0
        - true_error_rate
    )

    error_weight = (
        true_error_rate
        / max(
            sampled_error_rate,
            1e-12,
        )
    )

    correct_weight = (
        true_correct_rate
        / max(
            sampled_correct_rate,
            1e-12,
        )
    )

    weights = np.where(
        labels == 1,
        error_weight,
        correct_weight,
    ).astype(
        np.float32
    )

    weights /= weights.mean()

    return weights


# ============================================================
# LOAD CALIBRATORS
# ============================================================

calibrator_bundles = {}

for method in CACHE_DIRS:

    path = (
        CALIBRATOR_DIR
        / f"{method}_calibrator.joblib"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Calibrator not found: "
            f"{path}"
        )

    calibrator_bundles[
        method
    ] = joblib.load(
        path
    )


# ============================================================
# VERIFY CACHE SETS
# ============================================================

cache_filename_sets = {}

for method, directory in (
    CACHE_DIRS.items()
):

    if not directory.exists():

        raise FileNotFoundError(
            directory
        )

    cache_filename_sets[
        method
    ] = set(
        path.name
        for path
        in directory.glob(
            "*.npz"
        )
    )


common_filenames = sorted(
    cache_filename_sets[
        "mc_dropout"
    ]
    &
    cache_filename_sets[
        "tta"
    ]
    &
    cache_filename_sets[
        "deep_ensemble"
    ]
)

if len(common_filenames) != 8018:

    raise RuntimeError(
        "Expected 8018 common "
        "calibration cache files, "
        f"found {len(common_filenames)}."
    )


# ============================================================
# CAMUF PATIENT SPLITS
# ============================================================

camuf_train_patients = set(
    str(x)
    for x in np.load(
        CAMUF_TRAIN_PATIENTS_PATH,
        allow_pickle=True,
    )
)

camuf_validation_patients = set(
    str(x)
    for x in np.load(
        CAMUF_VALIDATION_PATIENTS_PATH,
        allow_pickle=True,
    )
)

if (
    camuf_train_patients
    & camuf_validation_patients
):

    raise RuntimeError(
        "CAMUF train/validation "
        "patient overlap detected."
    )


# ============================================================
# EXTRACT FEATURES FOR ONE SLICE
# ============================================================

def extract_slice_features(
    filename,
    reference_threshold=0.5,
    local_window_size=5,
):

    loaded = {}

    for method, directory in (
        CACHE_DIRS.items()
    ):

        path = (
            directory
            / filename
        )

        with np.load(
            path,
            allow_pickle=True,
        ) as data:

            loaded[
                method
            ] = {

                "prediction":
                    read_prediction(
                        data
                    ),

                "uncertainty":
                    squeeze_map(
                        data[
                            "uncertainty"
                        ]
                    ),

                "ground_truth":
                    squeeze_map(
                        data[
                            "ground_truth"
                        ]
                    ),
            }

    expected_shape = (
        loaded[
            "deep_ensemble"
        ][
            "prediction"
        ].shape
    )

    for method in CACHE_DIRS:

        if (
            loaded[
                method
            ][
                "prediction"
            ].shape
            != expected_shape
        ):

            raise ValueError(
                "Prediction shape "
                f"mismatch: {filename}"
            )

        if (
            loaded[
                method
            ][
                "uncertainty"
            ].shape
            != expected_shape
        ):

            raise ValueError(
                "Uncertainty shape "
                f"mismatch: {filename}"
            )

    ground_truth = (
        loaded[
            "deep_ensemble"
        ][
            "ground_truth"
        ]
        >= 0.5
    ).astype(
        np.uint8
    )

    # --------------------------------------------------------
    # Deep Ensemble = reference segmentation
    # --------------------------------------------------------

    reference_probability = (
        loaded[
            "deep_ensemble"
        ][
            "prediction"
        ]
    )

    reference_binary = (
        reference_probability
        >= reference_threshold
    ).astype(
        np.uint8
    )

    error_target = (
        reference_binary
        != ground_truth
    ).astype(
        np.uint8
    )

    # --------------------------------------------------------
    # Features 1-3:
    # calibrated probabilities of segmentation error
    # --------------------------------------------------------

    mc_calibrated = (
        apply_saved_calibrator(
            calibrator_bundles[
                "mc_dropout"
            ],
            loaded[
                "mc_dropout"
            ][
                "uncertainty"
            ],
        )
    )

    tta_calibrated = (
        apply_saved_calibrator(
            calibrator_bundles[
                "tta"
            ],
            loaded[
                "tta"
            ][
                "uncertainty"
            ],
        )
    )

    ensemble_calibrated = (
        apply_saved_calibrator(
            calibrator_bundles[
                "deep_ensemble"
            ],
            loaded[
                "deep_ensemble"
            ][
                "uncertainty"
            ],
        )
    )

    # --------------------------------------------------------
    # Features 4-6: reference confidence
    # --------------------------------------------------------

    entropy = binary_entropy(
        reference_probability
    )

    confidence_margin = (
        2.0
        * np.abs(
            reference_probability
            - 0.5
        )
    ).astype(
        np.float32
    )

    # --------------------------------------------------------
    # Feature 7: prediction disagreement
    # --------------------------------------------------------

    prediction_stack = np.stack(
        [
            loaded[
                "mc_dropout"
            ][
                "prediction"
            ],

            loaded[
                "tta"
            ][
                "prediction"
            ],

            loaded[
                "deep_ensemble"
            ][
                "prediction"
            ],
        ],
        axis=0,
    )

    prediction_disagreement = (
        np.std(
            prediction_stack,
            axis=0,
        )
        .astype(
            np.float32
        )
    )

    # --------------------------------------------------------
    # Feature 8: calibrated uncertainty disagreement
    # --------------------------------------------------------

    calibrated_stack = np.stack(
        [
            mc_calibrated,
            tta_calibrated,
            ensemble_calibrated,
        ],
        axis=0,
    )

    calibrated_disagreement = (
        np.std(
            calibrated_stack,
            axis=0,
        )
        .astype(
            np.float32
        )
    )

    # --------------------------------------------------------
    # Feature 9: boundary proximity
    # --------------------------------------------------------

    boundary_proximity = (
        calculate_boundary_proximity(
            reference_binary
        )
    )

    # --------------------------------------------------------
    # Features 10-12:
    # local calibrated uncertainty context
    # --------------------------------------------------------

    local_mc = uniform_filter(
        mc_calibrated,
        size=local_window_size,
        mode="nearest",
    ).astype(
        np.float32
    )

    local_tta = uniform_filter(
        tta_calibrated,
        size=local_window_size,
        mode="nearest",
    ).astype(
        np.float32
    )

    local_ensemble = uniform_filter(
        ensemble_calibrated,
        size=local_window_size,
        mode="nearest",
    ).astype(
        np.float32
    )

    # --------------------------------------------------------
    # Feature 13: FLAIR gradient magnitude
    # --------------------------------------------------------

    image_path = (
        IMAGE_DIR
        / filename.replace(
            ".npz",
            ".npy",
        )
    )

    if not image_path.exists():

        raise FileNotFoundError(
            image_path
        )

    image = np.load(
        image_path
    ).astype(
        np.float32
    )

    if image.shape != (
        4,
        240,
        240,
    ):

        raise ValueError(
            "Expected image shape "
            "(4,240,240), got "
            f"{image.shape}: "
            f"{image_path}"
        )

    flair = image[0]

    flair_gradient = (
        calculate_gradient_magnitude(
            flair
        )
    )

    # --------------------------------------------------------
    # Assemble all 13 features
    # --------------------------------------------------------

    feature_stack = np.stack(
        [
            mc_calibrated,
            tta_calibrated,
            ensemble_calibrated,
            reference_probability,
            entropy,
            confidence_margin,
            prediction_disagreement,
            calibrated_disagreement,
            boundary_proximity,
            local_mc,
            local_tta,
            local_ensemble,
            flair_gradient,
        ],
        axis=-1,
    ).astype(
        np.float32
    )

    if feature_stack.shape != (
        240,
        240,
        13,
    ):

        raise ValueError(
            "Unexpected feature shape "
            f"{feature_stack.shape} "
            f"for {filename}"
        )

    if not np.isfinite(
        feature_stack
    ).all():

        raise ValueError(
            "NaN/Inf detected in "
            f"{filename}"
        )

    return {
        "features":
            feature_stack,

        "target":
            error_target,

        "reference_probability":
            reference_probability,

        "ground_truth":
            ground_truth,

        "reference_prediction":
            reference_binary,
    }


# ============================================================
# BUILD SAMPLED CAMUF DATASET
# ============================================================

def build_camuf_feature_dataset(
    allowed_patients,
    samples_per_class_per_slice,
    random_seed=42,
    name="CAMUF",
):

    rng = np.random.default_rng(
        random_seed
    )

    feature_batches = []
    target_batches = []

    processed_slices = 0
    skipped_slices = 0

    total_pixels = 0
    total_error_pixels = 0

    per_patient_statistics = {}

    start_time = time.time()

    for filename in common_filenames:

        patient_id = (
            get_patient_id(
                filename
            )
        )

        if (
            patient_id
            not in allowed_patients
        ):

            skipped_slices += 1
            continue

        slice_data = (
            extract_slice_features(
                filename,
                reference_threshold=(
                    REFERENCE_THRESHOLD
                ),
                local_window_size=(
                    LOCAL_WINDOW_SIZE
                ),
            )
        )

        features = (
            slice_data[
                "features"
            ]
        )

        target = (
            slice_data[
                "target"
            ]
        )

        flat_features = (
            features.reshape(
                -1,
                features.shape[-1],
            )
        )

        flat_target = (
            target.reshape(-1)
        )

        error_indices = (
            np.flatnonzero(
                flat_target == 1
            )
        )

        correct_indices = (
            np.flatnonzero(
                flat_target == 0
            )
        )

        total_pixels += (
            flat_target.size
        )

        total_error_pixels += (
            error_indices.size
        )

        if (
            patient_id
            not in per_patient_statistics
        ):

            per_patient_statistics[
                patient_id
            ] = {
                "slices": 0,
                "pixels": 0,
                "errors": 0,
                "sampled_pixels": 0,
            }

        patient_stats = (
            per_patient_statistics[
                patient_id
            ]
        )

        patient_stats[
            "slices"
        ] += 1

        patient_stats[
            "pixels"
        ] += flat_target.size

        patient_stats[
            "errors"
        ] += error_indices.size

        selected_indices = []

        # ----------------------------------------------------
        # Sample error pixels
        # ----------------------------------------------------

        if error_indices.size > 0:

            error_count = min(
                samples_per_class_per_slice,
                error_indices.size,
            )

            selected_error_indices = (
                rng.choice(
                    error_indices,
                    size=error_count,
                    replace=False,
                )
            )

            selected_indices.append(
                selected_error_indices
            )

        # ----------------------------------------------------
        # Sample correct pixels
        # ----------------------------------------------------

        if correct_indices.size > 0:

            correct_count = min(
                samples_per_class_per_slice,
                correct_indices.size,
            )

            selected_correct_indices = (
                rng.choice(
                    correct_indices,
                    size=correct_count,
                    replace=False,
                )
            )

            selected_indices.append(
                selected_correct_indices
            )

        if not selected_indices:
            continue

        selected_indices = (
            np.concatenate(
                selected_indices
            )
        )

        # Exact original behavior.
        rng.shuffle(
            selected_indices
        )

        feature_batches.append(
            flat_features[
                selected_indices
            ]
        )

        target_batches.append(
            flat_target[
                selected_indices
            ]
        )

        patient_stats[
            "sampled_pixels"
        ] += selected_indices.size

        processed_slices += 1

        if (
            processed_slices
            % 500
            == 0
        ):

            elapsed = (
                time.time()
                - start_time
            ) / 60.0

            print(
                f"{name}: "
                f"{processed_slices:,} "
                f"slices processed "
                f"| {elapsed:.1f} min",
                flush=True,
            )

    if not feature_batches:

        raise RuntimeError(
            "No CAMUF feature "
            "samples created."
        )

    X = np.concatenate(
        feature_batches,
        axis=0,
    ).astype(
        np.float32
    )

    y = np.concatenate(
        target_batches,
        axis=0,
    ).astype(
        np.uint8
    )

    true_error_rate = (
        total_error_pixels
        / max(
            total_pixels,
            1,
        )
    )

    sample_weights = (
        compute_prior_corrected_weights(
            labels=y,
            true_error_rate=(
                true_error_rate
            ),
        )
    )

    return {
        "X":
            X,

        "y":
            y,

        "sample_weights":
            sample_weights,

        "processed_slices":
            processed_slices,

        "skipped_slices":
            skipped_slices,

        "total_pixels":
            int(
                total_pixels
            ),

        "total_error_pixels":
            int(
                total_error_pixels
            ),

        "true_error_rate":
            float(
                true_error_rate
            ),

        "sampled_error_rate":
            float(
                y.mean()
            ),

        "per_patient_statistics":
            per_patient_statistics,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 78)
    print(
        "240 x 240 CAMUF FEATURE DATASET"
    )
    print("=" * 78)

    print()
    print(
        "Common calibration slices:",
        len(
            common_filenames
        ),
    )

    print(
        "CAMUF training patients:",
        len(
            camuf_train_patients
        ),
    )

    print(
        "CAMUF validation patients:",
        len(
            camuf_validation_patients
        ),
    )

    print(
        "Feature count:",
        len(
            FEATURE_NAMES
        ),
    )

    print(
        "Training samples/class/slice:",
        TRAIN_SAMPLES_PER_CLASS,
    )

    print(
        "Validation samples/class/slice:",
        VALIDATION_SAMPLES_PER_CLASS,
    )

    print(
        "Local window:",
        LOCAL_WINDOW_SIZE,
    )

    print(
        "Reference threshold:",
        REFERENCE_THRESHOLD,
    )

    print()
    print("Calibrators:")

    for method in CACHE_DIRS:

        bundle = (
            calibrator_bundles[
                method
            ]
        )

        print(
            f"  {method:15s}: "
            f"{bundle['calibrator_type']}"
        )

    # --------------------------------------------------------
    # One-slice smoke test
    # --------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "ONE-SLICE FEATURE SMOKE TEST"
    )
    print("=" * 78)

    sample_filename = (
        common_filenames[0]
    )

    sample = (
        extract_slice_features(
            sample_filename,
            reference_threshold=(
                REFERENCE_THRESHOLD
            ),
            local_window_size=(
                LOCAL_WINDOW_SIZE
            ),
        )
    )

    print(
        "Filename:",
        sample_filename,
    )

    print(
        "Feature shape:",
        sample[
            "features"
        ].shape,
    )

    print(
        "Target shape:",
        sample[
            "target"
        ].shape,
    )

    print(
        "Error pixels:",
        int(
            sample[
                "target"
            ].sum()
        ),
    )

    print(
        "Finite:",
        np.isfinite(
            sample[
                "features"
            ]
        ).all(),
    )

    # --------------------------------------------------------
    # Training feature set
    # --------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "BUILDING CAMUF TRAINING DATA"
    )
    print("=" * 78)

    training = (
        build_camuf_feature_dataset(
            allowed_patients=(
                camuf_train_patients
            ),
            samples_per_class_per_slice=(
                TRAIN_SAMPLES_PER_CLASS
            ),
            random_seed=(
                RANDOM_SEED
            ),
            name="TRAIN",
        )
    )

    print()
    print(
        "Training X:",
        training["X"].shape,
    )

    print(
        "Training y:",
        training["y"].shape,
    )

    print(
        "Processed slices:",
        training[
            "processed_slices"
        ],
    )

    print(
        "Sampled error rate:",
        training[
            "sampled_error_rate"
        ],
    )

    print(
        "True error rate:",
        training[
            "true_error_rate"
        ],
    )

    print(
        "Weighted error fraction:",
        np.average(
            training["y"],
            weights=(
                training[
                    "sample_weights"
                ]
            ),
        ),
    )

    # --------------------------------------------------------
    # Validation feature set
    # --------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "BUILDING CAMUF VALIDATION DATA"
    )
    print("=" * 78)

    validation = (
        build_camuf_feature_dataset(
            allowed_patients=(
                camuf_validation_patients
            ),
            samples_per_class_per_slice=(
                VALIDATION_SAMPLES_PER_CLASS
            ),
            random_seed=(
                RANDOM_SEED
            ),
            name="VALIDATION",
        )
    )

    print()
    print(
        "Validation X:",
        validation["X"].shape,
    )

    print(
        "Validation y:",
        validation["y"].shape,
    )

    print(
        "Processed slices:",
        validation[
            "processed_slices"
        ],
    )

    print(
        "Sampled error rate:",
        validation[
            "sampled_error_rate"
        ],
    )

    print(
        "True error rate:",
        validation[
            "true_error_rate"
        ],
    )

    print(
        "Weighted error fraction:",
        np.average(
            validation["y"],
            weights=(
                validation[
                    "sample_weights"
                ]
            ),
        ),
    )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    for name, dataset in [
        ("training", training),
        ("validation", validation),
    ]:

        X = dataset["X"]
        y = dataset["y"]
        weights = (
            dataset[
                "sample_weights"
            ]
        )

        if X.shape[1] != 13:

            raise RuntimeError(
                f"{name}: expected "
                f"13 features."
            )

        if not np.isfinite(X).all():

            raise RuntimeError(
                f"{name}: NaN/Inf "
                f"found."
            )

        if not (
            X.shape[0]
            == y.shape[0]
            == weights.shape[0]
        ):

            raise RuntimeError(
                f"{name}: inconsistent "
                f"sample counts."
            )

    # --------------------------------------------------------
    # Save features
    # --------------------------------------------------------

    TRAIN_OUTPUT_PATH = (
        OUTPUT_DIR
        / "camuf_training_features_240.npz"
    )

    VALIDATION_OUTPUT_PATH = (
        OUTPUT_DIR
        / "camuf_validation_features_240.npz"
    )

    np.savez_compressed(
        TRAIN_OUTPUT_PATH,

        X=training["X"],

        y=training["y"],

        sample_weights=(
            training[
                "sample_weights"
            ]
        ),

        feature_names=np.array(
            FEATURE_NAMES
        ),

        true_error_rate=np.array(
            training[
                "true_error_rate"
            ],
            dtype=np.float64,
        ),
    )

    np.savez_compressed(
        VALIDATION_OUTPUT_PATH,

        X=validation["X"],

        y=validation["y"],

        sample_weights=(
            validation[
                "sample_weights"
            ]
        ),

        feature_names=np.array(
            FEATURE_NAMES
        ),

        true_error_rate=np.array(
            validation[
                "true_error_rate"
            ],
            dtype=np.float64,
        ),
    )

    # --------------------------------------------------------
    # Feature statistics
    # --------------------------------------------------------

    feature_statistics = (
        pd.DataFrame(
            {
                "Feature":
                    FEATURE_NAMES,

                "Train mean":
                    training[
                        "X"
                    ].mean(
                        axis=0
                    ),

                "Train std":
                    training[
                        "X"
                    ].std(
                        axis=0
                    ),

                "Train min":
                    training[
                        "X"
                    ].min(
                        axis=0
                    ),

                "Train max":
                    training[
                        "X"
                    ].max(
                        axis=0
                    ),

                "Validation mean":
                    validation[
                        "X"
                    ].mean(
                        axis=0
                    ),

                "Validation std":
                    validation[
                        "X"
                    ].std(
                        axis=0
                    ),
            }
        )
    )

    feature_statistics.to_csv(
        OUTPUT_DIR
        / "camuf_feature_statistics_240.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Feature separation
    # --------------------------------------------------------

    error_feature_means = (
        training[
            "X"
        ][
            training[
                "y"
            ] == 1
        ].mean(
            axis=0
        )
    )

    correct_feature_means = (
        training[
            "X"
        ][
            training[
                "y"
            ] == 0
        ].mean(
            axis=0
        )
    )

    feature_separation = (
        pd.DataFrame(
            {
                "Feature":
                    FEATURE_NAMES,

                "Mean on errors":
                    error_feature_means,

                "Mean on correct":
                    correct_feature_means,

                "Absolute difference":
                    np.abs(
                        error_feature_means
                        - correct_feature_means
                    ),
            }
        )
    )

    feature_separation.to_csv(
        OUTPUT_DIR
        / "camuf_feature_separation_240.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    metadata = {

        "resolution":
            [
                240,
                240,
            ],

        "reference_segmentation":
            (
                "deep_ensemble_"
                "mean_prediction"
            ),

        "reference_threshold":
            REFERENCE_THRESHOLD,

        "feature_count":
            len(
                FEATURE_NAMES
            ),

        "feature_names":
            FEATURE_NAMES,

        "local_window_size":
            LOCAL_WINDOW_SIZE,

        "training_patient_count":
            len(
                camuf_train_patients
            ),

        "validation_patient_count":
            len(
                camuf_validation_patients
            ),

        "training_sample_count":
            int(
                training[
                    "X"
                ].shape[0]
            ),

        "validation_sample_count":
            int(
                validation[
                    "X"
                ].shape[0]
            ),

        "training_true_error_rate":
            float(
                training[
                    "true_error_rate"
                ]
            ),

        "validation_true_error_rate":
            float(
                validation[
                    "true_error_rate"
                ]
            ),

        "training_samples_per_class_per_slice":
            TRAIN_SAMPLES_PER_CLASS,

        "validation_samples_per_class_per_slice":
            VALIDATION_SAMPLES_PER_CLASS,

        "random_seed":
            RANDOM_SEED,
    }

    METADATA_PATH = (
        OUTPUT_DIR
        / "camuf_feature_metadata_240.json"
    )

    with METADATA_PATH.open(
        "w"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
        )

    print()
    print("=" * 78)
    print(
        "CAMUF 240 FEATURE EXTRACTION COMPLETE"
    )
    print("=" * 78)

    print(
        "Training features:"
    )

    print(
        TRAIN_OUTPUT_PATH
    )

    print(
        "Validation features:"
    )

    print(
        VALIDATION_OUTPUT_PATH
    )

    print(
        "Metadata:"
    )

    print(
        METADATA_PATH
    )

    print()
    print(
        "Training X:",
        training[
            "X"
        ].shape,
    )

    print(
        "Validation X:",
        validation[
            "X"
        ].shape,
    )

    print(
        "Features:",
        len(
            FEATURE_NAMES
        ),
    )

    print("=" * 78)


if __name__ == "__main__":
    main()

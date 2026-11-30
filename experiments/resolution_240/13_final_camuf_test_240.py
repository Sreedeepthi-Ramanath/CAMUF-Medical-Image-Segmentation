from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from scipy.ndimage import (
    binary_erosion,
    distance_transform_edt,
    uniform_filter,
    sobel,
)

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

IMAGE_DIR = ROOT / "data" / "images"

CACHE_DIRS = {
    "mc_dropout":
        ROOT / "caches" / "mc_dropout",

    "tta":
        ROOT / "caches" / "tta",

    "deep_ensemble":
        ROOT / "caches" / "deep_ensemble",
}

TEST_PATIENTS_PATH = (
    ROOT / "splits" / "test_patients.npy"
)

CALIBRATOR_DIR = (
    ROOT / "results" / "calibrators"
)

MODEL_PATH = (
    ROOT
    / "results"
    / "camuf"
    / "models"
    / "camuf_mlp_240_best.pth"
)

SCALER_PATH = (
    ROOT
    / "results"
    / "camuf"
    / "models"
    / "camuf_mlp_240_scaler.joblib"
)

METADATA_PATH = (
    ROOT
    / "results"
    / "camuf"
    / "camuf_feature_metadata_240.json"
)

VALIDATION_SUMMARY_PATH = (
    ROOT
    / "results"
    / "evaluation"
    / "camuf_mlp_240_validation_summary.json"
)

CAMUF_TEST_OUTPUT_DIR = (
    ROOT
    / "results"
    / "camuf_test_cache_240"
)

EVAL_DIR = (
    ROOT
    / "results"
    / "evaluation"
)

CAMUF_TEST_OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EVAL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RANDOM_SEED = 42

ERROR_SAMPLES_PER_SLICE = 200
CORRECT_SAMPLES_PER_SLICE = 200


# ============================================================
# LOAD FROZEN CONFIGURATION
# ============================================================

with METADATA_PATH.open() as f:
    metadata = json.load(f)

FEATURE_NAMES = metadata["feature_names"]
LOCAL_WINDOW_SIZE = metadata["local_window_size"]
REFERENCE_THRESHOLD = metadata["reference_threshold"]

with VALIDATION_SUMMARY_PATH.open() as f:
    validation_summary = json.load(f)

# IMPORTANT: selected on validation set, frozen before test.
CAMUF_THRESHOLD = float(
    validation_summary["selected_threshold"]
)

print("Frozen test threshold:", CAMUF_THRESHOLD)


# ============================================================
# HELPERS
# ============================================================

def get_patient_id(filename):
    return (
        filename
        .replace(".npz", "")
        .split("_slice_")[0]
    )


def squeeze_map(array):
    array = np.squeeze(
        np.asarray(array)
    )

    if array.ndim != 2:
        raise ValueError(
            f"Expected HxW, got {array.shape}"
        )

    return array.astype(np.float32)


def read_prediction(data):

    if "mean_prediction" in data.files:
        return squeeze_map(
            data["mean_prediction"]
        )

    if "mean_probability" in data.files:
        return squeeze_map(
            data["mean_probability"]
        )

    raise KeyError(
        "No mean_prediction or mean_probability"
    )


def binary_entropy(
    probability,
    epsilon=1e-7
):
    probability = np.clip(
        probability,
        epsilon,
        1.0 - epsilon
    )

    entropy = -(
        probability * np.log(probability)
        +
        (1.0 - probability)
        * np.log(1.0 - probability)
    )

    return (
        entropy / np.log(2.0)
    ).astype(np.float32)


def calculate_boundary_proximity(
    binary_prediction,
    decay_scale=5.0
):
    binary_prediction = (
        binary_prediction > 0
    )

    if not binary_prediction.any():
        return np.zeros(
            binary_prediction.shape,
            dtype=np.float32
        )

    eroded = binary_erosion(
        binary_prediction,
        iterations=1,
        border_value=0
    )

    boundary = np.logical_xor(
        binary_prediction,
        eroded
    )

    if not boundary.any():
        return np.zeros(
            binary_prediction.shape,
            dtype=np.float32
        )

    distance = distance_transform_edt(
        ~boundary
    )

    return np.exp(
        -distance / decay_scale
    ).astype(np.float32)


def calculate_gradient_magnitude(image):

    gradient_x = sobel(
        image,
        axis=1,
        mode="nearest"
    )

    gradient_y = sobel(
        image,
        axis=0,
        mode="nearest"
    )

    magnitude = np.sqrt(
        gradient_x ** 2
        + gradient_y ** 2
    )

    scale = np.percentile(
        magnitude,
        99
    )

    if scale > 0:
        magnitude = magnitude / scale

    return np.clip(
        magnitude,
        0,
        1
    ).astype(np.float32)


def apply_saved_calibrator(
    bundle,
    uncertainty
):
    uncertainty = np.asarray(
        uncertainty,
        dtype=np.float64
    )

    original_shape = uncertainty.shape
    flat = uncertainty.reshape(-1)

    calibrator_type = bundle[
        "calibrator_type"
    ]

    calibrator = bundle[
        "calibrator"
    ]

    if calibrator_type == "isotonic":
        calibrated = calibrator.predict(
            flat
        )

    elif calibrator_type == "logistic":
        calibrated = calibrator.predict_proba(
            flat.reshape(-1, 1)
        )[:, 1]

    else:
        raise ValueError(
            calibrator_type
        )

    return np.clip(
        calibrated,
        0,
        1
    ).reshape(
        original_shape
    ).astype(np.float32)


# ============================================================
# LOAD CALIBRATORS
# ============================================================

calibrator_bundles = {}

for method in CACHE_DIRS:

    path = (
        CALIBRATOR_DIR
        / f"{method}_calibrator.joblib"
    )

    calibrator_bundles[
        method
    ] = joblib.load(path)


# ============================================================
# VERIFY TEST CACHE SET
# ============================================================

cache_sets = {}

for method, directory in CACHE_DIRS.items():

    cache_sets[method] = {
        p.name
        for p in directory.glob("*.npz")
    }

    print(
        method,
        len(cache_sets[method])
    )


common_names = sorted(
    cache_sets["mc_dropout"]
    & cache_sets["tta"]
    & cache_sets["deep_ensemble"]
)

if len(common_names) != 16434:
    raise RuntimeError(
        f"Expected 16434 common test caches, "
        f"found {len(common_names)}"
    )


test_patients = set(
    str(x)
    for x in np.load(
        TEST_PATIENTS_PATH,
        allow_pickle=True
    )
)

cache_patients = {
    get_patient_id(x)
    for x in common_names
}

print("Test patients:", len(test_patients))
print("Cache patients:", len(cache_patients))
print(
    "Unexpected cache patients:",
    len(cache_patients - test_patients)
)
print(
    "Missing test patients:",
    len(test_patients - cache_patients)
)

if cache_patients != test_patients:
    raise RuntimeError(
        "Test patient/cache mismatch"
    )


# ============================================================
# LOAD FROZEN SCALER / MODEL
# ============================================================

scaler = joblib.load(
    SCALER_PATH
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=False
)

if FEATURE_NAMES != checkpoint[
    "feature_names"
]:
    raise RuntimeError(
        "Feature order mismatch"
    )

if scaler.n_features_in_ != 13:
    raise RuntimeError(
        "Scaler feature mismatch"
    )


class CAMUFMLP(nn.Module):

    def __init__(
        self,
        input_features=13,
        hidden_1=32,
        hidden_2=16,
        dropout=0.2
    ):
        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                input_features,
                hidden_1
            ),

            nn.BatchNorm1d(
                hidden_1
            ),

            nn.ReLU(),

            nn.Dropout(
                dropout
            ),

            nn.Linear(
                hidden_1,
                hidden_2
            ),

            nn.BatchNorm1d(
                hidden_2
            ),

            nn.ReLU(),

            nn.Dropout(
                dropout
            ),

            nn.Linear(
                hidden_2,
                1
            ),
        )

    def forward(self, x):
        return self.network(
            x
        ).squeeze(-1)


DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

model = CAMUFMLP(
    input_features=checkpoint[
        "input_features"
    ],
    hidden_1=checkpoint[
        "hidden_1"
    ],
    hidden_2=checkpoint[
        "hidden_2"
    ],
    dropout=checkpoint[
        "dropout"
    ],
).to(DEVICE)

model.load_state_dict(
    checkpoint[
        "model_state_dict"
    ]
)

model.eval()

print("Device:", DEVICE)
print("Best epoch:", checkpoint["epoch"])


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_slice_features(filename):

    loaded = {}

    for method, directory in CACHE_DIRS.items():

        with np.load(
            directory / filename,
            allow_pickle=True
        ) as data:

            loaded[method] = {
                "prediction":
                    read_prediction(data),

                "uncertainty":
                    squeeze_map(
                        data["uncertainty"]
                    ),

                "ground_truth":
                    squeeze_map(
                        data["ground_truth"]
                    ),
            }


    ground_truth = (
        loaded[
            "deep_ensemble"
        ][
            "ground_truth"
        ]
        >= 0.5
    ).astype(np.uint8)


    reference_probability = (
        loaded[
            "deep_ensemble"
        ][
            "prediction"
        ]
    )

    reference_binary = (
        reference_probability
        >= REFERENCE_THRESHOLD
    ).astype(np.uint8)

    error_target = (
        reference_binary
        != ground_truth
    ).astype(np.uint8)


    mc_calibrated = apply_saved_calibrator(
        calibrator_bundles[
            "mc_dropout"
        ],
        loaded[
            "mc_dropout"
        ][
            "uncertainty"
        ]
    )

    tta_calibrated = apply_saved_calibrator(
        calibrator_bundles[
            "tta"
        ],
        loaded[
            "tta"
        ][
            "uncertainty"
        ]
    )

    ensemble_calibrated = apply_saved_calibrator(
        calibrator_bundles[
            "deep_ensemble"
        ],
        loaded[
            "deep_ensemble"
        ][
            "uncertainty"
        ]
    )


    entropy = binary_entropy(
        reference_probability
    )

    confidence_margin = (
        2.0
        * np.abs(
            reference_probability
            - 0.5
        )
    ).astype(np.float32)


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
        axis=0
    )

    prediction_disagreement = np.std(
        prediction_stack,
        axis=0
    ).astype(np.float32)


    calibrated_stack = np.stack(
        [
            mc_calibrated,
            tta_calibrated,
            ensemble_calibrated,
        ],
        axis=0
    )

    calibrated_disagreement = np.std(
        calibrated_stack,
        axis=0
    ).astype(np.float32)


    boundary_proximity = (
        calculate_boundary_proximity(
            reference_binary
        )
    )


    local_mc = uniform_filter(
        mc_calibrated,
        size=LOCAL_WINDOW_SIZE,
        mode="nearest"
    ).astype(np.float32)

    local_tta = uniform_filter(
        tta_calibrated,
        size=LOCAL_WINDOW_SIZE,
        mode="nearest"
    ).astype(np.float32)

    local_ensemble = uniform_filter(
        ensemble_calibrated,
        size=LOCAL_WINDOW_SIZE,
        mode="nearest"
    ).astype(np.float32)


    image = np.load(
        IMAGE_DIR
        / filename.replace(
            ".npz",
            ".npy"
        )
    ).astype(np.float32)

    if image.shape != (
        4,
        240,
        240
    ):
        raise ValueError(
            f"Unexpected image shape "
            f"{image.shape}"
        )

    flair_gradient = (
        calculate_gradient_magnitude(
            image[0]
        )
    )


    features = np.stack(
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
        axis=-1
    ).astype(np.float32)


    if features.shape != (
        240,
        240,
        13
    ):
        raise ValueError(
            features.shape
        )


    return {
        "features":
            features,

        "target":
            error_target,

        "reference_probability":
            reference_probability,

        "reference_prediction":
            reference_binary,

        "ground_truth":
            ground_truth,
    }


# ============================================================
# GENERATE FROZEN CAMUF TEST PREDICTIONS
# ============================================================

def generate_test_predictions():

    start = time.time()

    failed = []

    existing = len(
        list(
            CAMUF_TEST_OUTPUT_DIR.glob(
                "*.npz"
            )
        )
    )

    print(
        "Existing CAMUF test caches:",
        existing
    )


    for index, filename in enumerate(
        common_names,
        start=1
    ):

        output_path = (
            CAMUF_TEST_OUTPUT_DIR
            / filename
        )

        if output_path.exists():
            continue

        try:

            result = (
                extract_slice_features(
                    filename
                )
            )

            feature_map = result[
                "features"
            ]

            h, w, c = (
                feature_map.shape
            )

            flat_features = (
                feature_map.reshape(
                    -1,
                    c
                )
            )

            scaled = (
                scaler.transform(
                    flat_features
                )
                .astype(
                    np.float32
                )
            )


            # Run in chunks to avoid unnecessary RAM/GPU spikes.
            predictions = []

            CHUNK = 32768

            with torch.no_grad():

                for start_idx in range(
                    0,
                    scaled.shape[0],
                    CHUNK
                ):

                    chunk = scaled[
                        start_idx:
                        start_idx + CHUNK
                    ]

                    tensor = (
                        torch.from_numpy(
                            chunk
                        )
                        .to(
                            DEVICE
                        )
                    )

                    probability = (
                        torch.sigmoid(
                            model(
                                tensor
                            )
                        )
                        .cpu()
                        .numpy()
                    )

                    predictions.append(
                        probability
                    )


            camuf_probability = (
                np.concatenate(
                    predictions
                )
                .reshape(
                    h,
                    w
                )
            )


            np.savez_compressed(
                output_path,

                camuf_probability=(
                    camuf_probability
                    .astype(
                        np.float32
                    )
                ),

                error_target=(
                    result[
                        "target"
                    ]
                    .astype(
                        np.uint8
                    )
                ),

                reference_probability=(
                    result[
                        "reference_probability"
                    ]
                    .astype(
                        np.float32
                    )
                ),

                reference_prediction=(
                    result[
                        "reference_prediction"
                    ]
                    .astype(
                        np.uint8
                    )
                ),

                ground_truth=(
                    result[
                        "ground_truth"
                    ]
                    .astype(
                        np.uint8
                    )
                ),

                source_filename=(
                    filename
                ),
            )


        except Exception as error:

            failed.append(
                {
                    "filename":
                        filename,

                    "error":
                        str(
                            error
                        ),
                }
            )


        if index % 500 == 0:

            elapsed = (
                time.time()
                - start
            ) / 60.0

            saved = len(
                list(
                    CAMUF_TEST_OUTPUT_DIR.glob(
                        "*.npz"
                    )
                )
            )

            print(
                f"Processed "
                f"{index:,}/"
                f"{len(common_names):,}"
                f" | saved={saved:,}"
                f" | failed={len(failed)}"
                f" | {elapsed:.1f} min",
                flush=True
            )


    return failed


# ============================================================
# ECE
# ============================================================

def expected_calibration_error(
    y_true,
    probabilities,
    sample_weight=None,
    n_bins=15
):

    y_true = np.asarray(
        y_true
    )

    probabilities = np.asarray(
        probabilities
    )

    if sample_weight is None:

        sample_weight = (
            np.ones_like(
                probabilities,
                dtype=np.float64
            )
        )

    else:

        sample_weight = (
            np.asarray(
                sample_weight,
                dtype=np.float64
            )
        )


    bin_edges = np.linspace(
        0.0,
        1.0,
        n_bins + 1
    )


    bin_ids = np.digitize(
        probabilities,
        bin_edges[1:-1],
        right=False
    )


    total_weight = (
        sample_weight.sum()
    )

    ece = 0.0


    for bin_index in range(
        n_bins
    ):

        mask = (
            bin_ids
            == bin_index
        )

        if not np.any(mask):
            continue


        bin_weight = (
            sample_weight[
                mask
            ].sum()
        )


        mean_confidence = (
            np.average(
                probabilities[
                    mask
                ],
                weights=(
                    sample_weight[
                        mask
                    ]
                )
            )
        )


        observed_error_rate = (
            np.average(
                y_true[
                    mask
                ],
                weights=(
                    sample_weight[
                        mask
                    ]
                )
            )
        )


        ece += (
            bin_weight
            / total_weight
        ) * abs(
            mean_confidence
            - observed_error_rate
        )


    return float(ece)


# ============================================================
# FINAL TEST METRICS
# ============================================================

def evaluate_final_test():

    files = sorted(
        CAMUF_TEST_OUTPUT_DIR.glob(
            "*.npz"
        )
    )

    if len(files) != 16434:

        raise RuntimeError(
            f"Expected 16434 CAMUF test files, "
            f"found {len(files)}"
        )


    rng = np.random.default_rng(
        RANDOM_SEED
    )


    sampled_targets = []
    sampled_scores = []
    sampled_weights = []


    total_error_pixels = 0
    total_correct_pixels = 0


    for index, path in enumerate(
        files,
        start=1
    ):

        with np.load(
            path
        ) as data:

            target = (
                data[
                    "error_target"
                ]
                .reshape(-1)
            )

            score = (
                data[
                    "camuf_probability"
                ]
                .reshape(-1)
            )


        error_indices = (
            np.flatnonzero(
                target == 1
            )
        )

        correct_indices = (
            np.flatnonzero(
                target == 0
            )
        )


        n_errors = len(
            error_indices
        )

        n_correct = len(
            correct_indices
        )


        total_error_pixels += (
            n_errors
        )

        total_correct_pixels += (
            n_correct
        )


        selected_error_count = min(
            ERROR_SAMPLES_PER_SLICE,
            n_errors
        )

        selected_correct_count = min(
            CORRECT_SAMPLES_PER_SLICE,
            n_correct
        )


        if selected_error_count > 0:

            selected = rng.choice(
                error_indices,
                size=(
                    selected_error_count
                ),
                replace=False
            )

            sampled_targets.append(
                target[
                    selected
                ]
            )

            sampled_scores.append(
                score[
                    selected
                ]
            )

            sampled_weights.append(
                np.full(
                    selected_error_count,
                    n_errors
                    / selected_error_count,
                    dtype=np.float64
                )
            )


        if selected_correct_count > 0:

            selected = rng.choice(
                correct_indices,
                size=(
                    selected_correct_count
                ),
                replace=False
            )

            sampled_targets.append(
                target[
                    selected
                ]
            )

            sampled_scores.append(
                score[
                    selected
                ]
            )

            sampled_weights.append(
                np.full(
                    selected_correct_count,
                    n_correct
                    / selected_correct_count,
                    dtype=np.float64
                )
            )


        if index % 3000 == 0:

            print(
                "Metric sampling:",
                index,
                "/",
                len(files),
                flush=True
            )


    y_test = np.concatenate(
        sampled_targets
    )

    p_test = np.concatenate(
        sampled_scores
    )

    w_test = np.concatenate(
        sampled_weights
    )


    true_error_rate = (
        total_error_pixels
        /
        (
            total_error_pixels
            + total_correct_pixels
        )
    )


    weighted_sample_error_rate = (
        np.average(
            y_test,
            weights=w_test
        )
    )


    test_auroc = roc_auc_score(
        y_test,
        p_test,
        sample_weight=w_test
    )


    test_auprc = (
        average_precision_score(
            y_test,
            p_test,
            sample_weight=w_test
        )
    )


    test_brier = (
        brier_score_loss(
            y_test,
            p_test,
            sample_weight=w_test
        )
    )


    test_ece = (
        expected_calibration_error(
            y_test,
            p_test,
            sample_weight=w_test,
            n_bins=15
        )
    )


    predicted_error = (
        p_test
        >= CAMUF_THRESHOLD
    ).astype(
        np.uint8
    )


    test_precision = precision_score(
        y_test,
        predicted_error,
        sample_weight=w_test,
        zero_division=0
    )


    test_recall = recall_score(
        y_test,
        predicted_error,
        sample_weight=w_test,
        zero_division=0
    )


    test_f1 = f1_score(
        y_test,
        predicted_error,
        sample_weight=w_test,
        zero_division=0
    )


    tn, fp, fn, tp = (
        confusion_matrix(
            y_test,
            predicted_error,
            sample_weight=w_test,
            labels=[
                0,
                1
            ]
        ).ravel()
    )


    specificity = (
        tn
        / max(
            tn + fp,
            1e-12
        )
    )


    false_positive_rate = (
        fp
        / max(
            fp + tn,
            1e-12
        )
    )


    flagged_fraction = (
        np.average(
            predicted_error,
            weights=w_test
        )
    )


    summary = {

        "method":
            "CAMUF-MLP",

        "resolution":
            240,

        "test_patient_count":
            len(
                test_patients
            ),

        "test_slice_count":
            len(
                files
            ),

        "total_test_pixels":
            int(
                total_error_pixels
                + total_correct_pixels
            ),

        "true_error_pixels":
            int(
                total_error_pixels
            ),

        "true_error_rate":
            float(
                true_error_rate
            ),

        "weighted_sample_error_rate":
            float(
                weighted_sample_error_rate
            ),

        "auroc":
            float(
                test_auroc
            ),

        "weighted_auprc":
            float(
                test_auprc
            ),

        "brier_score":
            float(
                test_brier
            ),

        "ece":
            float(
                test_ece
            ),

        "selected_threshold":
            float(
                CAMUF_THRESHOLD
            ),

        "precision":
            float(
                test_precision
            ),

        "recall":
            float(
                test_recall
            ),

        "f1":
            float(
                test_f1
            ),

        "specificity":
            float(
                specificity
            ),

        "false_positive_rate":
            float(
                false_positive_rate
            ),

        "flagged_pixel_fraction":
            float(
                flagged_fraction
            ),
    }


    SUMMARY_PATH = (
        EVAL_DIR
        / "camuf_mlp_240_final_test_summary.json"
    )


    with SUMMARY_PATH.open(
        "w"
    ) as f:

        json.dump(
            summary,
            f,
            indent=2
        )


    print()
    print("=" * 78)
    print(
        "CAMUF-MLP 240 FINAL HELD-OUT TEST RESULTS"
    )
    print("=" * 78)

    print(
        "Test patients:",
        len(
            test_patients
        )
    )

    print(
        "Test slices:",
        len(
            files
        )
    )

    print(
        "True error rate:",
        f"{true_error_rate:.8f}"
    )

    print(
        "Weighted sampled error rate:",
        f"{weighted_sample_error_rate:.8f}"
    )

    print()
    print(
        "AUROC:",
        f"{test_auroc:.6f}"
    )

    print(
        "Weighted AUPRC:",
        f"{test_auprc:.6f}"
    )

    print(
        "Brier:",
        f"{test_brier:.6f}"
    )

    print(
        "ECE:",
        f"{test_ece:.6f}"
    )

    print()
    print(
        "Frozen threshold:",
        f"{CAMUF_THRESHOLD:.6f}"
    )

    print(
        "Precision:",
        f"{test_precision:.6f}"
    )

    print(
        "Recall:",
        f"{test_recall:.6f}"
    )

    print(
        "F1:",
        f"{test_f1:.6f}"
    )

    print(
        "Specificity:",
        f"{specificity:.6f}"
    )

    print(
        "FPR:",
        f"{false_positive_rate:.6f}"
    )

    print(
        "Flagged fraction:",
        f"{flagged_fraction:.6f}"
    )

    print()
    print(
        "Saved:",
        SUMMARY_PATH
    )

    print("=" * 78)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 78)
    print(
        "240 x 240 FINAL CAMUF TEST EVALUATION"
    )
    print("=" * 78)

    print(
        "Test slices:",
        len(
            common_names
        )
    )

    print(
        "Test patients:",
        len(
            test_patients
        )
    )

    print(
        "Feature count:",
        len(
            FEATURE_NAMES
        )
    )

    print(
        "Frozen threshold:",
        CAMUF_THRESHOLD
    )

    print(
        "Device:",
        DEVICE
    )

    failed = (
        generate_test_predictions()
    )

    print()
    print(
        "Failed files:",
        len(
            failed
        )
    )

    final_count = len(
        list(
            CAMUF_TEST_OUTPUT_DIR.glob(
                "*.npz"
            )
        )
    )

    print(
        "Final CAMUF caches:",
        final_count
    )

    if failed:

        FAILURE_PATH = (
            EVAL_DIR
            / "camuf_240_test_failures.json"
        )

        with FAILURE_PATH.open(
            "w"
        ) as f:

            json.dump(
                failed,
                f,
                indent=2
            )

        raise RuntimeError(
            "Some test slices failed."
        )


    if final_count != 16434:

        raise RuntimeError(
            "Incomplete CAMUF test cache."
        )


    evaluate_final_test()

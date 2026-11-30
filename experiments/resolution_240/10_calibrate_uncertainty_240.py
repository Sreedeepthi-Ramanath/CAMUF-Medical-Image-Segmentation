from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    log_loss,
)


# ============================================================
# CONFIGURATION
# ============================================================

EXPERIMENT_DIR = Path(__file__).resolve().parent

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

CALIBRATOR_OUTPUT_DIR = (
    EXPERIMENT_DIR
    / "results"
    / "calibrators"
)

METRIC_OUTPUT_DIR = (
    EXPERIMENT_DIR
    / "results"
    / "metrics"
)

CALIBRATOR_OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

METRIC_OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


RANDOM_SEED = 42

# Exact values used in the original 128×128 experiment.
TRAIN_SAMPLES_PER_CLASS = 250
VALIDATION_SAMPLES_PER_CLASS = 250

ECE_BINS = 15


# ============================================================
# HELPERS
# ============================================================

def get_patient_id_from_cache(
    cache_path: Path,
    filename: str,
) -> str:

    with np.load(
        cache_path,
        allow_pickle=True,
    ) as data:

        if "patient_id" in data.files:

            patient_id = data[
                "patient_id"
            ]

            if isinstance(
                patient_id,
                np.ndarray,
            ):
                patient_id = (
                    patient_id.item()
                )

            return str(
                patient_id
            )

    # Fallback for caches that do not explicitly
    # contain patient_id.
    source_name = filename.replace(
        ".npz",
        ".npy",
    )

    return source_name.split(
        "_slice_"
    )[0]


def get_probability_array(data):

    """
    Support both cache conventions used
    during the 240×240 experiment.
    """

    if "mean_prediction" in data.files:

        probability = data[
            "mean_prediction"
        ]

    elif "mean_probability" in data.files:

        probability = data[
            "mean_probability"
        ]

    else:

        raise KeyError(
            "Cache contains neither "
            "'mean_prediction' nor "
            "'mean_probability'."
        )

    return probability.astype(
        np.float32
    )


# ============================================================
# SAMPLE UNCERTAINTY / ERROR PAIRS
# ============================================================

def sample_uncertainty_error_pairs(
    cache_directory: Path,
    allowed_patients: set[str],
    samples_per_class_per_slice: int = 250,
    random_seed: int = 42,
):

    rng = np.random.default_rng(
        random_seed
    )

    sampled_uncertainty = []
    sampled_error_labels = []
    sampled_patient_ids = []

    cache_files = sorted(
        cache_directory.glob(
            "*.npz"
        )
    )

    if not cache_files:

        raise RuntimeError(
            f"No cache files found in "
            f"{cache_directory}"
        )

    processed_slices = 0
    skipped_slices = 0

    total_pixels = 0
    total_error_pixels = 0

    for file_index, cache_path in enumerate(
        cache_files,
        start=1,
    ):

        filename = cache_path.name

        patient_id = (
            get_patient_id_from_cache(
                cache_path,
                filename,
            )
        )

        if patient_id not in allowed_patients:

            skipped_slices += 1
            continue

        with np.load(
            cache_path,
            allow_pickle=True,
        ) as data:

            probability = (
                get_probability_array(
                    data
                )
            )

            uncertainty = data[
                "uncertainty"
            ].astype(
                np.float32
            )

            ground_truth = (
                data[
                    "ground_truth"
                ]
                >= 0.5
            ).astype(
                np.uint8
            )

        if not (
            probability.shape
            == uncertainty.shape
            == ground_truth.shape
        ):

            raise ValueError(
                f"Shape mismatch in "
                f"{filename}: "
                f"{probability.shape}, "
                f"{uncertainty.shape}, "
                f"{ground_truth.shape}"
            )

        prediction = (
            probability
            >= 0.5
        ).astype(
            np.uint8
        )

        error_mask = (
            prediction
            != ground_truth
        )

        correct_mask = (
            ~error_mask
        )

        error_values = (
            uncertainty[
                error_mask
            ]
        )

        correct_values = (
            uncertainty[
                correct_mask
            ]
        )

        total_pixels += int(
            error_mask.size
        )

        total_error_pixels += int(
            error_mask.sum()
        )

        # ----------------------------------------------------
        # Sample error pixels
        # ----------------------------------------------------

        if error_values.size > 0:

            error_count = min(
                samples_per_class_per_slice,
                error_values.size,
            )

            indices = rng.choice(
                error_values.size,
                size=error_count,
                replace=False,
            )

            sampled_uncertainty.append(
                error_values[
                    indices
                ]
            )

            sampled_error_labels.append(
                np.ones(
                    error_count,
                    dtype=np.uint8,
                )
            )

            sampled_patient_ids.extend(
                [patient_id]
                * error_count
            )

        # ----------------------------------------------------
        # Sample correct pixels
        # ----------------------------------------------------

        if correct_values.size > 0:

            correct_count = min(
                samples_per_class_per_slice,
                correct_values.size,
            )

            indices = rng.choice(
                correct_values.size,
                size=correct_count,
                replace=False,
            )

            sampled_uncertainty.append(
                correct_values[
                    indices
                ]
            )

            sampled_error_labels.append(
                np.zeros(
                    correct_count,
                    dtype=np.uint8,
                )
            )

            sampled_patient_ids.extend(
                [patient_id]
                * correct_count
            )

        processed_slices += 1

        if processed_slices % 1000 == 0:

            print(
                f"    processed "
                f"{processed_slices:,} "
                f"allowed slices",
                flush=True,
            )

    if not sampled_uncertainty:

        raise RuntimeError(
            "No uncertainty samples "
            "were collected."
        )

    uncertainty_values = (
        np.concatenate(
            sampled_uncertainty
        )
        .astype(
            np.float64
        )
    )

    error_labels = (
        np.concatenate(
            sampled_error_labels
        )
        .astype(
            np.uint8
        )
    )

    patient_ids = np.asarray(
        sampled_patient_ids
    )

    true_error_rate = (
        total_error_pixels
        / max(
            total_pixels,
            1,
        )
    )

    return {
        "uncertainty":
            uncertainty_values,

        "labels":
            error_labels,

        "patient_ids":
            patient_ids,

        "processed_slices":
            processed_slices,

        "skipped_slices":
            skipped_slices,

        "total_pixels":
            total_pixels,

        "total_error_pixels":
            total_error_pixels,

        "true_error_rate":
            true_error_rate,
    }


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
        np.float64
    )

    # Same normalization used by the
    # original experiment.
    weights /= weights.mean()

    return weights


# ============================================================
# CALIBRATION METRICS
# ============================================================

def expected_calibration_error(
    probabilities,
    labels,
    sample_weight=None,
    n_bins=15,
):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    labels = np.asarray(
        labels,
        dtype=np.uint8,
    )

    if sample_weight is None:

        sample_weight = np.ones_like(
            probabilities,
            dtype=np.float64,
        )

    else:

        sample_weight = np.asarray(
            sample_weight,
            dtype=np.float64,
        )

    bin_edges = np.linspace(
        0.0,
        1.0,
        n_bins + 1,
    )

    bin_indices = np.digitize(
        probabilities,
        bin_edges[1:-1],
        right=False,
    )

    total_weight = (
        sample_weight.sum()
    )

    ece = 0.0
    bin_statistics = []

    for bin_index in range(
        n_bins
    ):

        mask = (
            bin_indices
            == bin_index
        )

        if not mask.any():
            continue

        bin_weights = (
            sample_weight[
                mask
            ]
        )

        bin_weight = (
            bin_weights.sum()
        )

        mean_confidence = (
            np.average(
                probabilities[
                    mask
                ],
                weights=bin_weights,
            )
        )

        observed_error_rate = (
            np.average(
                labels[
                    mask
                ],
                weights=bin_weights,
            )
        )

        fraction = (
            bin_weight
            / max(
                total_weight,
                1e-12,
            )
        )

        ece += (
            fraction
            * abs(
                mean_confidence
                - observed_error_rate
            )
        )

        bin_statistics.append(
            {
                "bin":
                    int(
                        bin_index
                    ),

                "mean_probability":
                    float(
                        mean_confidence
                    ),

                "observed_error_rate":
                    float(
                        observed_error_rate
                    ),

                "weight_fraction":
                    float(
                        fraction
                    ),

                "sample_count":
                    int(
                        mask.sum()
                    ),
            }
        )

    return (
        float(ece),
        bin_statistics,
    )


def weighted_brier_score(
    labels,
    probabilities,
    sample_weight=None,
):

    labels = np.asarray(
        labels,
        dtype=np.float64,
    )

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    errors = (
        probabilities
        - labels
    ) ** 2

    if sample_weight is None:

        return float(
            errors.mean()
        )

    return float(
        np.average(
            errors,
            weights=sample_weight,
        )
    )


# ============================================================
# FIT CALIBRATORS
# ============================================================

def fit_calibrators(
    uncertainty_values,
    error_labels,
    sample_weights,
):

    uncertainty_values = np.asarray(
        uncertainty_values,
        dtype=np.float64,
    )

    error_labels = np.asarray(
        error_labels,
        dtype=np.uint8,
    )

    isotonic = IsotonicRegression(
        y_min=0.0,
        y_max=1.0,
        increasing=True,
        out_of_bounds="clip",
    )

    isotonic.fit(
        uncertainty_values,
        error_labels,
        sample_weight=sample_weights,
    )

    logistic = LogisticRegression(
        random_state=RANDOM_SEED,
        max_iter=1000,
    )

    logistic.fit(
        uncertainty_values.reshape(
            -1,
            1,
        ),
        error_labels,
        sample_weight=sample_weights,
    )

    return {
        "isotonic":
            isotonic,

        "logistic":
            logistic,
    }


def predict_calibrated_probability(
    calibrator,
    calibrator_type,
    uncertainty_values,
):

    uncertainty_values = np.asarray(
        uncertainty_values,
        dtype=np.float64,
    )

    if calibrator_type == "isotonic":

        return calibrator.predict(
            uncertainty_values
        )

    if calibrator_type == "logistic":

        return calibrator.predict_proba(
            uncertainty_values.reshape(
                -1,
                1,
            )
        )[:, 1]

    raise ValueError(
        f"Unknown calibrator type: "
        f"{calibrator_type}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 78)
    print(
        "240 x 240 UNCERTAINTY CALIBRATION"
    )
    print("=" * 78)

    start_time = time.time()

    # --------------------------------------------------------
    # Safety checks
    # --------------------------------------------------------

    for method, directory in (
        CACHE_DIRS.items()
    ):

        if not directory.exists():

            raise FileNotFoundError(
                directory
            )

        cache_count = len(
            list(
                directory.glob(
                    "*.npz"
                )
            )
        )

        print(
            f"{method:15s}: "
            f"{cache_count:,} "
            f"calibration caches"
        )

        if cache_count != 8018:

            raise RuntimeError(
                f"Expected 8018 caches "
                f"for {method}, "
                f"found {cache_count}."
            )

    # --------------------------------------------------------
    # Load CAMUF split
    # --------------------------------------------------------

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

    print()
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

    overlap = (
        camuf_train_patients
        & camuf_validation_patients
    )

    print(
        "Train/validation overlap:",
        len(
            overlap
        ),
    )

    if overlap:

        raise RuntimeError(
            "CAMUF train/validation "
            "patient leakage detected."
        )

    # --------------------------------------------------------
    # Collect samples
    # --------------------------------------------------------

    training_samples = {}
    validation_samples = {}

    for method, directory in (
        CACHE_DIRS.items()
    ):

        print()
        print("-" * 78)
        print(
            "METHOD:",
            method
        )
        print("-" * 78)

        print(
            "Collecting CAMUF-training "
            "uncertainty/error samples..."
        )

        training_samples[
            method
        ] = (
            sample_uncertainty_error_pairs(
                cache_directory=directory,
                allowed_patients=(
                    camuf_train_patients
                ),
                samples_per_class_per_slice=(
                    TRAIN_SAMPLES_PER_CLASS
                ),
                random_seed=RANDOM_SEED,
            )
        )

        train_data = (
            training_samples[
                method
            ]
        )

        print(
            "Training samples:",
            f"{len(train_data['labels']):,}",
        )

        print(
            "Training slices:",
            train_data[
                "processed_slices"
            ],
        )

        print(
            "True training error rate:",
            f"{train_data['true_error_rate']:.8f}",
        )

        print(
            "Sampled error fraction:",
            f"{train_data['labels'].mean():.6f}",
        )

        train_weights = (
            compute_prior_corrected_weights(
                labels=(
                    train_data[
                        "labels"
                    ]
                ),
                true_error_rate=(
                    train_data[
                        "true_error_rate"
                    ]
                ),
            )
        )

        print(
            "Weighted error fraction:",
            f"{np.average(train_data['labels'], weights=train_weights):.8f}",
        )

        print()
        print(
            "Collecting CAMUF-validation "
            "uncertainty/error samples..."
        )

        validation_samples[
            method
        ] = (
            sample_uncertainty_error_pairs(
                cache_directory=directory,
                allowed_patients=(
                    camuf_validation_patients
                ),
                samples_per_class_per_slice=(
                    VALIDATION_SAMPLES_PER_CLASS
                ),
                random_seed=RANDOM_SEED,
            )
        )

        validation_data = (
            validation_samples[
                method
            ]
        )

        print(
            "Validation samples:",
            f"{len(validation_data['labels']):,}",
        )

        print(
            "Validation slices:",
            validation_data[
                "processed_slices"
            ],
        )

        print(
            "True validation error rate:",
            f"{validation_data['true_error_rate']:.8f}",
        )

    # --------------------------------------------------------
    # Fit candidate calibrators
    # --------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "FITTING CANDIDATE CALIBRATORS"
    )
    print("=" * 78)

    candidate_calibrators = {}

    for method in CACHE_DIRS:

        train_data = (
            training_samples[
                method
            ]
        )

        train_weights = (
            compute_prior_corrected_weights(
                labels=(
                    train_data[
                        "labels"
                    ]
                ),
                true_error_rate=(
                    train_data[
                        "true_error_rate"
                    ]
                ),
            )
        )

        candidate_calibrators[
            method
        ] = fit_calibrators(
            uncertainty_values=(
                train_data[
                    "uncertainty"
                ]
            ),
            error_labels=(
                train_data[
                    "labels"
                ]
            ),
            sample_weights=(
                train_weights
            ),
        )

        print(
            "Fitted isotonic + logistic:",
            method,
        )

    # --------------------------------------------------------
    # Evaluate on CAMUF validation patients
    # --------------------------------------------------------

    calibration_results = []

    print()
    print("=" * 78)
    print(
        "VALIDATION CALIBRATION RESULTS"
    )
    print("=" * 78)

    for method in CACHE_DIRS:

        validation_data = (
            validation_samples[
                method
            ]
        )

        validation_uncertainty = (
            validation_data[
                "uncertainty"
            ]
        )

        validation_labels = (
            validation_data[
                "labels"
            ]
        )

        validation_weights = (
            compute_prior_corrected_weights(
                labels=(
                    validation_labels
                ),
                true_error_rate=(
                    validation_data[
                        "true_error_rate"
                    ]
                ),
            )
        )

        raw_auroc = (
            roc_auc_score(
                validation_labels,
                validation_uncertainty,
            )
        )

        for (
            calibrator_type,
            calibrator,
        ) in candidate_calibrators[
            method
        ].items():

            probabilities = (
                predict_calibrated_probability(
                    calibrator=calibrator,
                    calibrator_type=(
                        calibrator_type
                    ),
                    uncertainty_values=(
                        validation_uncertainty
                    ),
                )
            )

            brier = (
                weighted_brier_score(
                    labels=(
                        validation_labels
                    ),
                    probabilities=(
                        probabilities
                    ),
                    sample_weight=(
                        validation_weights
                    ),
                )
            )

            (
                ece,
                _,
            ) = (
                expected_calibration_error(
                    probabilities=(
                        probabilities
                    ),
                    labels=(
                        validation_labels
                    ),
                    sample_weight=(
                        validation_weights
                    ),
                    n_bins=ECE_BINS,
                )
            )

            calibrated_auroc = (
                roc_auc_score(
                    validation_labels,
                    probabilities,
                )
            )

            clipped = np.clip(
                probabilities,
                1e-7,
                1.0 - 1e-7,
            )

            weighted_log_loss = (
                log_loss(
                    validation_labels,
                    clipped,
                    sample_weight=(
                        validation_weights
                    ),
                    labels=[
                        0,
                        1,
                    ],
                )
            )

            row = {
                "Method":
                    method,

                "Calibrator":
                    calibrator_type,

                "Raw AUROC":
                    float(
                        raw_auroc
                    ),

                "Calibrated AUROC":
                    float(
                        calibrated_auroc
                    ),

                "Brier Score":
                    float(
                        brier
                    ),

                "ECE":
                    float(
                        ece
                    ),

                "Log Loss":
                    float(
                        weighted_log_loss
                    ),

                "Training True Error Rate":
                    float(
                        training_samples[
                            method
                        ][
                            "true_error_rate"
                        ]
                    ),

                "Validation True Error Rate":
                    float(
                        validation_samples[
                            method
                        ][
                            "true_error_rate"
                        ]
                    ),
            }

            calibration_results.append(
                row
            )

            print()
            print(
                method,
                "|",
                calibrator_type,
            )

            print(
                "  Raw AUROC       :",
                f"{raw_auroc:.6f}",
            )

            print(
                "  Calibrated AUROC:",
                f"{calibrated_auroc:.6f}",
            )

            print(
                "  Brier Score     :",
                f"{brier:.8f}",
            )

            print(
                "  ECE             :",
                f"{ece:.8f}",
            )

            print(
                "  Log Loss        :",
                f"{weighted_log_loss:.8f}",
            )

    calibration_results_table = (
        pd.DataFrame(
            calibration_results
        )
    )

    comparison_path = (
        METRIC_OUTPUT_DIR
        / "uncertainty_calibration_240_comparison.csv"
    )

    calibration_results_table.to_csv(
        comparison_path,
        index=False,
    )

    # --------------------------------------------------------
    # Select lowest validation Brier score
    # --------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "SELECTED 240 x 240 CALIBRATORS"
    )
    print("=" * 78)

    best_calibrators = {}
    best_calibrator_names = {}
    selected_summary = {}

    for method in CACHE_DIRS:

        method_results = (
            calibration_results_table[
                calibration_results_table[
                    "Method"
                ]
                == method
            ]
        )

        best_row = (
            method_results.loc[
                method_results[
                    "Brier Score"
                ].idxmin()
            ]
        )

        best_name = (
            best_row[
                "Calibrator"
            ]
        )

        best_calibrators[
            method
        ] = (
            candidate_calibrators[
                method
            ][
                best_name
            ]
        )

        best_calibrator_names[
            method
        ] = best_name

        output_path = (
            CALIBRATOR_OUTPUT_DIR
            / f"{method}_calibrator.joblib"
        )

        joblib.dump(
            {
                "method":
                    method,

                "resolution":
                    240,

                "calibrator_type":
                    best_name,

                "calibrator":
                    best_calibrators[
                        method
                    ],

                "training_true_error_rate":
                    float(
                        training_samples[
                            method
                        ][
                            "true_error_rate"
                        ]
                    ),

                "validation_true_error_rate":
                    float(
                        validation_samples[
                            method
                        ][
                            "true_error_rate"
                        ]
                    ),

                "train_patients":
                    len(
                        camuf_train_patients
                    ),

                "validation_patients":
                    len(
                        camuf_validation_patients
                    ),

                "samples_per_class_per_slice":
                    TRAIN_SAMPLES_PER_CLASS,

                "selection_metric":
                    "validation Brier Score",
            },
            output_path,
        )

        selected_summary[
            method
        ] = {

            "selected_calibrator":
                str(
                    best_name
                ),

            "raw_auroc":
                float(
                    best_row[
                        "Raw AUROC"
                    ]
                ),

            "calibrated_auroc":
                float(
                    best_row[
                        "Calibrated AUROC"
                    ]
                ),

            "brier_score":
                float(
                    best_row[
                        "Brier Score"
                    ]
                ),

            "ece":
                float(
                    best_row[
                        "ECE"
                    ]
                ),

            "log_loss":
                float(
                    best_row[
                        "Log Loss"
                    ]
                ),

            "training_true_error_rate":
                float(
                    training_samples[
                        method
                    ][
                        "true_error_rate"
                    ]
                ),

            "validation_true_error_rate":
                float(
                    validation_samples[
                        method
                    ][
                        "true_error_rate"
                    ]
                ),
        }

        print()
        print(
            method,
            "→",
            best_name,
        )

        print(
            "  Brier:",
            f"{best_row['Brier Score']:.8f}",
        )

        print(
            "  ECE:",
            f"{best_row['ECE']:.8f}",
        )

        print(
            "  Saved:",
            output_path,
        )

    summary_path = (
        METRIC_OUTPUT_DIR
        / "selected_uncertainty_calibrators_240.json"
    )

    with summary_path.open(
        "w"
    ) as file:

        json.dump(
            selected_summary,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # Final verification
    # --------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "CALIBRATOR FILE VERIFICATION"
    )
    print("=" * 78)

    for method in CACHE_DIRS:

        path = (
            CALIBRATOR_OUTPUT_DIR
            / f"{method}_calibrator.joblib"
        )

        saved = joblib.load(
            path
        )

        print(
            method,
            "| type:",
            saved[
                "calibrator_type"
            ],
            "| exists:",
            path.exists(),
        )

    runtime_minutes = (
        time.time()
        - start_time
    ) / 60.0

    print()
    print("=" * 78)
    print(
        "240 x 240 UNCERTAINTY CALIBRATION COMPLETE"
    )
    print("=" * 78)

    print(
        "Runtime:",
        f"{runtime_minutes:.2f} min",
    )

    print()
    print(
        "Comparison table:"
    )

    print(
        comparison_path
    )

    print()
    print(
        "Selected summary:"
    )

    print(
        summary_path
    )

    print()
    print(
        "Calibrators:"
    )

    for method in CACHE_DIRS:

        print(
            " ",
            CALIBRATOR_OUTPUT_DIR
            / f"{method}_calibrator.joblib"
        )

    print("=" * 78)


if __name__ == "__main__":
    main()

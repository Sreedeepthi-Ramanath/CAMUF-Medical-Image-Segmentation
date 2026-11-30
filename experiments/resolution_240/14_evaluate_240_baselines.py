from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

CACHE_DIRS = {
    "MC Dropout": ROOT / "caches" / "mc_dropout",
    "TTA": ROOT / "caches" / "tta",
    "Deep Ensemble": ROOT / "caches" / "deep_ensemble",
}

CALIBRATOR_FILES = {
    "MC Dropout":
        ROOT / "results" / "calibrators"
        / "mc_dropout_calibrator.joblib",

    "TTA":
        ROOT / "results" / "calibrators"
        / "tta_calibrator.joblib",

    "Deep Ensemble":
        ROOT / "results" / "calibrators"
        / "deep_ensemble_calibrator.joblib",
}

OUTPUT_DIR = ROOT / "results" / "final_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

# Same sampling strategy used in the final CAMUF test evaluation.
ERROR_SAMPLES_PER_SLICE = 200
CORRECT_SAMPLES_PER_SLICE = 200


# ============================================================
# HELPERS
# ============================================================

def apply_calibrator(bundle, uncertainty):

    uncertainty = np.asarray(
        uncertainty,
        dtype=np.float64
    )

    shape = uncertainty.shape
    x = uncertainty.reshape(-1)

    model = bundle["calibrator"]
    calibrator_type = bundle["calibrator_type"]

    if calibrator_type == "isotonic":
        p = model.predict(x)

    elif calibrator_type == "logistic":
        p = model.predict_proba(
            x.reshape(-1, 1)
        )[:, 1]

    else:
        raise ValueError(
            f"Unknown calibrator type: {calibrator_type}"
        )

    return np.clip(
        p,
        0.0,
        1.0
    ).reshape(shape)


def expected_calibration_error(
    labels,
    probabilities,
    sample_weight=None,
    n_bins=15,
):

    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)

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

    bin_ids = np.digitize(
        probabilities,
        bin_edges[1:-1],
        right=False,
    )

    total_weight = sample_weight.sum()
    ece = 0.0

    for bin_index in range(n_bins):

        mask = bin_ids == bin_index

        if not np.any(mask):
            continue

        weights = sample_weight[mask]

        mean_probability = np.average(
            probabilities[mask],
            weights=weights,
        )

        observed_error_rate = np.average(
            labels[mask],
            weights=weights,
        )

        weight_fraction = (
            weights.sum()
            / max(total_weight, 1e-12)
        )

        ece += (
            weight_fraction
            * abs(
                mean_probability
                - observed_error_rate
            )
        )

    return float(ece)


def dice_score(prediction, ground_truth):

    prediction = prediction.astype(bool)
    ground_truth = ground_truth.astype(bool)

    intersection = np.logical_and(
        prediction,
        ground_truth
    ).sum()

    denominator = (
        prediction.sum()
        + ground_truth.sum()
    )

    if denominator == 0:
        return 1.0

    return (
        2.0 * intersection
        / denominator
    )


# ============================================================
# METHOD EVALUATION
# ============================================================

def evaluate_method(
    method_name,
    cache_dir,
    calibrator_bundle,
):

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    files = sorted(
        cache_dir.glob("*.npz")
    )

    if len(files) != 16434:
        raise RuntimeError(
            f"{method_name}: expected 16434 caches, "
            f"found {len(files)}."
        )

    sampled_labels = []
    sampled_raw_scores = []
    sampled_calibrated_scores = []
    sampled_weights = []

    total_errors = 0
    total_correct = 0

    dice_values = []

    for index, path in enumerate(
        files,
        start=1,
    ):

        with np.load(
            path,
            allow_pickle=True,
        ) as data:

            uncertainty = data[
                "uncertainty"
            ].astype(
                np.float32
            )

            prediction = data[
                "prediction"
            ].astype(
                np.uint8
            )

            ground_truth = data[
                "ground_truth"
            ].astype(
                np.uint8
            )

            if "error_mask" in data.files:

                error_mask = data[
                    "error_mask"
                ].astype(
                    np.uint8
                )

            else:

                error_mask = (
                    prediction
                    != ground_truth
                ).astype(
                    np.uint8
                )

        calibrated = apply_calibrator(
            calibrator_bundle,
            uncertainty,
        )

        dice_values.append(
            dice_score(
                prediction,
                ground_truth,
            )
        )

        target = error_mask.reshape(-1)

        raw_score = uncertainty.reshape(-1)

        calibrated_score = (
            calibrated.reshape(-1)
        )

        error_indices = np.flatnonzero(
            target == 1
        )

        correct_indices = np.flatnonzero(
            target == 0
        )

        n_errors = len(
            error_indices
        )

        n_correct = len(
            correct_indices
        )

        total_errors += n_errors
        total_correct += n_correct

        selected_error_count = min(
            ERROR_SAMPLES_PER_SLICE,
            n_errors,
        )

        selected_correct_count = min(
            CORRECT_SAMPLES_PER_SLICE,
            n_correct,
        )

        if selected_error_count > 0:

            chosen = rng.choice(
                error_indices,
                size=selected_error_count,
                replace=False,
            )

            sampled_labels.append(
                target[chosen]
            )

            sampled_raw_scores.append(
                raw_score[chosen]
            )

            sampled_calibrated_scores.append(
                calibrated_score[chosen]
            )

            sampled_weights.append(
                np.full(
                    selected_error_count,
                    n_errors
                    / selected_error_count,
                    dtype=np.float64,
                )
            )

        if selected_correct_count > 0:

            chosen = rng.choice(
                correct_indices,
                size=selected_correct_count,
                replace=False,
            )

            sampled_labels.append(
                target[chosen]
            )

            sampled_raw_scores.append(
                raw_score[chosen]
            )

            sampled_calibrated_scores.append(
                calibrated_score[chosen]
            )

            sampled_weights.append(
                np.full(
                    selected_correct_count,
                    n_correct
                    / selected_correct_count,
                    dtype=np.float64,
                )
            )

        if index % 3000 == 0:

            print(
                f"{method_name}: "
                f"{index:,}/{len(files):,}",
                flush=True,
            )

    y = np.concatenate(
        sampled_labels
    )

    raw = np.concatenate(
        sampled_raw_scores
    )

    calibrated = np.concatenate(
        sampled_calibrated_scores
    )

    weights = np.concatenate(
        sampled_weights
    )

    true_error_rate = (
        total_errors
        / (
            total_errors
            + total_correct
        )
    )

    weighted_error_rate = np.average(
        y,
        weights=weights,
    )

    # --------------------------------------------------------
    # Ranking metrics
    # --------------------------------------------------------

    raw_auroc = roc_auc_score(
        y,
        raw,
        sample_weight=weights,
    )

    raw_auprc = average_precision_score(
        y,
        raw,
        sample_weight=weights,
    )

    calibrated_auroc = roc_auc_score(
        y,
        calibrated,
        sample_weight=weights,
    )

    calibrated_auprc = average_precision_score(
        y,
        calibrated,
        sample_weight=weights,
    )

    # --------------------------------------------------------
    # Calibration metrics
    # --------------------------------------------------------

    brier = brier_score_loss(
        y,
        calibrated,
        sample_weight=weights,
    )

    ece = expected_calibration_error(
        y,
        calibrated,
        sample_weight=weights,
        n_bins=15,
    )

    return {
        "Method":
            method_name,

        "Test slices":
            len(files),

        "Mean Dice":
            float(
                np.mean(
                    dice_values
                )
            ),

        "True error rate":
            float(
                true_error_rate
            ),

        "Weighted sampled error rate":
            float(
                weighted_error_rate
            ),

        "Raw AUROC":
            float(
                raw_auroc
            ),

        "Raw AUPRC":
            float(
                raw_auprc
            ),

        "Calibrated AUROC":
            float(
                calibrated_auroc
            ),

        "Calibrated AUPRC":
            float(
                calibrated_auprc
            ),

        "Brier Score":
            float(
                brier
            ),

        "ECE":
            float(
                ece
            ),

        "Calibrator":
            calibrator_bundle[
                "calibrator_type"
            ],
    }


# ============================================================
# MAIN
# ============================================================

results = []

for method_name in [
    "MC Dropout",
    "TTA",
    "Deep Ensemble",
]:

    print()
    print("=" * 78)
    print(method_name)
    print("=" * 78)

    calibrator = joblib.load(
        CALIBRATOR_FILES[
            method_name
        ]
    )

    result = evaluate_method(
        method_name,
        CACHE_DIRS[
            method_name
        ],
        calibrator,
    )

    results.append(
        result
    )

    print()
    for key, value in result.items():
        print(
            f"{key:30s}: {value}"
        )


table = pd.DataFrame(
    results
)


CSV_PATH = (
    OUTPUT_DIR
    / "baseline_240_final_test_metrics.csv"
)

JSON_PATH = (
    OUTPUT_DIR
    / "baseline_240_final_test_metrics.json"
)


table.to_csv(
    CSV_PATH,
    index=False,
)


with JSON_PATH.open(
    "w"
) as file:

    json.dump(
        results,
        file,
        indent=2,
    )


print()
print("=" * 78)
print(
    "240 BASELINE FINAL TEST EVALUATION COMPLETE"
)
print("=" * 78)

print(
    table[
        [
            "Method",
            "Mean Dice",
            "True error rate",
            "Raw AUROC",
            "Raw AUPRC",
            "Calibrated AUROC",
            "Calibrated AUPRC",
            "Brier Score",
            "ECE",
        ]
    ].to_string(
        index=False
    )
)

print()
print("Saved:", CSV_PATH)
print("Saved:", JSON_PATH)

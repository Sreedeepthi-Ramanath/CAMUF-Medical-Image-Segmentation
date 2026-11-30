from pathlib import Path
import numpy as np
import pandas as pd

# ============================================================
# PATHS / SETTINGS
# ============================================================

PROB_DIR = Path(
    "external_validation/brats_africa/"
    "results/camuf_frozen/probabilities"
)

OUTPUT_DIR = Path(
    "external_validation/brats_africa/"
    "results/camuf_frozen/selective_review"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLES_PER_CLASS_PER_SLICE = 200
RANDOM_SEED = 42

REVIEW_BUDGETS = [
    0.001,   # 0.10%
    0.0025,  # 0.25%
    0.005,   # 0.50%
    0.01,    # 1%
    0.02,    # 2%
    0.05,    # 5%
    0.10,    # 10%
]

METHODS = {
    "MC Dropout": "mc_raw_uncertainty",
    "TTA": "tta_raw_uncertainty",
    "Deep Ensemble": "ensemble_raw_uncertainty",
    "CAMUF": "camuf_probability",
}


# ============================================================
# LOAD + WEIGHTED SAMPLE
# ============================================================

files = sorted(PROB_DIR.glob("*.npz"))

if not files:
    raise RuntimeError(
        f"No probability files found in {PROB_DIR}"
    )

print("=" * 78)
print("BRATS-AFRICA SELECTIVE REVIEW / CLINICAL TRIAGE")
print("=" * 78)

print("Slices:", len(files))
print(
    "Sampling: up to",
    SAMPLES_PER_CLASS_PER_SLICE,
    "error + correct pixels per slice"
)
print("Random seed:", RANDOM_SEED)
print(
    "Common target:",
    "Deep Ensemble segmentation error"
)

rng = np.random.default_rng(
    RANDOM_SEED
)

target_parts = []
weight_parts = []

score_parts = {
    method: []
    for method in METHODS
}

total_pixels = 0
total_errors = 0


for index, path in enumerate(files, 1):

    with np.load(path) as data:

        target = data[
            "error_target"
        ].astype(
            np.uint8
        ).reshape(-1)

        error_idx = np.flatnonzero(
            target == 1
        )

        correct_idx = np.flatnonzero(
            target == 0
        )

        n_errors = len(error_idx)
        n_correct = len(correct_idx)

        total_pixels += target.size
        total_errors += n_errors

        n_error_sample = min(
            SAMPLES_PER_CLASS_PER_SLICE,
            n_errors
        )

        n_correct_sample = min(
            SAMPLES_PER_CLASS_PER_SLICE,
            n_correct
        )

        if n_error_sample > 0:
            selected_error = rng.choice(
                error_idx,
                size=n_error_sample,
                replace=False
            )
        else:
            selected_error = np.array(
                [],
                dtype=np.int64
            )

        if n_correct_sample > 0:
            selected_correct = rng.choice(
                correct_idx,
                size=n_correct_sample,
                replace=False
            )
        else:
            selected_correct = np.array(
                [],
                dtype=np.int64
            )

        selected = np.concatenate(
            [
                selected_error,
                selected_correct
            ]
        )

        weights = np.concatenate(
            [
                np.full(
                    n_error_sample,
                    (
                        n_errors /
                        n_error_sample
                    )
                    if n_error_sample > 0
                    else 0.0,
                    dtype=np.float64
                ),

                np.full(
                    n_correct_sample,
                    (
                        n_correct /
                        n_correct_sample
                    )
                    if n_correct_sample > 0
                    else 0.0,
                    dtype=np.float64
                ),
            ]
        )

        target_parts.append(
            target[selected]
        )

        weight_parts.append(
            weights
        )

        for method, key in METHODS.items():

            score = data[
                key
            ].reshape(-1)

            score_parts[
                method
            ].append(
                score[
                    selected
                ].astype(
                    np.float32
                )
            )

    if (
        index % 500 == 0
        or index == len(files)
    ):
        print(
            f"Prepared {index}/{len(files)} slices"
        )


y_true = np.concatenate(
    target_parts
)

weights = np.concatenate(
    weight_parts
)

scores = {
    method: np.concatenate(
        values
    )
    for method, values
    in score_parts.items()
}

population_pixels = weights.sum()

weighted_errors = np.sum(
    weights * y_true
)

print("\nPopulation pixels:", total_pixels)
print("Population errors:", total_errors)
print(
    "Error prevalence:",
    total_errors / total_pixels
)
print("Sampled pixels:", len(y_true))
print(
    "Weighted reconstructed pixels:",
    population_pixels
)


# ============================================================
# SELECTIVE REVIEW
# ============================================================

def evaluate_review_budget(
    y,
    score,
    weight,
    budget
):
    """
    Rank pixels from highest to lowest uncertainty.

    Use population weights to determine how many pixels
    would be reviewed at the requested review budget.

    Fractionally include the final weighted sample if the
    budget boundary falls inside its population weight.
    """

    order = np.argsort(
        score
    )[::-1]

    y_sorted = y[order]
    w_sorted = weight[order]

    target_review_weight = (
        budget * w_sorted.sum()
    )

    cumulative_weight = np.cumsum(
        w_sorted
    )

    boundary = np.searchsorted(
        cumulative_weight,
        target_review_weight,
        side="left"
    )

    reviewed_weight = 0.0
    captured_error_weight = 0.0

    if boundary > 0:

        reviewed_weight += np.sum(
            w_sorted[:boundary]
        )

        captured_error_weight += np.sum(
            w_sorted[:boundary]
            * y_sorted[:boundary]
        )

    if (
        boundary < len(w_sorted)
        and reviewed_weight
        < target_review_weight
    ):

        remaining = (
            target_review_weight
            - reviewed_weight
        )

        fraction = min(
            1.0,
            remaining /
            w_sorted[boundary]
        )

        partial_weight = (
            fraction
            * w_sorted[boundary]
        )

        reviewed_weight += (
            partial_weight
        )

        captured_error_weight += (
            partial_weight
            * y_sorted[boundary]
        )

    error_capture = (
        captured_error_weight
        / np.sum(weight * y)
    )

    precision_in_review = (
        captured_error_weight
        / reviewed_weight
        if reviewed_weight > 0
        else np.nan
    )

    enrichment = (
        precision_in_review
        / (
            np.sum(weight * y)
            / np.sum(weight)
        )
    )

    return {
        "review_fraction":
            reviewed_weight /
            np.sum(weight),

        "error_capture":
            error_capture,

        "precision_in_review":
            precision_in_review,

        "enrichment_over_random":
            enrichment,
    }


rows = []

for method in METHODS:

    print(
        "\nEvaluating:",
        method
    )

    for budget in REVIEW_BUDGETS:

        result = evaluate_review_budget(
            y_true,
            scores[method],
            weights,
            budget
        )

        rows.append({
            "method": method,
            "review_budget":
                budget,
            "review_percent":
                budget * 100,
            "error_capture":
                result[
                    "error_capture"
                ],
            "error_capture_percent":
                result[
                    "error_capture"
                ] * 100,
            "precision_in_review":
                result[
                    "precision_in_review"
                ],
            "enrichment_over_random":
                result[
                    "enrichment_over_random"
                ],
        })


results_df = pd.DataFrame(
    rows
)


# ============================================================
# TABLE: ERROR CAPTURE %
# ============================================================

capture_table = (
    results_df.pivot(
        index="review_percent",
        columns="method",
        values="error_capture_percent"
    )
)

print("\n" + "=" * 78)
print("ERROR CAPTURE (%) AT FIXED REVIEW BUDGET")
print("=" * 78)

print(
    capture_table.to_string(
        float_format=lambda x: f"{x:.2f}"
    )
)


# ============================================================
# CAMUF ADVANTAGE OVER DE
# ============================================================

camuf = results_df[
    results_df["method"] == "CAMUF"
].set_index(
    "review_percent"
)

de = results_df[
    results_df["method"]
    == "Deep Ensemble"
].set_index(
    "review_percent"
)

comparison_rows = []

for budget_percent in camuf.index:

    camuf_capture = camuf.loc[
        budget_percent,
        "error_capture_percent"
    ]

    de_capture = de.loc[
        budget_percent,
        "error_capture_percent"
    ]

    comparison_rows.append({
        "review_percent":
            budget_percent,
        "camuf_error_capture_percent":
            camuf_capture,
        "de_error_capture_percent":
            de_capture,
        "absolute_gain_pp":
            camuf_capture
            - de_capture,
    })


comparison_df = pd.DataFrame(
    comparison_rows
)

print("\n" + "=" * 78)
print("CAMUF VS DEEP ENSEMBLE")
print("=" * 78)

print(
    comparison_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)


# ============================================================
# SAVE
# ============================================================

results_df.to_csv(
    OUTPUT_DIR /
    "selective_review_all_methods.csv",
    index=False
)

capture_table.to_csv(
    OUTPUT_DIR /
    "error_capture_table.csv"
)

comparison_df.to_csv(
    OUTPUT_DIR /
    "camuf_vs_de_review.csv",
    index=False
)

metadata = pd.DataFrame([
    {
        "dataset":
            "BraTS-Africa Glioma95",
        "patients":
            95,
        "slices":
            len(files),
        "total_pixels":
            total_pixels,
        "total_errors":
            total_errors,
        "error_prevalence":
            total_errors /
            total_pixels,
        "sampling_per_class_per_slice":
            SAMPLES_PER_CLASS_PER_SLICE,
        "random_seed":
            RANDOM_SEED,
        "common_error_target":
            "Deep Ensemble segmentation error",
    }
])

metadata.to_csv(
    OUTPUT_DIR /
    "selective_review_metadata.csv",
    index=False
)

print(
    "\nSaved to:",
    OUTPUT_DIR
)

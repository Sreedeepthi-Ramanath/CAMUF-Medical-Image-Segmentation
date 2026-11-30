from pathlib import Path
import numpy as np
import csv

# ============================================================
# Controlled AUROC + AUPRC
#
# SAME FOR ALL METHODS:
#   - 16,434 Adult BraTS test slices
#   - Deep Ensemble reference segmentation
#   - Ground truth
#   - Error target:
#         DE prediction != GT
#
# SCORES:
#   MC Dropout    -> raw uncertainty
#   TTA           -> raw uncertainty
#   Deep Ensemble -> raw uncertainty
#   CAMUF         -> CAMUF error probability
#
# Streaming histogram implementation to avoid storing
# ~269 million pixel scores in RAM.
# ============================================================

ROOT = Path("results")

BASELINE_ROOT = ROOT / "uncertainty_cache"
CAMUF_DIR = ROOT / "camuf_test_cache"

METHODS = {
    "MC Dropout": BASELINE_ROOT / "mc_dropout",
    "TTA": BASELINE_ROOT / "tta",
    "Deep Ensemble": BASELINE_ROOT / "deep_ensemble",
    "CAMUF": CAMUF_DIR,
}

# Use 100k bins for high-resolution ranking approximation.
# We will also derive 50k and 20k results from this histogram.
MAX_BINS = 1000000

BIN_SETTINGS = [
    100000,
    250000,
    500000,
    1000000,
]


# ============================================================
# STEP 1 — Verify files
# ============================================================

file_sets = {
    name: {p.name for p in directory.glob("*.npz")}
    for name, directory in METHODS.items()
}

common_files = sorted(
    set.intersection(*file_sets.values())
)

print("=" * 80)
print("CONTROLLED AUROC + AUPRC")
print("=" * 80)

for name, files in file_sets.items():
    print(
        f"{name:18s}: {len(files):,} files"
    )

print(
    f"\nCommon test slices: {len(common_files):,}"
)

if len(common_files) != 16434:
    raise RuntimeError(
        "Expected exactly 16,434 common test slices."
    )


# ============================================================
# STEP 2 — Determine score ranges
# ============================================================

print("\n" + "=" * 80)
print("STEP 1: SCORE RANGES")
print("=" * 80)

ranges = {
    name: [np.inf, -np.inf]
    for name in METHODS
}

for i, filename in enumerate(common_files, 1):

    for name, directory in METHODS.items():

        d = np.load(directory / filename)

        if name == "CAMUF":
            score = (
                d["camuf_probability"]
                .astype(np.float64)
            )
        else:
            score = (
                d["uncertainty"]
                .astype(np.float64)
            )

        ranges[name][0] = min(
            ranges[name][0],
            float(score.min())
        )

        ranges[name][1] = max(
            ranges[name][1],
            float(score.max())
        )

    if i % 2000 == 0 or i == len(common_files):
        print(
            f"Range scan {i}/{len(common_files)}"
        )


print("\nObserved score ranges:")

for name, (lo, hi) in ranges.items():
    print(
        f"{name:18s}: "
        f"[{lo:.12f}, {hi:.12f}]"
    )


# ============================================================
# STEP 3 — Build 100k-bin positive/negative histograms
# ============================================================

print("\n" + "=" * 80)
print("STEP 2: BUILD STREAMING HISTOGRAMS")
print("=" * 80)

positive_hist = {
    name: np.zeros(
        MAX_BINS,
        dtype=np.int64
    )
    for name in METHODS
}

negative_hist = {
    name: np.zeros(
        MAX_BINS,
        dtype=np.int64
    )
    for name in METHODS
}

total_positive = 0
total_negative = 0


for i, filename in enumerate(common_files, 1):

    # --------------------------------------------------------
    # SAME DE reference error target for every method
    # --------------------------------------------------------

    de = np.load(
        METHODS["Deep Ensemble"] / filename
    )

    gt = (
        de["ground_truth"] > 0.5
    )

    de_prediction = (
        de["mean_prediction"] >= 0.5
    )

    error = (
        de_prediction != gt
    )

    total_positive += np.count_nonzero(
        error
    )

    total_negative += np.count_nonzero(
        ~error
    )


    # --------------------------------------------------------
    # Method scores
    # --------------------------------------------------------

    for name, directory in METHODS.items():

        d = np.load(
            directory / filename
        )

        if name == "CAMUF":

            score = (
                d["camuf_probability"]
                .astype(np.float64)
            )

            # Exact target consistency check
            stored_error = (
                d["error_target"]
                .astype(bool)
            )

            if not np.array_equal(
                stored_error,
                error
            ):
                raise RuntimeError(
                    "CAMUF target mismatch: "
                    + filename
                )

        else:

            score = (
                d["uncertainty"]
                .astype(np.float64)
            )


        lo, hi = ranges[name]

        if hi > lo:
            score_norm = (
                (score - lo)
                / (hi - lo)
            )
        else:
            score_norm = np.zeros_like(
                score
            )

        score_norm = np.clip(
            score_norm,
            0.0,
            1.0
        )


        h_pos, _ = np.histogram(
            score_norm[error],
            bins=MAX_BINS,
            range=(0.0, 1.0)
        )

        h_neg, _ = np.histogram(
            score_norm[~error],
            bins=MAX_BINS,
            range=(0.0, 1.0)
        )

        positive_hist[name] += h_pos
        negative_hist[name] += h_neg


    if i % 1000 == 0 or i == len(common_files):
        print(
            f"Histogram {i}/{len(common_files)}"
        )


total_pixels = (
    total_positive
    + total_negative
)

print("\nCommon DE-reference target:")
print(
    f"Total pixels : {total_pixels:,}"
)
print(
    f"Errors       : {total_positive:,}"
)
print(
    f"Correct      : {total_negative:,}"
)
print(
    f"Prevalence   : "
    f"{total_positive/total_pixels:.9f}"
)

if total_positive != 841010:
    raise RuntimeError(
        "Expected exactly 841,010 DE-reference errors."
    )


# ============================================================
# Helper — aggregate 100k histogram
# ============================================================

def aggregate_hist(hist, target_bins):

    if MAX_BINS % target_bins != 0:
        raise ValueError(
            "MAX_BINS must be divisible by target bins."
        )

    factor = (
        MAX_BINS // target_bins
    )

    return (
        hist.reshape(
            target_bins,
            factor
        )
        .sum(axis=1)
    )


# ============================================================
# Helper — AUROC + AP/AUPRC from histogram
#
# Sweep threshold from highest score to lowest score.
#
# AUROC:
# trapezoidal integration of TPR vs FPR.
#
# Average Precision:
# sum over increases in recall:
#     precision * delta_recall
#
# This is the standard step-wise PR summary and is more
# appropriate than trapezoidal PR-AUC for rare-event retrieval.
# ============================================================

def histogram_metrics(
    pos_hist,
    neg_hist,
    total_pos,
    total_neg,
):

    # Highest uncertainty -> lowest
    tp = np.cumsum(
        pos_hist[::-1],
        dtype=np.int64
    )

    fp = np.cumsum(
        neg_hist[::-1],
        dtype=np.int64
    )

    recall = (
        tp.astype(np.float64)
        / total_pos
    )

    fpr = (
        fp.astype(np.float64)
        / total_neg
    )

    precision = np.divide(
        tp.astype(np.float64),
        (tp + fp),
        out=np.ones_like(
            recall,
            dtype=np.float64
        ),
        where=(tp + fp) > 0
    )


    # Add origin for ROC
    roc_tpr = np.concatenate(
        ([0.0], recall)
    )

    roc_fpr = np.concatenate(
        ([0.0], fpr)
    )

    auroc = np.trapezoid(
    roc_tpr,
    roc_fpr
    )


    # Average Precision
    previous_recall = np.concatenate(
        ([0.0], recall[:-1])
    )

    delta_recall = (
        recall - previous_recall
    )

    average_precision = np.sum(
        precision * delta_recall
    )


    return (
        float(auroc),
        float(average_precision),
    )


# ============================================================
# STEP 4 — Resolution sensitivity
# ============================================================

print("\n" + "=" * 80)
print("STEP 3: AUROC/AUPRC HISTOGRAM SENSITIVITY")
print("=" * 80)

results = {}

print(
    f"{'Bins':>10s}"
    f"{'Method':20s}"
    f"{'AUROC':>14s}"
    f"{'AUPRC/AP':>14s}"
)

print("-" * 58)


for n_bins in BIN_SETTINGS:

    results[n_bins] = {}

    for name in METHODS:

        pos = aggregate_hist(
            positive_hist[name],
            n_bins
        )

        neg = aggregate_hist(
            negative_hist[name],
            n_bins
        )

        auroc, auprc = histogram_metrics(
            pos,
            neg,
            total_positive,
            total_negative,
        )

        results[n_bins][name] = {
            "auroc": auroc,
            "auprc": auprc,
        }

        print(
            f"{n_bins:10d}"
            f"{name:20s}"
            f"{auroc:14.8f}"
            f"{auprc:14.8f}"
        )


# ============================================================
# STEP 5 — Stability
# ============================================================

print("\n" + "=" * 80)
print("STABILITY SUMMARY")
print("=" * 80)

for name in METHODS:

    auc_values = [
        results[b][name]["auroc"]
        for b in BIN_SETTINGS
    ]

    ap_values = [
        results[b][name]["auprc"]
        for b in BIN_SETTINGS
    ]

    print(f"\n{name}")

    print(
        "AUROC range : "
        f"{min(auc_values):.8f} – "
        f"{max(auc_values):.8f}"
    )

    print(
        "AUROC Δ     : "
        f"{max(auc_values)-min(auc_values):.8f}"
    )

    print(
        "AUPRC range : "
        f"{min(ap_values):.8f} – "
        f"{max(ap_values):.8f}"
    )

    print(
        "AUPRC Δ     : "
        f"{max(ap_values)-min(ap_values):.8f}"
    )


# ============================================================
# STEP 6 — Final 100k-bin controlled table
# ============================================================

FINAL_BINS = 1000000

print("\n" + "=" * 80)
print("FINAL CONTROLLED AUROC/AUPRC — 1000000 BINS")
print("=" * 80)

print(
    f"{'Method':20s}"
    f"{'AUROC ↑':>15s}"
    f"{'AUPRC ↑':>15s}"
)

print("-" * 50)

for name in METHODS:

    r = results[FINAL_BINS][name]

    print(
        f"{name:20s}"
        f"{r['auroc']:15.8f}"
        f"{r['auprc']:15.8f}"
    )


# ============================================================
# Save results
# ============================================================

output = (
    ROOT
    / "evaluation"
    / "controlled_auroc_auprc_sensitivity.csv"
)

output.parent.mkdir(
    parents=True,
    exist_ok=True
)

rows = []

for n_bins in BIN_SETTINGS:

    for name in METHODS:

        rows.append({
            "bins": n_bins,
            "method": name,
            "auroc": results[n_bins][name]["auroc"],
            "auprc": results[n_bins][name]["auprc"],
        })


with open(
    output,
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "bins",
            "method",
            "auroc",
            "auprc",
        ]
    )

    writer.writeheader()
    writer.writerows(rows)


print("\nSaved:", output)

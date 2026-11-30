from pathlib import Path
import numpy as np
import csv

# ============================================================
# CONTROLLED AUROC + AUPRC
# LOG-TRANSFORMED HISTOGRAM SENSITIVITY
#
# Same DE-reference error target for ALL methods.
#
# Why log transform?
# MC/TTA/DE uncertainty scores are highly concentrated near 0.
# Uniform raw-score histograms therefore collapse many distinct
# scores into the same bin.
#
# We use:
#       z = log1p(score / EPS)
#
# This is strictly monotonic for score >= 0, so ranking is
# preserved while near-zero values receive much finer effective
# resolution.
#
# CAMUF is included in exactly the same framework for comparison.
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

# Small positive scale for log transformation.
# Much smaller than the relevant uncertainty thresholds.
EPS = 1e-10

MAX_BINS = 500000

BIN_SETTINGS = [
    50000,
    100000,
    250000,
    500000,
]


# ============================================================
# STEP 1 — Common files
# ============================================================

file_sets = {
    name: {p.name for p in directory.glob("*.npz")}
    for name, directory in METHODS.items()
}

common_files = sorted(
    set.intersection(*file_sets.values())
)

print("=" * 90)
print("CONTROLLED AUROC + AUPRC — LOG HISTOGRAM")
print("=" * 90)

for name, files in file_sets.items():
    print(f"{name:18s}: {len(files):,} files")

print(f"\nCommon test slices: {len(common_files):,}")

if len(common_files) != 16434:
    raise RuntimeError(
        f"Expected 16,434 common slices, got {len(common_files)}"
    )


# ============================================================
# Helper — retrieve score
# ============================================================

def get_score(name, data):

    if name == "CAMUF":
        return data["camuf_probability"].astype(np.float64)

    return data["uncertainty"].astype(np.float64)


# ============================================================
# STEP 2 — Determine RAW and LOG ranges
# ============================================================

print("\n" + "=" * 90)
print("STEP 1: SCORE RANGES")
print("=" * 90)

raw_ranges = {
    name: [np.inf, -np.inf]
    for name in METHODS
}

log_ranges = {
    name: [np.inf, -np.inf]
    for name in METHODS
}


for i, filename in enumerate(common_files, 1):

    for name, directory in METHODS.items():

        with np.load(directory / filename) as d:

            score = get_score(name, d)

            if np.any(score < 0):
                raise RuntimeError(
                    f"Negative score found for {name}: {filename}"
                )

            raw_min = float(score.min())
            raw_max = float(score.max())

            raw_ranges[name][0] = min(
                raw_ranges[name][0],
                raw_min
            )

            raw_ranges[name][1] = max(
                raw_ranges[name][1],
                raw_max
            )

            z = np.log1p(score / EPS)

            log_ranges[name][0] = min(
                log_ranges[name][0],
                float(z.min())
            )

            log_ranges[name][1] = max(
                log_ranges[name][1],
                float(z.max())
            )


    if i % 2000 == 0 or i == len(common_files):
        print(f"Range scan {i}/{len(common_files)}")


print("\nRaw ranges:")

for name, (lo, hi) in raw_ranges.items():
    print(
        f"{name:18s}: "
        f"[{lo:.12e}, {hi:.12e}]"
    )


print("\nLog-transformed ranges:")

for name, (lo, hi) in log_ranges.items():
    print(
        f"{name:18s}: "
        f"[{lo:.8f}, {hi:.8f}]"
    )


# ============================================================
# STEP 3 — Histograms
# ============================================================

print("\n" + "=" * 90)
print("STEP 2: BUILD LOG-SCALE HISTOGRAMS")
print("=" * 90)

positive_hist = {
    name: np.zeros(MAX_BINS, dtype=np.int64)
    for name in METHODS
}

negative_hist = {
    name: np.zeros(MAX_BINS, dtype=np.int64)
    for name in METHODS
}

total_positive = 0
total_negative = 0


for i, filename in enumerate(common_files, 1):

    # --------------------------------------------------------
    # SAME Deep Ensemble segmentation-error target
    # --------------------------------------------------------

    with np.load(
        METHODS["Deep Ensemble"] / filename
    ) as de:

        gt = de["ground_truth"] > 0.5

        reference_prediction = (
            de["mean_prediction"] >= 0.5
        )

        error = (
            reference_prediction != gt
        )


    total_positive += int(
        np.count_nonzero(error)
    )

    total_negative += int(
        np.count_nonzero(~error)
    )


    # --------------------------------------------------------
    # Scores
    # --------------------------------------------------------

    for name, directory in METHODS.items():

        with np.load(directory / filename) as d:

            score = get_score(name, d)

            if name == "CAMUF":

                stored_error = (
                    d["error_target"].astype(bool)
                )

                if not np.array_equal(
                    stored_error,
                    error
                ):
                    raise RuntimeError(
                        f"CAMUF target mismatch: {filename}"
                    )


            # Monotonic transformation
            z = np.log1p(
                score / EPS
            )

            z_lo, z_hi = log_ranges[name]

            if z_hi > z_lo:

                z_norm = (
                    (z - z_lo)
                    / (z_hi - z_lo)
                )

            else:

                z_norm = np.zeros_like(z)


            z_norm = np.clip(
                z_norm,
                0.0,
                1.0
            )


            h_pos, _ = np.histogram(
                z_norm[error],
                bins=MAX_BINS,
                range=(0.0, 1.0)
            )

            h_neg, _ = np.histogram(
                z_norm[~error],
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
    total_positive + total_negative
)

print("\nControlled target:")
print(f"Total pixels : {total_pixels:,}")
print(f"Errors       : {total_positive:,}")
print(f"Correct      : {total_negative:,}")
print(
    f"Prevalence   : "
    f"{total_positive/total_pixels:.9f}"
)


if total_positive != 841010:
    raise RuntimeError(
        f"Expected 841,010 errors, got {total_positive:,}"
    )


# ============================================================
# STEP 4 — Aggregate histogram
# ============================================================

def aggregate_hist(hist, target_bins):

    if MAX_BINS % target_bins != 0:
        raise ValueError(
            f"{MAX_BINS} not divisible by {target_bins}"
        )

    factor = MAX_BINS // target_bins

    return (
        hist.reshape(target_bins, factor)
        .sum(axis=1)
    )


# ============================================================
# STEP 5 — AUROC + Average Precision
# ============================================================

def histogram_metrics(
    pos_hist,
    neg_hist,
    total_pos,
    total_neg,
):

    # Sweep from highest uncertainty toward lowest.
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
        tp + fp,
        out=np.ones_like(
            recall,
            dtype=np.float64
        ),
        where=(tp + fp) > 0
    )


    # ROC starts at (0,0)
    roc_fpr = np.concatenate(
        ([0.0], fpr)
    )

    roc_tpr = np.concatenate(
        ([0.0], recall)
    )

    auroc = np.trapezoid(
        roc_tpr,
        roc_fpr
    )


    # Average Precision:
    # precision weighted by incremental recall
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
        float(average_precision)
    )


# ============================================================
# STEP 6 — Sensitivity
# ============================================================

print("\n" + "=" * 90)
print("STEP 3: LOG-HISTOGRAM SENSITIVITY")
print("=" * 90)

results = {}

print(
    f"{'Bins':>10s} "
    f"{'Method':20s}"
    f"{'AUROC':>14s}"
    f"{'AUPRC/AP':>14s}"
)

print("-" * 60)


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
            total_negative
        )

        results[n_bins][name] = {
            "auroc": auroc,
            "auprc": auprc,
        }

        print(
            f"{n_bins:10d} "
            f"{name:20s}"
            f"{auroc:14.8f}"
            f"{auprc:14.8f}"
        )


# ============================================================
# STEP 7 — Stability
# ============================================================

print("\n" + "=" * 90)
print("STABILITY SUMMARY")
print("=" * 90)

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
        f"{max(auc_values)-min(auc_values):.10f}"
    )

    print(
        "AUPRC range : "
        f"{min(ap_values):.8f} – "
        f"{max(ap_values):.8f}"
    )

    print(
        "AUPRC Δ     : "
        f"{max(ap_values)-min(ap_values):.10f}"
    )


# ============================================================
# STEP 8 — Final 500k result
# ============================================================

FINAL_BINS = 500000

print("\n" + "=" * 90)
print(
    f"FINAL CONTROLLED AUROC/AUPRC — "
    f"LOG HISTOGRAM, {FINAL_BINS:,} BINS"
)
print("=" * 90)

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
# STEP 9 — Save CSV
# ============================================================

output = (
    ROOT
    / "evaluation"
    / "controlled_auroc_auprc_log_sensitivity.csv"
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
            "epsilon": EPS,
            "histogram_scale": "log1p",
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
            "epsilon",
            "histogram_scale",
        ]
    )

    writer.writeheader()
    writer.writerows(rows)


print("\nSaved:", output)

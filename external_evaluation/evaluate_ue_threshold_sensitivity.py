from pathlib import Path
import numpy as np
import csv

ROOT = Path("results")

VAL_ROOT = ROOT / "uncertainty_cache_calibration"
TEST_ROOT = ROOT / "uncertainty_cache"
CAMUF_TEST_DIR = ROOT / "camuf_test_cache"

METHODS = {
    "MC Dropout": "mc_dropout",
    "TTA": "tta",
    "Deep Ensemble": "deep_ensemble",
}

BIN_SETTINGS = [5000, 10000, 20000]

CAMUF_THRESHOLD = 0.2680234113712375


# ============================================================
# File alignment
# ============================================================

val_dirs = {
    name: VAL_ROOT / folder
    for name, folder in METHODS.items()
}

test_dirs = {
    name: TEST_ROOT / folder
    for name, folder in METHODS.items()
}

val_sets = {
    name: {p.name for p in d.glob("*.npz")}
    for name, d in val_dirs.items()
}

test_sets = {
    name: {p.name for p in d.glob("*.npz")}
    for name, d in test_dirs.items()
}

val_files = sorted(
    set.intersection(*val_sets.values())
)

camuf_files = {
    p.name
    for p in CAMUF_TEST_DIR.glob("*.npz")
}

test_files = sorted(
    set.intersection(
        *test_sets.values(),
        camuf_files
    )
)

print("=" * 80)
print("U-E THRESHOLD SENSITIVITY ANALYSIS")
print("=" * 80)

print(f"Validation slices : {len(val_files):,}")
print(f"Test slices       : {len(test_files):,}")


# ============================================================
# STEP 1 — Validation ranges
# ============================================================

print("\nFinding validation uncertainty ranges...")

ranges = {
    name: [np.inf, -np.inf]
    for name in METHODS
}

for i, filename in enumerate(val_files, 1):

    for name, directory in val_dirs.items():

        d = np.load(directory / filename)

        u = d["uncertainty"].astype(np.float64)

        ranges[name][0] = min(
            ranges[name][0],
            float(u.min())
        )

        ranges[name][1] = max(
            ranges[name][1],
            float(u.max())
        )

    if i % 1000 == 0 or i == len(val_files):
        print(f"Range scan {i}/{len(val_files)}")


print("\nRanges:")

for name, (lo, hi) in ranges.items():
    print(
        f"{name:18s}: "
        f"[{lo:.12f}, {hi:.12f}]"
    )


# ============================================================
# We can build the 20,000-bin histogram once.
#
# 10,000 and 5,000 are exact aggregations:
#
# 20k -> groups of 2 -> 10k
# 20k -> groups of 4 -> 5k
#
# This avoids reading all validation files three times.
# ============================================================

MAX_BINS = max(BIN_SETTINGS)

error_hist_20k = {
    name: np.zeros(MAX_BINS, dtype=np.int64)
    for name in METHODS
}

correct_hist_20k = {
    name: np.zeros(MAX_BINS, dtype=np.int64)
    for name in METHODS
}

total_errors = 0
total_correct = 0


print("\nBuilding 20,000-bin validation histograms...")

for i, filename in enumerate(val_files, 1):

    de = np.load(
        val_dirs["Deep Ensemble"] / filename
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

    total_errors += np.count_nonzero(error)
    total_correct += np.count_nonzero(~error)


    for name, directory in val_dirs.items():

        d = np.load(directory / filename)

        u = (
            d["uncertainty"]
            .astype(np.float64)
        )

        lo, hi = ranges[name]

        if hi > lo:
            u_norm = (
                (u - lo)
                / (hi - lo)
            )
        else:
            u_norm = np.zeros_like(u)

        u_norm = np.clip(
            u_norm,
            0.0,
            1.0
        )

        h_error, _ = np.histogram(
            u_norm[error],
            bins=MAX_BINS,
            range=(0.0, 1.0)
        )

        h_correct, _ = np.histogram(
            u_norm[~error],
            bins=MAX_BINS,
            range=(0.0, 1.0)
        )

        error_hist_20k[name] += h_error
        correct_hist_20k[name] += h_correct


    if i % 1000 == 0 or i == len(val_files):
        print(
            f"Validation histogram "
            f"{i}/{len(val_files)}"
        )


print("\nValidation target:")
print(f"Correct pixels : {total_correct:,}")
print(f"Error pixels   : {total_errors:,}")
print(
    f"Error rate     : "
    f"{total_errors/(total_correct+total_errors):.9f}"
)


# ============================================================
# Helper — aggregate 20k histogram to requested bins
# ============================================================

def aggregate_hist(hist, target_bins):

    factor = MAX_BINS // target_bins

    assert MAX_BINS % target_bins == 0

    return hist.reshape(
        target_bins,
        factor
    ).sum(axis=1)


# ============================================================
# STEP 2 — Select validation thresholds for each resolution
# ============================================================

thresholds = {}
val_results = {}


for n_bins in BIN_SETTINGS:

    print("\n" + "=" * 80)
    print(f"THRESHOLD SELECTION — {n_bins:,} BINS")
    print("=" * 80)

    thresholds[n_bins] = {}
    val_results[n_bins] = {}

    for name in METHODS:

        err_hist = aggregate_hist(
            error_hist_20k[name],
            n_bins
        )

        cor_hist = aggregate_hist(
            correct_hist_20k[name],
            n_bins
        )

        # high uncertainty = current bin and everything above
        tp = np.cumsum(
            err_hist[::-1],
            dtype=np.int64
        )[::-1]

        fp = np.cumsum(
            cor_hist[::-1],
            dtype=np.int64
        )[::-1]

        fn = total_errors - tp

        denominator = (
            2 * tp + fp + fn
        )

        ue = np.divide(
            2.0 * tp,
            denominator,
            out=np.zeros_like(
                tp,
                dtype=np.float64
            ),
            where=denominator > 0
        )

        best_idx = int(np.argmax(ue))

        norm_threshold = (
            best_idx / n_bins
        )

        lo, hi = ranges[name]

        raw_threshold = (
            lo
            + norm_threshold * (hi - lo)
        )

        best_tp = int(tp[best_idx])
        best_fp = int(fp[best_idx])
        best_fn = int(fn[best_idx])

        precision = (
            best_tp
            / max(best_tp + best_fp, 1)
        )

        recall = (
            best_tp
            / max(best_tp + best_fn, 1)
        )

        thresholds[n_bins][name] = raw_threshold

        val_results[n_bins][name] = {
            "ue": float(ue[best_idx]),
            "precision": precision,
            "recall": recall,
        }

        print(
            f"{name:18s} "
            f"threshold={raw_threshold:.12f}  "
            f"U-E={ue[best_idx]:.6f}  "
            f"P={precision:.6f}  "
            f"R={recall:.6f}"
        )


# ============================================================
# STEP 3 — Test all threshold resolutions in ONE pass
# ============================================================

print("\n" + "=" * 80)
print("FROZEN TEST EVALUATION")
print("=" * 80)

stats = {}

for n_bins in BIN_SETTINGS:

    stats[n_bins] = {
        name: {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 0,
        }
        for name in METHODS
    }


# CAMUF only needs evaluating once
camuf_stats = {
    "tp": 0,
    "fp": 0,
    "fn": 0,
    "tn": 0,
}


for i, filename in enumerate(test_files, 1):

    de = np.load(
        test_dirs["Deep Ensemble"] / filename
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


    # Load each baseline only once
    uncertainties = {}

    for name, directory in test_dirs.items():

        d = np.load(
            directory / filename
        )

        uncertainties[name] = (
            d["uncertainty"]
        )


    # Test each validation-selected threshold
    for n_bins in BIN_SETTINGS:

        for name in METHODS:

            high = (
                uncertainties[name]
                >= thresholds[n_bins][name]
            )

            stats[n_bins][name]["tp"] += (
                np.count_nonzero(
                    high & error
                )
            )

            stats[n_bins][name]["fp"] += (
                np.count_nonzero(
                    high & ~error
                )
            )

            stats[n_bins][name]["fn"] += (
                np.count_nonzero(
                    ~high & error
                )
            )

            stats[n_bins][name]["tn"] += (
                np.count_nonzero(
                    ~high & ~error
                )
            )


    # CAMUF
    c = np.load(
        CAMUF_TEST_DIR / filename
    )

    stored_error = (
        c["error_target"].astype(bool)
    )

    if not np.array_equal(
        stored_error,
        error
    ):
        raise RuntimeError(
            f"CAMUF target mismatch: {filename}"
        )

    high_camuf = (
        c["camuf_probability"]
        >= CAMUF_THRESHOLD
    )

    camuf_stats["tp"] += np.count_nonzero(
        high_camuf & error
    )

    camuf_stats["fp"] += np.count_nonzero(
        high_camuf & ~error
    )

    camuf_stats["fn"] += np.count_nonzero(
        ~high_camuf & error
    )

    camuf_stats["tn"] += np.count_nonzero(
        ~high_camuf & ~error
    )


    if i % 1000 == 0 or i == len(test_files):
        print(
            f"Test {i}/{len(test_files)}"
        )


# ============================================================
# Helper — calculate metrics
# ============================================================

def calculate_metrics(s):

    tp = s["tp"]
    fp = s["fp"]
    fn = s["fn"]
    tn = s["tn"]

    ue = (
        2.0 * tp
        / max(
            2 * tp + fp + fn,
            1
        )
    )

    precision = (
        tp
        / max(tp + fp, 1)
    )

    recall = (
        tp
        / max(tp + fn, 1)
    )

    flagged = (
        (tp + fp)
        / (tp + fp + fn + tn)
    )

    return ue, precision, recall, flagged


# ============================================================
# STEP 4 — Results
# ============================================================

print("\n" + "=" * 105)
print("U-E THRESHOLD SENSITIVITY RESULTS")
print("=" * 105)

print(
    f"{'Bins':>8s} "
    f"{'Method':18s}"
    f"{'Threshold':>16s}"
    f"{'Val U-E':>12s}"
    f"{'Test U-E':>12s}"
    f"{'Precision':>12s}"
    f"{'Recall':>12s}"
    f"{'Flagged %':>12s}"
)

print("-" * 105)

rows = []

for n_bins in BIN_SETTINGS:

    for name in METHODS:

        ue, precision, recall, flagged = (
            calculate_metrics(
                stats[n_bins][name]
            )
        )

        print(
            f"{n_bins:8d} "
            f"{name:18s}"
            f"{thresholds[n_bins][name]:16.10f}"
            f"{val_results[n_bins][name]['ue']:12.6f}"
            f"{ue:12.6f}"
            f"{precision:12.6f}"
            f"{recall:12.6f}"
            f"{100*flagged:11.4f}%"
        )

        rows.append({
            "bins": n_bins,
            "method": name,
            "threshold": thresholds[n_bins][name],
            "validation_ue": val_results[n_bins][name]["ue"],
            "test_ue": ue,
            "precision": precision,
            "recall": recall,
            "flagged_fraction": flagged,
        })


# CAMUF fixed result
camuf_ue, camuf_p, camuf_r, camuf_flagged = (
    calculate_metrics(camuf_stats)
)

print("-" * 105)

print(
    f"{'fixed':>8s} "
    f"{'CAMUF':18s}"
    f"{CAMUF_THRESHOLD:16.10f}"
    f"{'--':>12s}"
    f"{camuf_ue:12.6f}"
    f"{camuf_p:12.6f}"
    f"{camuf_r:12.6f}"
    f"{100*camuf_flagged:11.4f}%"
)


# ============================================================
# STEP 5 — Stability summary
# ============================================================

print("\n" + "=" * 80)
print("STABILITY SUMMARY")
print("=" * 80)

for name in METHODS:

    test_ues = []

    threshold_values = []

    for n_bins in BIN_SETTINGS:

        ue, _, _, _ = calculate_metrics(
            stats[n_bins][name]
        )

        test_ues.append(ue)

        threshold_values.append(
            thresholds[n_bins][name]
        )

    print(f"\n{name}")

    print(
        "Test U-E range : "
        f"{min(test_ues):.6f} – "
        f"{max(test_ues):.6f}"
    )

    print(
        "Absolute range : "
        f"{max(test_ues)-min(test_ues):.8f}"
    )

    print(
        "Threshold range: "
        f"{min(threshold_values):.12f} – "
        f"{max(threshold_values):.12f}"
    )


# ============================================================
# Save CSV
# ============================================================

output = (
    ROOT
    / "evaluation"
    / "li2025_ue_threshold_sensitivity.csv"
)

output.parent.mkdir(
    parents=True,
    exist_ok=True
)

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
            "threshold",
            "validation_ue",
            "test_ue",
            "precision",
            "recall",
            "flagged_fraction",
        ]
    )

    writer.writeheader()
    writer.writerows(rows)


print(
    "\nSaved:",
    output
)

print(
    "\nExpected CAMUF test U-E "
    "≈ 0.404513"
)

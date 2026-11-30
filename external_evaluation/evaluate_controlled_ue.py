from pathlib import Path
import numpy as np

# ============================================================
# Memory-safe controlled U-E evaluation
#
# Validation:
#   - SAME Deep Ensemble segmentation error target for all methods
#   - Select each baseline threshold ONLY on validation data
#   - Streaming histogram; no huge arrays stored in RAM
#
# Test:
#   - Freeze validation-selected thresholds
#   - Evaluate MC Dropout, TTA, Deep Ensemble
#   - CAMUF uses its already-frozen validation threshold
# ============================================================

ROOT = Path("results")

VAL_ROOT = ROOT / "uncertainty_cache_calibration"
TEST_ROOT = ROOT / "uncertainty_cache"
CAMUF_TEST_DIR = ROOT / "camuf_test_cache"

METHODS = {
    "MC Dropout": "mc_dropout",
    "TTA": "tta",
    "Deep Ensemble": "deep_ensemble",
}

CAMUF_THRESHOLD = 0.2680234113712375

# Large enough for precise threshold estimation while remaining tiny in RAM.
N_BINS = 10000


# ============================================================
# STEP 1 — Find validation uncertainty ranges
# ============================================================

print("=" * 80)
print("STEP 1: VALIDATION UNCERTAINTY RANGES")
print("=" * 80)

val_dirs = {
    name: VAL_ROOT / folder
    for name, folder in METHODS.items()
}

val_sets = {
    name: {p.name for p in directory.glob("*.npz")}
    for name, directory in val_dirs.items()
}

val_common = sorted(
    set.intersection(*val_sets.values())
)

print("Common validation slices:", len(val_common))

ranges = {
    name: [np.inf, -np.inf]
    for name in METHODS
}

for i, filename in enumerate(val_common, 1):

    for name, directory in val_dirs.items():

        d = np.load(directory / filename)

        u = d["uncertainty"].astype(np.float64)

        ranges[name][0] = min(
            ranges[name][0],
            float(np.min(u))
        )

        ranges[name][1] = max(
            ranges[name][1],
            float(np.max(u))
        )

    if i % 1000 == 0 or i == len(val_common):
        print(f"Range scan {i}/{len(val_common)}")


print("\nValidation uncertainty ranges:")

for name, (lo, hi) in ranges.items():
    print(
        f"{name:18s}: "
        f"[{lo:.12f}, {hi:.12f}]"
    )


# ============================================================
# STEP 2 — Build validation histograms
#
# For each method:
#
# error_hist[b]   = number of actual DE errors in uncertainty bin b
# correct_hist[b] = number of correct pixels in uncertainty bin b
#
# ============================================================

print("\n" + "=" * 80)
print("STEP 2: BUILD VALIDATION HISTOGRAMS")
print("=" * 80)

error_hist = {
    name: np.zeros(N_BINS, dtype=np.int64)
    for name in METHODS
}

correct_hist = {
    name: np.zeros(N_BINS, dtype=np.int64)
    for name in METHODS
}

total_errors = 0
total_correct = 0


for i, filename in enumerate(val_common, 1):

    # SAME DE error target for every method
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

        uncertainty = (
            d["uncertainty"]
            .astype(np.float64)
        )

        lo, hi = ranges[name]

        # Normalize only for common histogram indexing.
        if hi > lo:
            u_norm = (
                (uncertainty - lo)
                / (hi - lo)
            )
        else:
            u_norm = np.zeros_like(uncertainty)

        u_norm = np.clip(
            u_norm,
            0.0,
            1.0
        )


        h_error, _ = np.histogram(
            u_norm[error],
            bins=N_BINS,
            range=(0.0, 1.0)
        )

        h_correct, _ = np.histogram(
            u_norm[~error],
            bins=N_BINS,
            range=(0.0, 1.0)
        )

        error_hist[name] += h_error
        correct_hist[name] += h_correct


    if i % 1000 == 0 or i == len(val_common):
        print(
            f"Histogram {i}/{len(val_common)}"
        )


total = total_errors + total_correct

print("\nValidation target:")
print(f"Pixels       : {total:,}")
print(f"Errors       : {total_errors:,}")
print(
    f"Error rate   : "
    f"{total_errors/total:.9f}"
)


# ============================================================
# STEP 3 — Find validation threshold maximizing U-E
#
# High uncertainty = score >= threshold.
#
# Moving from high → low uncertainty:
# TP = cumulative errors
# FP = cumulative correct pixels
#
# U-E = 2TP / (2TP + FP + FN)
# ============================================================

print("\n" + "=" * 80)
print("STEP 3: VALIDATION THRESHOLD SELECTION")
print("=" * 80)

thresholds = {}
validation_results = {}


for name in METHODS:

    # Reverse cumulative sums:
    # pixels at or ABOVE each threshold.
    tp = np.cumsum(
        error_hist[name][::-1],
        dtype=np.int64
    )[::-1]

    fp = np.cumsum(
        correct_hist[name][::-1],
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

    best_idx = int(
        np.argmax(ue)
    )

    # Normalized threshold represented by left edge
    norm_threshold = (
        best_idx / N_BINS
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

    thresholds[name] = raw_threshold

    validation_results[name] = {
        "threshold": raw_threshold,
        "ue": float(ue[best_idx]),
        "precision": precision,
        "recall": recall,
    }


    print(f"\n{name}")
    print("-" * 50)

    print(
        f"Raw threshold : "
        f"{raw_threshold:.12f}"
    )

    print(
        f"Validation U-E: "
        f"{ue[best_idx]:.6f}"
    )

    print(
        f"Precision     : "
        f"{precision:.6f}"
    )

    print(
        f"Recall        : "
        f"{recall:.6f}"
    )


# ============================================================
# STEP 4 — Frozen test evaluation
# ============================================================

print("\n" + "=" * 80)
print("STEP 4: FROZEN TEST EVALUATION")
print("=" * 80)

test_dirs = {
    name: TEST_ROOT / folder
    for name, folder in METHODS.items()
}

test_sets = {
    name: {p.name for p in directory.glob("*.npz")}
    for name, directory in test_dirs.items()
}

camuf_files = {
    p.name
    for p in CAMUF_TEST_DIR.glob("*.npz")
}

common_test = sorted(
    set.intersection(
        *test_sets.values(),
        camuf_files
    )
)

print("Common test slices:", len(common_test))


stats = {
    name: {
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "tn": 0,
    }
    for name in list(METHODS) + ["CAMUF"]
}


for i, filename in enumerate(common_test, 1):

    # SAME DE error target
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


    # --------------------------------------------------------
    # Baselines
    # --------------------------------------------------------

    for name, directory in test_dirs.items():

        d = np.load(
            directory / filename
        )

        uncertainty = d["uncertainty"]

        high_uncertainty = (
            uncertainty >= thresholds[name]
        )

        stats[name]["tp"] += np.count_nonzero(
            high_uncertainty & error
        )

        stats[name]["fp"] += np.count_nonzero(
            high_uncertainty & ~error
        )

        stats[name]["fn"] += np.count_nonzero(
            ~high_uncertainty & error
        )

        stats[name]["tn"] += np.count_nonzero(
            ~high_uncertainty & ~error
        )


    # --------------------------------------------------------
    # CAMUF
    # --------------------------------------------------------

    c = np.load(
        CAMUF_TEST_DIR / filename
    )

    stored_error = (
        c["error_target"].astype(bool)
    )

    # Critical consistency check
    if not np.array_equal(
        stored_error,
        error
    ):
        raise RuntimeError(
            "CAMUF error-target mismatch: "
            + filename
        )

    high_camuf = (
        c["camuf_probability"]
        >= CAMUF_THRESHOLD
    )

    stats["CAMUF"]["tp"] += np.count_nonzero(
        high_camuf & error
    )

    stats["CAMUF"]["fp"] += np.count_nonzero(
        high_camuf & ~error
    )

    stats["CAMUF"]["fn"] += np.count_nonzero(
        ~high_camuf & error
    )

    stats["CAMUF"]["tn"] += np.count_nonzero(
        ~high_camuf & ~error
    )


    if i % 1000 == 0 or i == len(common_test):
        print(
            f"Test {i}/{len(common_test)}"
        )


# ============================================================
# STEP 5 — Final table
# ============================================================

print("\n" + "=" * 100)
print("FINAL CONTROLLED U-E RESULTS")
print("=" * 100)

print(
    f"{'Method':18s}"
    f"{'Threshold':>16s}"
    f"{'U-E ↑':>12s}"
    f"{'Precision':>12s}"
    f"{'Recall':>12s}"
    f"{'Flagged %':>12s}"
)

print("-" * 82)


for name, s in stats.items():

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

    flagged_fraction = (
        (tp + fp)
        / (tp + fp + fn + tn)
    )

    threshold = (
        CAMUF_THRESHOLD
        if name == "CAMUF"
        else thresholds[name]
    )

    print(
        f"{name:18s}"
        f"{threshold:16.10f}"
        f"{ue:12.6f}"
        f"{precision:12.6f}"
        f"{recall:12.6f}"
        f"{100*flagged_fraction:11.4f}%"
    )

    print(
        f"   TP={tp:,}  "
        f"FP={fp:,}  "
        f"FN={fn:,}  "
        f"TN={tn:,}"
    )


print("\nChecks:")
print(
    "Expected test error pixels: 841,010"
)
print(
    "Expected CAMUF U-E: approximately 0.404513"
)

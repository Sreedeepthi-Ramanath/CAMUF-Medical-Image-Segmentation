from pathlib import Path
import numpy as np

# ============================================================
# Controlled UCM comparison
#
# SAME:
#   test set
#   DE reference segmentation
#   ground truth
#   error target
#   UCM implementation
#
# DIFFERENT:
#   uncertainty estimator only
#
# Methods:
#   MC Dropout
#   TTA
#   Deep Ensemble
#   CAMUF
# ============================================================

ROOT = Path("results")

DIRS = {
    "MC Dropout": ROOT / "uncertainty_cache/mc_dropout",
    "TTA": ROOT / "uncertainty_cache/tta",
    "Deep Ensemble": ROOT / "uncertainty_cache/deep_ensemble",
    "CAMUF": ROOT / "camuf_test_cache",
}

BINS = 1000

# ------------------------------------------------------------
# Verify filenames align
# ------------------------------------------------------------

file_sets = {
    name: {p.name for p in directory.glob("*.npz")}
    for name, directory in DIRS.items()
}

common_files = set.intersection(*file_sets.values())

print("=" * 78)
print("Controlled Li et al. UCM comparison")
print("=" * 78)

for name, files in file_sets.items():
    print(f"{name:15s}: {len(files):,} files")

print(f"\nCommon files    : {len(common_files):,}")

if len(common_files) != 16434:
    print(
        "WARNING: Expected 16,434 common test slices."
    )

for name, files in file_sets.items():
    missing = common_files.symmetric_difference(files)

    if missing:
        print(
            f"WARNING: filename mismatch for {name}: "
            f"{len(missing)}"
        )


# ============================================================
# First determine raw uncertainty ranges.
#
# CAMUF is naturally [0,1].
# Raw MC/TTA/DE uncertainty may have different ranges.
#
# For each method we use its empirical min/max so the histogram
# represents that method's uncertainty distribution.
#
# UCM itself is invariant to a linear rescaling of the uncertainty
# axis when density estimation is transformed consistently.
# ============================================================

ranges = {
    name: [np.inf, -np.inf]
    for name in DIRS
}

ordered_files = sorted(common_files)

print("\nFinding uncertainty ranges...")

for idx, filename in enumerate(ordered_files, 1):

    for name, directory in DIRS.items():

        d = np.load(directory / filename)

        if name == "CAMUF":
            u = d["camuf_probability"]
        else:
            u = d["uncertainty"]

        ranges[name][0] = min(
            ranges[name][0],
            float(np.min(u))
        )

        ranges[name][1] = max(
            ranges[name][1],
            float(np.max(u))
        )

    if idx % 2000 == 0 or idx == len(ordered_files):
        print(
            f"Range scan: {idx}/{len(ordered_files)}"
        )


print("\nObserved uncertainty ranges")

for name, (lo, hi) in ranges.items():
    print(
        f"{name:15s}: [{lo:.10f}, {hi:.10f}]"
    )


# ============================================================
# Histograms
# ============================================================

correct_hist = {
    name: np.zeros(BINS, dtype=np.int64)
    for name in DIRS
}

error_hist = {
    name: np.zeros(BINS, dtype=np.int64)
    for name in DIRS
}

correct_count = 0
error_count = 0


print("\nBuilding controlled distributions...")

for idx, filename in enumerate(ordered_files, 1):

    # --------------------------------------------------------
    # DE defines the reference segmentation for EVERY method.
    # --------------------------------------------------------

    de = np.load(
        DIRS["Deep Ensemble"] / filename
    )

    de_probability = (
        de["mean_prediction"]
        .astype(np.float32)
    )

    ground_truth = (
        de["ground_truth"] > 0.5
    )

    de_prediction = (
        de_probability >= 0.5
    )

    error = (
        de_prediction != ground_truth
    )

    if idx == 1:
        error_count = 0
        correct_count = 0

    error_count += np.count_nonzero(error)
    correct_count += np.count_nonzero(~error)


    # --------------------------------------------------------
    # Load each uncertainty estimator.
    # --------------------------------------------------------

    for name, directory in DIRS.items():

        d = np.load(directory / filename)

        if name == "CAMUF":
            uncertainty = (
                d["camuf_probability"]
                .astype(np.float64)
            )

            # Strong sanity check:
            # CAMUF's stored error target must equal
            # our reconstructed DE error target.
            stored_error = (
                d["error_target"].astype(bool)
            )

            if not np.array_equal(
                stored_error,
                error
            ):
                raise RuntimeError(
                    f"CAMUF/DE error-target mismatch: "
                    f"{filename}"
                )

        else:
            uncertainty = (
                d["uncertainty"]
                .astype(np.float64)
            )


        # ----------------------------------------------------
        # Normalize uncertainty axis to [0,1].
        #
        # This only linearly transforms the x-axis and allows
        # identical histogram resolution for all methods.
        # ----------------------------------------------------

        lo, hi = ranges[name]

        if hi > lo:
            u_norm = (
                (uncertainty - lo)
                / (hi - lo)
            )
        else:
            u_norm = np.zeros_like(
                uncertainty
            )

        u_norm = np.clip(
            u_norm,
            0.0,
            1.0
        )


        h_correct, _ = np.histogram(
            u_norm[~error],
            bins=BINS,
            range=(0.0, 1.0)
        )

        h_error, _ = np.histogram(
            u_norm[error],
            bins=BINS,
            range=(0.0, 1.0)
        )

        correct_hist[name] += h_correct
        error_hist[name] += h_error


    if idx % 1000 == 0 or idx == len(ordered_files):
        print(
            f"Processed {idx}/{len(ordered_files)}"
        )


# ============================================================
# Calculate Eq. 12 UCM
# ============================================================

print("\n" + "=" * 78)
print("CONTROLLED RESULTS")
print("=" * 78)

print(f"Correct pixels : {correct_count:,}")
print(f"Error pixels   : {error_count:,}")
print(
    f"Error rate     : "
    f"{error_count/(correct_count+error_count):.9f}"
)

print("\n")
print(
    f"{'Method':18s}"
    f"{'Overlap':>15s}"
    f"{'UCM ↓':>15s}"
)

print("-" * 48)

results = {}

for name in DIRS:

    pc = (
        correct_hist[name].astype(np.float64)
        / correct_count
    )

    pe = (
        error_hist[name].astype(np.float64)
        / error_count
    )

    overlap = np.minimum(
        pc,
        pe
    ).sum()

    ucm = overlap / 2.0

    results[name] = ucm

    print(
        f"{name:18s}"
        f"{overlap:15.8f}"
        f"{ucm:15.8f}"
    )


# ============================================================
# Relative comparison against CAMUF
# ============================================================

camuf_ucm = results["CAMUF"]

print("\nRelative UCM reduction vs baseline")
print("-" * 48)

for name in [
    "MC Dropout",
    "TTA",
    "Deep Ensemble",
]:

    baseline = results[name]

    reduction = (
        (baseline - camuf_ucm)
        / baseline
        * 100.0
    )

    print(
        f"CAMUF vs {name:15s}: "
        f"{reduction:+.2f}%"
    )


print("\nSanity check:")
print(
    "CAMUF UCM should be approximately "
    "0.03894."
)

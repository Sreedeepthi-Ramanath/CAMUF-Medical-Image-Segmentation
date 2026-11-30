from pathlib import Path
import numpy as np
import csv

# ============================================================
# Li et al. (2025) UCM histogram-resolution sensitivity analysis
#
# Purpose:
# Evaluate whether CAMUF UCM is stable with respect to the
# histogram resolution used to approximate the uncertainty
# density curves in Li et al. Eq. (12).
#
# This script DOES NOT modify any existing results.
# ============================================================

RESULT_DIR = Path("results/camuf_test_cache")

BIN_COUNTS = [100, 250, 500, 1000, 2000, 5000]

OUTPUT_CSV = Path(
    "results/evaluation/li2025_ucm_histogram_sensitivity.csv"
)

files = sorted(RESULT_DIR.glob("*.npz"))

print("=" * 76)
print("Li et al. (2025) UCM Histogram Sensitivity Analysis")
print("=" * 76)

print(f"Result directory : {RESULT_DIR}")
print(f"NPZ files found  : {len(files)}")
print(f"Bin counts       : {BIN_COUNTS}")

if len(files) == 0:
    raise RuntimeError(
        f"No .npz files found in {RESULT_DIR}"
    )


# ============================================================
# Create histogram accumulators
# ============================================================

correct_histograms = {
    bins: np.zeros(bins, dtype=np.int64)
    for bins in BIN_COUNTS
}

incorrect_histograms = {
    bins: np.zeros(bins, dtype=np.int64)
    for bins in BIN_COUNTS
}

correct_count = 0
incorrect_count = 0

global_min = np.inf
global_max = -np.inf


# ============================================================
# Process CAMUF test cache
# ============================================================

print("\nBuilding histograms...")

for idx, path in enumerate(files, start=1):

    data = np.load(path)

    uncertainty = (
        data["camuf_probability"]
        .astype(np.float64)
        .reshape(-1)
    )

    error = (
        data["error_target"]
        .astype(bool)
        .reshape(-1)
    )

    correct_values = uncertainty[~error]
    incorrect_values = uncertainty[error]

    correct_count += correct_values.size
    incorrect_count += incorrect_values.size

    if uncertainty.size > 0:
        global_min = min(
            global_min,
            float(uncertainty.min())
        )
        global_max = max(
            global_max,
            float(uncertainty.max())
        )

    # --------------------------------------------------------
    # Build independent histograms for each requested
    # resolution.
    #
    # Fixed range [0, 1] because CAMUF outputs probabilities.
    # --------------------------------------------------------

    for bins in BIN_COUNTS:

        h_correct, _ = np.histogram(
            correct_values,
            bins=bins,
            range=(0.0, 1.0)
        )

        h_incorrect, _ = np.histogram(
            incorrect_values,
            bins=bins,
            range=(0.0, 1.0)
        )

        correct_histograms[bins] += h_correct
        incorrect_histograms[bins] += h_incorrect

    if idx % 1000 == 0 or idx == len(files):
        print(
            f"Processed {idx}/{len(files)} files"
        )


# ============================================================
# Sanity checks
# ============================================================

total_pixels = correct_count + incorrect_count

print("\nDataset summary")
print("-" * 76)

print(f"Total pixels     : {total_pixels:,}")
print(f"Correct pixels   : {correct_count:,}")
print(f"Incorrect pixels : {incorrect_count:,}")
print(
    f"Error prevalence : "
    f"{incorrect_count / total_pixels:.9f}"
)

print(
    f"CAMUF range      : "
    f"[{global_min:.8f}, {global_max:.8f}]"
)


# ============================================================
# Eq. (12)
#
# UCM =
#
# integral min(mu_i(u), mu_c(u)) du
# ---------------------------------
# integral mu_i(u)du + integral mu_c(u)du
#
#
# Each empirical density is normalized independently.
#
# With equal-width bins:
#
# integral mu(u) du = 1
#
# for each distribution.
#
# Therefore denominator = 2.
#
# Using probability mass per bin:
#
# UCM = sum(min(p_i, p_c)) / 2
#
# ============================================================

results = []

print("\n" + "=" * 76)
print("UCM SENSITIVITY RESULTS")
print("=" * 76)

print(
    f"{'Bins':>8} "
    f"{'Bin width':>14} "
    f"{'Overlap':>14} "
    f"{'UCM':>14}"
)

print("-" * 76)

for bins in BIN_COUNTS:

    correct_hist = correct_histograms[bins]
    incorrect_hist = incorrect_histograms[bins]

    # Verify all pixels were counted.
    assert correct_hist.sum() == correct_count
    assert incorrect_hist.sum() == incorrect_count

    # Independently normalize each distribution.
    p_correct = (
        correct_hist.astype(np.float64)
        / correct_count
    )

    p_incorrect = (
        incorrect_hist.astype(np.float64)
        / incorrect_count
    )

    # Histogram approximation of overlap integral.
    overlap = np.minimum(
        p_correct,
        p_incorrect
    ).sum()

    # Eq. (12) denominator is 2 because both
    # normalized distributions integrate to 1.
    ucm = overlap / 2.0

    bin_width = 1.0 / bins

    results.append(
        {
            "bins": bins,
            "bin_width": bin_width,
            "overlap": overlap,
            "ucm": ucm,
        }
    )

    print(
        f"{bins:8d} "
        f"{bin_width:14.8f} "
        f"{overlap:14.8f} "
        f"{ucm:14.8f}"
    )


# ============================================================
# Stability analysis
# ============================================================

ucm_values = np.array(
    [r["ucm"] for r in results],
    dtype=np.float64
)

ucm_mean = float(np.mean(ucm_values))
ucm_std = float(np.std(ucm_values))
ucm_min = float(np.min(ucm_values))
ucm_max = float(np.max(ucm_values))

absolute_range = ucm_max - ucm_min

relative_range = (
    absolute_range / ucm_mean
    if ucm_mean > 0
    else np.nan
)


print("\n" + "=" * 76)
print("STABILITY SUMMARY")
print("=" * 76)

print(f"Mean UCM              : {ucm_mean:.8f}")
print(f"Std UCM               : {ucm_std:.8f}")
print(f"Minimum UCM           : {ucm_min:.8f}")
print(f"Maximum UCM           : {ucm_max:.8f}")
print(f"Absolute range        : {absolute_range:.8f}")
print(f"Relative range        : {relative_range * 100:.4f}%")


# ============================================================
# Difference relative to 1000-bin result
# ============================================================

reference = next(
    r["ucm"]
    for r in results
    if r["bins"] == 1000
)

print("\nDifference from 1000-bin UCM")
print("-" * 76)

for r in results:

    absolute_difference = (
        r["ucm"] - reference
    )

    relative_difference = (
        absolute_difference / reference
    )

    r["difference_from_1000"] = (
        absolute_difference
    )

    r["relative_difference_percent"] = (
        relative_difference * 100.0
    )

    print(
        f"{r['bins']:5d} bins : "
        f"{absolute_difference:+.8f} "
        f"({relative_difference * 100:+.4f}%)"
    )


# ============================================================
# Save results
# ============================================================

OUTPUT_CSV.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(
    OUTPUT_CSV,
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "bins",
            "bin_width",
            "overlap",
            "ucm",
            "difference_from_1000",
            "relative_difference_percent",
        ],
    )

    writer.writeheader()
    writer.writerows(results)


print("\nSaved:")
print(OUTPUT_CSV)

print("\nAnalysis complete.")

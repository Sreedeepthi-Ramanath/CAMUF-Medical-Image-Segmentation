from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# FINAL CONTROLLED PRECISION–RECALL CURVES
# Adult BraTS 2023 — 128 × 128
#
# IMPORTANT:
# - Same Deep Ensemble reference segmentation-error target
#   for ALL methods.
# - Streaming computation: does NOT store all ~269M pixels.
# - Uses the same monotonic log transform and 500k-bin
#   approximation as the frozen controlled AUPRC evaluation.
# ============================================================

ROOT = Path("results")

BASELINE_ROOT = ROOT / "uncertainty_cache"
CAMUF_DIR = ROOT / "camuf_test_cache"

OUTPUT_DIR = ROOT / "figures" / "final_report"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METHODS = {
    "MC Dropout": BASELINE_ROOT / "mc_dropout",
    "Enhanced TTA": BASELINE_ROOT / "tta",
    "Deep Ensemble": BASELINE_ROOT / "deep_ensemble",
    "CAMUF": CAMUF_DIR,
}

# Frozen score ranges from controlled evaluation.
# We still verify them while processing.
RAW_RANGES = {
    "MC Dropout": (0.0, 0.2427056282759),
    "Enhanced TTA": (0.0, 0.2459989041090),
    "Deep Ensemble": (0.0, 0.2221978902817),
    "CAMUF": (0.001955749001354, 0.4552027881145),
}

EPS = 1e-10
N_BINS = 500_000

# Frozen final AUPRC values from the converged controlled run.
EXPECTED_AUPRC = {
    "MC Dropout": 0.28791755,
    "Enhanced TTA": 0.18800637,
    "Deep Ensemble": 0.30981070,
    "CAMUF": 0.32513532,
}


# ============================================================
# 1. Find common files
# ============================================================

file_sets = {
    name: {p.name for p in directory.glob("*.npz")}
    for name, directory in METHODS.items()
}

common_files = sorted(set.intersection(*file_sets.values()))

print("=" * 80)
print("FINAL CONTROLLED PRECISION–RECALL CURVES")
print("=" * 80)

for name, files in file_sets.items():
    print(f"{name:18s}: {len(files):,} files")

print(f"\nCommon test slices: {len(common_files):,}")

if len(common_files) != 16434:
    raise RuntimeError(
        f"Expected 16,434 common slices, got {len(common_files)}"
    )


# ============================================================
# 2. Score helper
# ============================================================

def get_score(name, data):

    if name == "CAMUF":
        return data["camuf_probability"].astype(np.float64)

    return data["uncertainty"].astype(np.float64)


# ============================================================
# 3. Prepare log ranges
# ============================================================

log_ranges = {}

for name, (raw_min, raw_max) in RAW_RANGES.items():

    log_min = np.log1p(raw_min / EPS)
    log_max = np.log1p(raw_max / EPS)

    log_ranges[name] = (log_min, log_max)


# ============================================================
# 4. Streaming histograms
# ============================================================

positive_hist = {
    name: np.zeros(N_BINS, dtype=np.int64)
    for name in METHODS
}

negative_hist = {
    name: np.zeros(N_BINS, dtype=np.int64)
    for name in METHODS
}

total_positive = 0
total_negative = 0


print("\nBuilding streaming histograms...")


for i, filename in enumerate(common_files, 1):

    # --------------------------------------------------------
    # Common DE-reference segmentation error target
    # --------------------------------------------------------

    with np.load(
        METHODS["Deep Ensemble"] / filename
    ) as de:

        gt = de["ground_truth"] > 0.5

        reference_prediction = (
            de["mean_prediction"] >= 0.5
        )

        error = reference_prediction != gt


    total_positive += int(np.count_nonzero(error))
    total_negative += int(np.count_nonzero(~error))


    # --------------------------------------------------------
    # All uncertainty methods
    # --------------------------------------------------------

    for name, directory in METHODS.items():

        with np.load(directory / filename) as d:

            score = get_score(name, d)

            # CAMUF cache already stores the error target.
            # Verify that it is identical to the controlled target.
            if name == "CAMUF":

                stored_error = d["error_target"].astype(bool)

                if not np.array_equal(
                    stored_error,
                    error
                ):
                    raise RuntimeError(
                        f"CAMUF error-target mismatch: {filename}"
                    )


            # ------------------------------------------------
            # Monotonic log transformation
            # ------------------------------------------------

            z = np.log1p(score / EPS)

            z_min, z_max = log_ranges[name]

            z_norm = (
                (z - z_min)
                / (z_max - z_min)
            )

            z_norm = np.clip(
                z_norm,
                0.0,
                1.0
            )


            # ------------------------------------------------
            # Histogram for error / correct pixels
            # ------------------------------------------------

            h_pos, _ = np.histogram(
                z_norm[error],
                bins=N_BINS,
                range=(0.0, 1.0)
            )

            h_neg, _ = np.histogram(
                z_norm[~error],
                bins=N_BINS,
                range=(0.0, 1.0)
            )

            positive_hist[name] += h_pos
            negative_hist[name] += h_neg


    if i % 1000 == 0 or i == len(common_files):

        print(
            f"Processed {i:,}/{len(common_files):,}"
        )


# ============================================================
# 5. Validate target
# ============================================================

total_pixels = total_positive + total_negative
prevalence = total_positive / total_pixels

print("\n" + "=" * 80)
print("CONTROLLED ERROR TARGET")
print("=" * 80)

print(f"Total pixels : {total_pixels:,}")
print(f"Errors       : {total_positive:,}")
print(f"Correct      : {total_negative:,}")
print(f"Prevalence   : {prevalence:.9f}")
print(f"Prevalence % : {100 * prevalence:.4f}%")


if total_positive != 841010:
    raise RuntimeError(
        f"Expected 841,010 errors, got {total_positive:,}"
    )

if total_pixels != 269254656:
    raise RuntimeError(
        f"Unexpected total pixel count: {total_pixels:,}"
    )


# ============================================================
# 6. Precision–Recall calculation
# ============================================================

def precision_recall_from_hist(
    pos_hist,
    neg_hist,
    total_pos,
):

    # Sweep threshold from high uncertainty to low uncertainty.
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

    precision = np.divide(
        tp.astype(np.float64),
        tp + fp,
        out=np.ones_like(
            recall,
            dtype=np.float64
        ),
        where=(tp + fp) > 0
    )


    # Add starting point:
    # no pixels predicted as errors
    recall_plot = np.concatenate(
        ([0.0], recall)
    )

    precision_plot = np.concatenate(
        ([1.0], precision)
    )


    # Average Precision:
    # sum precision * change in recall
    previous_recall = np.concatenate(
        ([0.0], recall[:-1])
    )

    delta_recall = recall - previous_recall

    average_precision = np.sum(
        precision * delta_recall
    )


    return (
        recall_plot,
        precision_plot,
        float(average_precision)
    )


# ============================================================
# 7. Calculate all curves
# ============================================================

curves = {}

print("\n" + "=" * 80)
print("FINAL AUPRC CHECK")
print("=" * 80)


for name in METHODS:

    recall, precision, ap = precision_recall_from_hist(
        positive_hist[name],
        negative_hist[name],
        total_positive
    )

    curves[name] = {
        "recall": recall,
        "precision": precision,
        "ap": ap,
    }

    expected = EXPECTED_AUPRC[name]

    difference = abs(ap - expected)

    print(
        f"{name:18s}: "
        f"AUPRC = {ap:.8f}  "
        f"(expected {expected:.8f}, "
        f"Δ={difference:.2e})"
    )

    # Numerical sanity check
    if difference > 5e-5:
        raise RuntimeError(
            f"AUPRC mismatch for {name}. "
            f"Computed={ap:.8f}, expected={expected:.8f}"
        )


# ============================================================
# 8. Publication-quality plot
# ============================================================

plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


fig, ax = plt.subplots(
    figsize=(7.2, 5.8)
)


# Plot baselines first and CAMUF last
plot_order = [
    "MC Dropout",
    "Enhanced TTA",
    "Deep Ensemble",
    "CAMUF",
]


for name in plot_order:

    curve = curves[name]

    # Slightly emphasize CAMUF
    linewidth = 2.7 if name == "CAMUF" else 2.0
    zorder = 5 if name == "CAMUF" else 3

    ax.plot(
        curve["recall"],
        curve["precision"],
        linewidth=linewidth,
        zorder=zorder,
        label=(
            f"{name} "
            f"(AUPRC = {curve['ap']:.3f})"
        )
    )


# Random classifier / prevalence baseline
ax.axhline(
    y=prevalence,
    linestyle="--",
    linewidth=1.4,
    label=(
        f"Error prevalence "
        f"({100 * prevalence:.3f}%)"
    )
)


# ============================================================
# 9. Styling
# ============================================================

ax.set_xlabel(
    "Recall (fraction of segmentation errors detected)"
)

ax.set_ylabel(
    "Precision (fraction of flagged pixels that are errors)"
)

ax.set_title(
    "Controlled Pixel-Level Segmentation Error Detection"
)

ax.set_xlim(0.0, 1.0)
ax.set_ylim(0.0, 1.0)

ax.grid(
    True,
    alpha=0.20,
    linewidth=0.8
)

ax.legend(
    loc="upper right",
    frameon=True
)

# Remove unnecessary borders
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)


# Small experimental-context annotation
ax.text(
    0.02,
    0.025,
    (
        "Adult BraTS 2023 | 16,434 slices | "
        "error prevalence = 0.312%"
    ),
    transform=ax.transAxes,
    fontsize=8.5,
    alpha=0.75
)


fig.tight_layout()


# ============================================================
# 10. Save
# ============================================================

png_path = (
    OUTPUT_DIR
    / "controlled_precision_recall_curve.png"
)

pdf_path = (
    OUTPUT_DIR
    / "controlled_precision_recall_curve.pdf"
)

svg_path = (
    OUTPUT_DIR
    / "controlled_precision_recall_curve.svg"
)


fig.savefig(
    png_path,
    dpi=600,
    bbox_inches="tight"
)

fig.savefig(
    pdf_path,
    bbox_inches="tight"
)

fig.savefig(
    svg_path,
    bbox_inches="tight"
)

plt.close(fig)


print("\n" + "=" * 80)
print("FIGURE SAVED")
print("=" * 80)

print("PNG :", png_path)
print("PDF :", pdf_path)
print("SVG :", svg_path)

print("\nDone.")

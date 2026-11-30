from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

# ============================================================
# PATHS
# ============================================================

ROOT = Path("external_validation/brats_africa")

PROB_DIR = ROOT / "results/camuf_frozen/probabilities"
IMAGE_DIR = ROOT / "processed_128/images"
QUAL_DIR = ROOT / "results/camuf_frozen/qualitative"

SELECTED_CSV = QUAL_DIR / "selected_cases.csv"

OUT_PNG = QUAL_DIR / "africa_camuf_qualitative_publication.png"
OUT_PDF = QUAL_DIR / "africa_camuf_qualitative_publication.pdf"

selected = pd.read_csv(SELECTED_CSV)


# ============================================================
# HELPERS
# ============================================================

def squeeze2d(x):
    return np.squeeze(np.asarray(x))


def normalize_flair(x):
    """
    Display-only normalization.
    Does NOT modify model inputs/results.
    """
    x = np.asarray(x, dtype=np.float32)

    brain = x != 0

    if brain.any():
        lo, hi = np.percentile(
            x[brain],
            [1, 99]
        )
    else:
        lo, hi = x.min(), x.max()

    if hi <= lo:
        return np.zeros_like(x)

    x = np.clip(x, lo, hi)

    return (x - lo) / (hi - lo)


# ============================================================
# LOAD SELECTED CASES
# ============================================================

cases = []

raw_uncertainty_values = []

for _, row in selected.iterrows():

    filename = row["filename"]

    npz_path = PROB_DIR / filename
    image_path = IMAGE_DIR / filename.replace(
        ".npz",
        ".npy"
    )

    if not npz_path.exists():
        raise FileNotFoundError(npz_path)

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    image = np.load(image_path)

    flair = normalize_flair(
        image[0]
    )

    with np.load(npz_path) as d:

        gt = squeeze2d(
            d["ground_truth"]
        )

        prediction = squeeze2d(
            d["reference_prediction"]
        )

        error = squeeze2d(
            d["error_target"]
        )

        mc = squeeze2d(
            d["mc_raw_uncertainty"]
        )

        tta = squeeze2d(
            d["tta_raw_uncertainty"]
        )

        de = squeeze2d(
            d["ensemble_raw_uncertainty"]
        )

        camuf = squeeze2d(
            d["camuf_probability"]
        )

    # Collect positive raw uncertainty values for a single
    # shared MC/TTA/DE visualization scale.
    for raw_map in [mc, tta, de]:

        positive = raw_map[
            np.isfinite(raw_map)
            & (raw_map > 0)
        ]

        if positive.size:
            raw_uncertainty_values.append(
                positive.reshape(-1)
            )

    cases.append({
        "row": row,
        "flair": flair,
        "gt": gt,
        "prediction": prediction,
        "error": error,
        "mc": mc,
        "tta": tta,
        "de": de,
        "camuf": camuf,
    })


# ============================================================
# SHARED RAW UNCERTAINTY SCALE
# ============================================================

all_raw = np.concatenate(
    raw_uncertainty_values
)

# Display-only robust upper bound.
# One common scale is used for MC, TTA and DE.
RAW_VMAX = float(
    np.percentile(
        all_raw,
        99
    )
)

if RAW_VMAX <= 0:
    RAW_VMAX = 1.0

print("=" * 78)
print("PUBLICATION QUALITATIVE FIGURE")
print("=" * 78)

print(
    "Shared MC/TTA/DE raw uncertainty range:"
)
print(
    f"0 -> {RAW_VMAX:.6f}"
)

print(
    "CAMUF probability range displayed: 0 -> 1"
)


# ============================================================
# FIGURE
# ============================================================

column_titles = [
    "FLAIR",
    "Ground Truth",
    "DE Prediction",
    "Actual Error",
    "MC Dropout",
    "TTA",
    "Deep Ensemble",
    "CAMUF",
]

fig, axes = plt.subplots(
    3,
    8,
    figsize=(18.5, 7.5)
)

# More room on left for row labels
plt.subplots_adjust(
    left=0.12,
    right=0.91,
    top=0.90,
    bottom=0.12,
    wspace=0.06,
    hspace=0.16
)


# ============================================================
# DRAW ROWS
# ============================================================

for r, case in enumerate(cases):

    row = case["row"]

    flair = case["flair"]
    gt = case["gt"]
    pred = case["prediction"]
    error = case["error"]

    mc = case["mc"]
    tta = case["tta"]
    de = case["de"]
    camuf = case["camuf"]

    # --------------------------------------------------------
    # Structural images
    # --------------------------------------------------------

    axes[r, 0].imshow(
        flair,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[r, 1].imshow(
        gt,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[r, 2].imshow(
        pred,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[r, 3].imshow(
        error,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    # --------------------------------------------------------
    # Raw uncertainty maps
    # SAME scale for MC / TTA / DE
    # --------------------------------------------------------

    for col, unc in zip(
        [4, 5, 6],
        [mc, tta, de]
    ):

        axes[r, col].imshow(
            unc,
            cmap="inferno",
            vmin=0,
            vmax=RAW_VMAX
        )

        # White contour = true segmentation error
        if np.any(error > 0):
            axes[r, col].contour(
                error,
                levels=[0.5],
                linewidths=0.65,
                colors="cyan"
            )

    # --------------------------------------------------------
    # CAMUF
    # Actual probability scale 0-1
    # --------------------------------------------------------

    axes[r, 7].imshow(
        camuf,
        cmap="inferno",
        vmin=0,
        vmax=1
    )

    if np.any(error > 0):
        axes[r, 7].contour(
            error,
            levels=[0.5],
            linewidths=0.65,
            colors="white"
        )

    # --------------------------------------------------------
    # Formatting
    # --------------------------------------------------------

    for c in range(8):

        axes[r, c].set_xticks([])
        axes[r, c].set_yticks([])

        for spine in axes[r, c].spines.values():
            spine.set_visible(False)

        if r == 0:
            axes[r, c].set_title(
                column_titles[c],
                fontsize=10,
                fontweight="bold",
                pad=7
            )

    # --------------------------------------------------------
    # Row labels
    # --------------------------------------------------------

    case_name = row["case"]

    if case_name == "CAMUF advantage":
        display_name = "(a) CAMUF advantage"

    elif case_name == "Typical":
        display_name = "(b) Representative"

    else:
        display_name = "(c) CAMUF limitation"

    label = (
        f"{display_name}\n"
        f"Dice {row['segmentation_dice']:.3f}\n"
        f"DE AP {row['de_auprc']:.3f}\n"
        f"CAMUF AP {row['camuf_auprc']:.3f}"
    )

    axes[r, 0].set_ylabel(
        label,
        rotation=0,
        fontsize=9,
        ha="right",
        va="center",
        labelpad=42
    )


# ============================================================
# COLORBARS
# ============================================================

raw_norm = Normalize(
    vmin=0,
    vmax=RAW_VMAX
)

raw_sm = ScalarMappable(
    norm=raw_norm,
    cmap="inferno"
)
raw_sm.set_array([])

# Colorbar underneath MC/TTA/DE
raw_cax = fig.add_axes(
    [0.565, 0.055, 0.22, 0.018]
)

raw_cb = fig.colorbar(
    raw_sm,
    cax=raw_cax,
    orientation="horizontal"
)

raw_cb.set_label(
    "Raw uncertainty (shared MC/TTA/DE scale)",
    fontsize=9
)

raw_cb.ax.tick_params(
    labelsize=8
)


camuf_norm = Normalize(
    vmin=0,
    vmax=1
)

camuf_sm = ScalarMappable(
    norm=camuf_norm,
    cmap="inferno"
)
camuf_sm.set_array([])

# Separate CAMUF probability colorbar
camuf_cax = fig.add_axes(
    [0.815, 0.055, 0.095, 0.018]
)

camuf_cb = fig.colorbar(
    camuf_sm,
    cax=camuf_cax,
    orientation="horizontal"
)

camuf_cb.set_label(
    "CAMUF error probability",
    fontsize=9
)

camuf_cb.ax.tick_params(
    labelsize=8
)


# ============================================================
# EXPLANATORY NOTE
# ============================================================

fig.text(
    0.12,
    0.025,
    "Cyan contours indicate true Deep Ensemble segmentation-error pixels.",
    fontsize=8.5
)


# ============================================================
# SAVE
# ============================================================

fig.savefig(
    OUT_PNG,
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    OUT_PDF,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)

print("\nSaved:")
print(OUT_PNG)
print(OUT_PDF)
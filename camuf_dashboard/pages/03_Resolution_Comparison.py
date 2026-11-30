
from pathlib import Path
import json

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
import streamlit as st

from utils.config import PROJECT_ROOT, IMAGE_DIR
from utils.theme import data_unavailable, page_header


# ============================================================
# PAGE CONFIGURATION
# ============================================================



page_header(
    "CAMUF Resolution Comparison",
    "Compare the same BraTS MRI slices and CAMUF segmentation-error probabilities "
    "at 128 × 128 and 240 × 240 resolution.",
    eyebrow="Case explorer",
)


# ============================================================
# PATHS
# ============================================================

CACHE_128 = (
    PROJECT_ROOT / "results/camuf_test_cache"
)

CACHE_240 = (
    PROJECT_ROOT
    / "resolution_240_experiment"
    / "results/camuf_test_cache_240"
)

IMAGE_128 = IMAGE_DIR

IMAGE_240 = (
    PROJECT_ROOT
    / "resolution_240_experiment/data/images"
)

SUMMARY_128 = (
    PROJECT_ROOT
    / "results/final_results"
    / "camuf_mlp_final_test_summary.json"
)

SUMMARY_240 = (
    PROJECT_ROOT
    / "resolution_240_experiment"
    / "results/evaluation"
    / "camuf_mlp_240_final_test_summary.json"
)


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data(show_spinner=False)
def discover_matching_predictions():

    files_128 = {
        p.name for p in CACHE_128.glob("*.npz")
    }

    files_240 = {
        p.name for p in CACHE_240.glob("*.npz")
    }

    common = sorted(files_128 & files_240)

    patients = {}

    for filename in common:

        if "_slice_" not in filename:
            continue

        patient_id = filename.split("_slice_")[0]

        patients.setdefault(
            patient_id, []
        ).append(filename)

    return dict(sorted(patients.items()))


@st.cache_data(show_spinner=False, max_entries=20)
def load_npz(path):

    with np.load(path, allow_pickle=False) as data:

        return {
            key: data[key].copy()
            for key in data.files
        }


@st.cache_data(show_spinner=False, max_entries=20)
def load_mri(path):
    return np.load(path)


@st.cache_data(show_spinner=False)
def load_summary(path):

    if not path.exists():
        return None

    with open(path, "r") as f:
        return json.load(f)


def get_channel(image, index):

    if image.ndim != 3:
        raise ValueError(
            f"Expected 3D multimodal MRI, got {image.shape}"
        )

    if image.shape[0] == 4:
        return image[index]

    if image.shape[-1] == 4:
        return image[..., index]

    raise ValueError(
        f"Cannot identify channel axis: {image.shape}"
    )


def dice_score(prediction, ground_truth):

    prediction = np.asarray(prediction) > 0
    ground_truth = np.asarray(ground_truth) > 0

    intersection = np.logical_and(
        prediction,
        ground_truth,
    ).sum()

    denominator = (
        prediction.sum()
        + ground_truth.sum()
    )

    if denominator == 0:
        return 1.0

    return float(
        2.0 * intersection / denominator
    )


def display_mri(image):

    image = np.asarray(image, dtype=np.float32)

    finite = image[np.isfinite(image)]

    if finite.size == 0:
        return np.zeros_like(image)

    low, high = np.percentile(
        finite,
        [1, 99],
    )

    if high <= low:
        return np.zeros_like(image)

    return np.clip(
        (image - low) / (high - low),
        0,
        1,
    )


def shared_heatmap_limit(map_128, map_240, percentile):

    values = np.concatenate([
        np.asarray(map_128).ravel(),
        np.asarray(map_240).ravel(),
    ])

    values = values[np.isfinite(values)]

    if values.size == 0:
        return 1.0

    positive = values[values > 0]

    if positive.size == 0:
        return 1.0

    upper = float(
        np.percentile(positive, percentile)
    )

    return max(
        min(upper, 1.0),
        1e-6,
    )


def plot_mri(ax, image, title):

    ax.imshow(
        display_mri(image),
        cmap="gray",
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )

    ax.set_title(title, fontsize=12)
    ax.axis("off")


def plot_camuf(ax, probability, title, vmax):

    im = ax.imshow(
        probability,
        cmap="inferno",
        vmin=0,
        vmax=vmax,
        interpolation="nearest",
    )

    ax.set_title(title, fontsize=12)
    ax.axis("off")

    return im


def plot_error_overlay(ax, image, error, title):

    ax.imshow(
        display_mri(image),
        cmap="gray",
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )

    masked_error = np.ma.masked_where(
        np.asarray(error) == 0,
        np.asarray(error, dtype=float),
    )

    ax.imshow(
        masked_error,
        cmap="Reds",
        vmin=0,
        vmax=1,
        alpha=0.85,
        interpolation="nearest",
    )

    ax.set_title(title, fontsize=12)
    ax.axis("off")


def plot_uncertainty_overlay(
    ax,
    image,
    probability,
    title,
    vmax,
):

    ax.imshow(
        display_mri(image),
        cmap="gray",
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )

    probability = np.asarray(
        probability,
        dtype=np.float32,
    )

    # Transparency increases with displayed probability.
    normalized = np.clip(
        probability / max(vmax, 1e-6),
        0,
        1,
    )

    alpha = np.where(
    normalized >= 0.05,
    0.8 * normalized,
    0.0,
)
    ax.imshow(
        probability,
        cmap="inferno",
        vmin=0,
        vmax=vmax,
        alpha=alpha,
        interpolation="nearest",
    )

    ax.set_title(title, fontsize=12)
    ax.axis("off")


# ============================================================
# DISCOVER AVAILABLE SAMPLES
# ============================================================

patients = discover_matching_predictions()

if not patients:

    data_unavailable(
        "Resolution caches are not available on this machine",
        "This page needs CAMUF predictions for the same slices at both resolutions, "
        "plus the MRI images. These files are not stored in git.",
        [
            ("CAMUF test cache, 128 × 128", CACHE_128),
            ("CAMUF test cache, 240 × 240", CACHE_240),
            ("MRI slices, 128 × 128", IMAGE_128),
            ("MRI slices, 240 × 240", IMAGE_240),
        ],
        PROJECT_ROOT,
    )
    st.page_link(
        "pages/05_Results_Overview.py",
        label="Open Results Overview (works without local data)",
        icon=":material/monitoring:",
    )

    st.stop()


# ============================================================
# SAMPLE SELECTION
# ============================================================

st.subheader("Select MRI Sample")

col1, col2, col3 = st.columns(3)

with col1:

    patient = st.selectbox(
        "Patient",
        list(patients.keys()),
    )

with col2:

    filename = st.selectbox(
        "Slice",
        patients[patient],
        format_func=lambda name: (
            name.split("_slice_")[-1]
            .replace(".npz", "")
        ),
        key=f"slice_{patient}",
    )

with col3:

    channel = st.selectbox(
        "MRI channel",
        [0, 1, 2, 3],
        format_func=lambda x: f"Channel {x}",
    )


# ============================================================
# VISUALIZATION SETTINGS
# ============================================================

st.subheader("Visualization Settings")

settings_col1, settings_col2 = st.columns(2)

with settings_col1:

    display_mode = st.radio(
        "CAMUF heatmap scale",
        [
            "Enhanced contrast",
            "Absolute probability (0–1)",
        ],
        horizontal=True,
    )

with settings_col2:

    overlay_enabled = st.checkbox(
        "Show CAMUF overlays on MRI",
        value=True,
    )


# ============================================================
# LOAD SELECTED DATA
# ============================================================

data_128 = load_npz(
    CACHE_128 / filename
)

data_240 = load_npz(
    CACHE_240 / filename
)

source_128 = (
    Path(
        str(data_128["source_filename"].item())
    )
    .with_suffix(".npy")
    .name
)

source_240 = (
    Path(
        str(data_240["source_filename"].item())
    )
    .with_suffix(".npy")
    .name
)

image_128 = load_mri(
    IMAGE_128 / source_128
)

image_240 = load_mri(
    IMAGE_240 / source_240
)

mri_128 = get_channel(
    image_128,
    channel,
)

mri_240 = get_channel(
    image_240,
    channel,
)

camuf_128 = np.asarray(
    data_128["camuf_probability"],
    dtype=np.float32,
)

camuf_240 = np.asarray(
    data_240["camuf_probability"],
    dtype=np.float32,
)

gt_128 = np.asarray(
    data_128["ground_truth"],
)

gt_240 = np.asarray(
    data_240["ground_truth"],
)

pred_128 = np.asarray(
    data_128["reference_prediction"],
)

pred_240 = np.asarray(
    data_240["reference_prediction"],
)

error_128 = np.asarray(
    data_128["error_target"],
)

error_240 = np.asarray(
    data_240["error_target"],
)


# ============================================================
# VALIDATE SELECTED ARRAYS
# ============================================================

for resolution, mri, probability, gt, pred, error in [
    (
        128,
        mri_128,
        camuf_128,
        gt_128,
        pred_128,
        error_128,
    ),
    (
        240,
        mri_240,
        camuf_240,
        gt_240,
        pred_240,
        error_240,
    ),
]:

    expected_shape = (
        resolution,
        resolution,
    )

    for name, array in [
        ("MRI", mri),
        ("CAMUF", probability),
        ("Ground Truth", gt),
        ("Prediction", pred),
        ("Error", error),
    ]:

        if array.shape != expected_shape:

            st.error(
                f"{resolution} × {resolution} "
                f"{name} shape mismatch: {array.shape}"
            )

            st.stop()


# ============================================================
# COLOR SCALE
# ============================================================

if display_mode == "Absolute probability (0–1)":

    heatmap_vmax = 1.0

else:

    heatmap_vmax = shared_heatmap_limit(
        camuf_128,
        camuf_240,
        percentile=99.5,
    )


# ============================================================
# MAIN VISUALIZATION
# ============================================================

st.subheader("MRI and CAMUF Comparison")

if overlay_enabled:

    rows = 4

else:

    rows = 3


fig, axes = plt.subplots(
    rows,
    2,
    figsize=(10, rows * 4.2),
    constrained_layout=True,
)

# Row 1: MRI
plot_mri(
    axes[0, 0],
    mri_128,
    "128 × 128 MRI",
)

plot_mri(
    axes[0, 1],
    mri_240,
    "240 × 240 MRI",
)

# Row 2: CAMUF heatmaps
im = plot_camuf(
    axes[1, 0],
    camuf_128,
    "128 × 128 CAMUF",
    heatmap_vmax,
)

plot_camuf(
    axes[1, 1],
    camuf_240,
    "240 × 240 CAMUF",
    heatmap_vmax,
)

# Row 3: Actual error overlays
plot_error_overlay(
    axes[2, 0],
    mri_128,
    error_128,
    "128 × 128 Actual Errors",
)

plot_error_overlay(
    axes[2, 1],
    mri_240,
    error_240,
    "240 × 240 Actual Errors",
)

# Row 4: Optional uncertainty overlays
if overlay_enabled:

    plot_uncertainty_overlay(
        axes[3, 0],
        mri_128,
        camuf_128,
        "128 × 128 CAMUF Overlay",
        heatmap_vmax,
    )

    plot_uncertainty_overlay(
        axes[3, 1],
        mri_240,
        camuf_240,
        "240 × 240 CAMUF Overlay",
        heatmap_vmax,
    )


fig.colorbar(
    im,
    ax=axes[1, :].tolist(),
    orientation="horizontal",
    fraction=0.035,
    pad=0.025,
    label="CAMUF estimated error probability",
)

st.pyplot(fig)
plt.close(fig)

if display_mode == "Enhanced contrast":

    st.caption(
        f"Enhanced-contrast visualization: both "
        f"heatmaps use the same 0–{heatmap_vmax:.6f} "
        "color range, based on the pooled 99.5th "
        "percentile of positive CAMUF probabilities. "
        "Values above the upper limit are saturated. "
        "Colors are not displayed on the full 0–1 scale."
    )

else:

    st.caption(
        "Absolute-probability visualization: "
        "both heatmaps use the same 0–1 scale. "
        "This is appropriate for direct probability "
        "comparison, although small probabilities "
        "may be difficult to see."
    )

st.caption(
    "Red overlays identify actual segmentation "
    "errors in the Deep Ensemble reference mask. "
    "CAMUF predicts the probability of these errors."
)


# ============================================================
# SELECTED-SLICE STATISTICS
# ============================================================

st.subheader("Selected Slice Statistics")

dice_128 = dice_score(
    pred_128,
    gt_128,
)

dice_240 = dice_score(
    pred_240,
    gt_240,
)

error_count_128 = int(
    np.count_nonzero(error_128)
)

error_count_240 = int(
    np.count_nonzero(error_240)
)

slice_stats = pd.DataFrame(
    {
        "Metric": [
            "Deep Ensemble Dice",
            "Actual Error Pixels",
            "Error Pixel Fraction",
            "Mean CAMUF Probability",
            "Maximum CAMUF Probability",
        ],
        "128 × 128": [
            f"{dice_128:.4f}",
            f"{error_count_128:,}",
            f"{np.mean(error_128 > 0):.4%}",
            f"{np.mean(camuf_128):.6f}",
            f"{np.max(camuf_128):.6f}",
        ],
        "240 × 240": [
            f"{dice_240:.4f}",
            f"{error_count_240:,}",
            f"{np.mean(error_240 > 0):.4%}",
            f"{np.mean(camuf_240):.6f}",
            f"{np.max(camuf_240):.6f}",
        ],
    }
)

st.dataframe(
    slice_stats,
    hide_index=True,
    width="stretch",
)

st.caption(
    "Selected-slice statistics are descriptive. "
    "Raw error-pixel counts are not directly comparable "
    "because the images have different numbers of pixels."
)


# ============================================================
# OPTIONAL GROUND TRUTH AND SEGMENTATION
# ============================================================

with st.expander(
    "Show Ground Truth and Deep Ensemble Segmentation"
):

    fig2, axes2 = plt.subplots(
        2,
        2,
        figsize=(9, 9),
        constrained_layout=True,
    )

    panels = [
        (gt_128, "128 × 128 Ground Truth"),
        (gt_240, "240 × 240 Ground Truth"),
        (pred_128, "128 × 128 DE Segmentation"),
        (pred_240, "240 × 240 DE Segmentation"),
    ]

    for ax, (array, title) in zip(
        axes2.flat,
        panels,
    ):

        ax.imshow(
            array,
            cmap="gray",
            vmin=0,
            vmax=1,
            interpolation="nearest",
        )

        ax.set_title(title)
        ax.axis("off")

    st.pyplot(fig2)
    plt.close(fig2)


# ============================================================
# QUANTITATIVE COMPARISON
# ============================================================

st.subheader("Quantitative CAMUF Comparison")

summary_128 = load_summary(SUMMARY_128)
summary_240 = load_summary(SUMMARY_240)

# Frozen 128 results from the controlled Adult test.
# These values are used if the summary file is unavailable.
fallback_128 = {
    "auroc": 0.98152506,
    "weighted_auprc": 0.32513532,
    "test_slice_count": 16434,
    "total_test_pixels": 269254656,
}

if summary_128 is None:
    summary_128 = fallback_128


def formatted_metric(summary, key, digits=6):

    if summary is None:
        return "N/A"

    value = summary.get(key)

    if value is None:
        return "N/A"

    if isinstance(value, (int, float)):
        if digits == 0:
            return f"{int(value):,}"
        return f"{value:.{digits}f}"

    return str(value)


comparison = pd.DataFrame(
    {
        "Metric": [
            "AUROC ↑",
            "AUPRC ↑",
            "Brier Score ↓",
            "ECE ↓",
            "Test Slices",
            "Test Pixels",
        ],
        "128 × 128": [
            formatted_metric(summary_128, "auroc"),
            formatted_metric(
                summary_128,
                "weighted_auprc",
            ),
            formatted_metric(
                summary_128,
                "brier_score",
            ),
            formatted_metric(
                summary_128,
                "ece",
            ),
            formatted_metric(
                summary_128,
                "test_slice_count",
                0,
            ),
            formatted_metric(
                summary_128,
                "total_test_pixels",
                0,
            ),
        ],
        "240 × 240": [
            formatted_metric(summary_240, "auroc"),
            formatted_metric(
                summary_240,
                "weighted_auprc",
            ),
            formatted_metric(
                summary_240,
                "brier_score",
            ),
            formatted_metric(
                summary_240,
                "ece",
            ),
            formatted_metric(
                summary_240,
                "test_slice_count",
                0,
            ),
            formatted_metric(
                summary_240,
                "total_test_pixels",
                0,
            ),
        ],
    }
)

st.dataframe(
    comparison,
    hide_index=True,
    width="stretch",
)


# ============================================================
# RESEARCH INTERPRETATION
# ============================================================

st.subheader("Research Interpretation")

st.markdown(
    """
    **AUROC:** CAMUF achieved higher error-detection
    AUROC at 240 × 240 than at 128 × 128.

    **AUPRC:** CAMUF achieved slightly higher AUPRC
    at 128 × 128. Since segmentation errors are rare,
    AUPRC is especially important for assessing how
    effectively high-risk pixels are identified.

    **Spatial detail:** The 240 × 240 representation
    retains more spatial detail than the resized
    128 × 128 representation.

    **Visual comparison:** CAMUF heatmaps can be
    examined alongside the actual segmentation
    errors to assess whether high uncertainty
    corresponds to incorrect predictions.

    **Experimental limitation:** These are separately
    trained resolution experiments. The observed
    differences should not be attributed solely
    to image resolution without controlling
    other experimental factors.
    """
)

with st.expander("Evaluation Notes"):

    st.markdown(
        """
        - CAMUF predicts pixelwise segmentation-error
          probabilities, not a new segmentation mask.
        - Both experiments use Deep Ensemble reference
          predictions to define segmentation errors.
        - AUROC and AUPRC are test-set error-detection
          metrics, not segmentation Dice scores.
        - Enhanced contrast affects only visualization,
          not the saved CAMUF predictions.
        - Different resolutions have different total
          pixel counts and error prevalence.
        """
    )

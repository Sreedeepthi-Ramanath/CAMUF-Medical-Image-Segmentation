
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from utils.config import (
    IMAGE_DIR,
    MC_DROPOUT_CACHE_DIR,
    TTA_CACHE_DIR,
    DEEP_ENSEMBLE_CACHE_DIR,
    CAMUF_TEST_CACHE_DIR,
    PROJECT_ROOT,
)

from utils.uncertainty_loader import (
    discover_common_cache_files,
    load_npz_dictionary,
    robust_display_limit,
)
from utils.theme import data_unavailable, page_header


# ============================================================
# PAGE CONFIGURATION
# ============================================================



page_header(
    "Uncertainty Comparison",
    "Compare brain tumor segmentation and pixel-level uncertainty estimates from "
    "MC Dropout, Enhanced TTA, Deep Ensemble and CAMUF on the same test slice.",
    eyebrow="Case explorer",
)


# ============================================================
# CONSTANTS
# ============================================================

CAMUF_THRESHOLD = 0.2680234113712375

CACHE_DIRS = {
    "MC Dropout": MC_DROPOUT_CACHE_DIR,
    "Enhanced TTA": TTA_CACHE_DIR,
    "Deep Ensemble": DEEP_ENSEMBLE_CACHE_DIR,
    "CAMUF": CAMUF_TEST_CACHE_DIR,
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

@st.cache_data(show_spinner=False)
def find_informative_slice(patient_id, filenames):
    """
    Recommend the slice with the largest number of
    reference segmentation-error pixels for a patient.

    Used only for selecting a demonstration slice.
    """
    best_filename = filenames[0]
    max_errors = -1

    for filename in filenames:
        path = CAMUF_TEST_CACHE_DIR / filename

        with np.load(path, allow_pickle=False) as data:
            error_count = int(
                np.count_nonzero(data["error_target"])
            )

        if error_count > max_errors:
            max_errors = error_count
            best_filename = filename

    return best_filename


def calculate_dice(prediction, target):
    """
    Calculate binary segmentation Dice for one slice.

    If both masks are empty, Dice is defined as 1.
    """
    prediction = np.asarray(prediction).astype(bool)
    target = np.asarray(target).astype(bool)

    intersection = np.logical_and(
        prediction,
        target,
    ).sum()

    denominator = prediction.sum() + target.sum()

    if denominator == 0:
        return 1.0

    return float(
        2.0 * intersection / denominator
    )


@st.cache_data(show_spinner=False)
def load_mri(source_filename, modality_index):
    """
    Load the four-channel processed MRI.

    Expected image shape: (4, H, W).
    Also supports (H, W, 4).
    """
    source_filename = str(
        np.asarray(source_filename).item()
    )

    image_filename = (
        Path(source_filename)
        .with_suffix(".npy")
        .name
    )

    image_path = IMAGE_DIR / image_filename

    if not image_path.exists():
        return None, str(image_path)

    image = np.load(image_path)

    if image.ndim != 3:
        raise ValueError(
            f"Unexpected MRI shape: {image.shape}"
        )

    if image.shape[0] == 4:
        selected_image = image[modality_index]

    elif image.shape[-1] == 4:
        selected_image = image[..., modality_index]

    else:
        raise ValueError(
            f"Cannot identify MRI modality axis: {image.shape}"
        )

    return np.squeeze(selected_image), str(image_path)


def display_image(
    ax,
    image,
    title,
    cmap="gray",
    vmin=None,
    vmax=None,
):
    ax.imshow(
        image,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )

    ax.set_title(
        title,
        fontsize=11,
        fontweight="bold",
    )

    ax.axis("off")


def draw_uncertainty(
    ax,
    uncertainty,
    title,
    is_camuf=False,
    background_mri=None,
    show_overlay=False,
):
    """
    Display uncertainty alone or over the MRI.

    Baseline uncertainty:
        99.5th-percentile display normalization.

    CAMUF:
        Fixed 0-1 probability scale.

    Display normalization never modifies saved values.
    """
    uncertainty = np.asarray(
        uncertainty,
        dtype=np.float32,
    )

    if is_camuf:
        vmax = 1.0
    else:
        vmax = robust_display_limit(
            uncertainty,
            percentile=99.5,
        )

    if show_overlay and background_mri is not None:
        ax.imshow(
            background_mri,
            cmap="gray",
            interpolation="nearest",
        )

        normalized = np.clip(
            uncertainty / max(vmax, 1e-12),
            0.0,
            1.0,
        )

        alpha = 0.75 * normalized

        ax.imshow(
            uncertainty,
            cmap="inferno",
            vmin=0,
            vmax=vmax,
            alpha=alpha,
            interpolation="nearest",
        )

    else:
        ax.imshow(
            uncertainty,
            cmap="inferno",
            vmin=0,
            vmax=vmax,
            interpolation="nearest",
        )

    ax.set_title(
        title,
        fontsize=11,
        fontweight="bold",
    )

    ax.axis("off")


# ============================================================
# 1. DISCOVER ALIGNED CACHE FILES
# ============================================================

patient_files = discover_common_cache_files(
    CACHE_DIRS
)

if not patient_files:
    data_unavailable(
        "Uncertainty caches are not available on this machine",
        "This page needs the cached predictions of all four methods for the same test "
        "slices, plus the preprocessed MRI images. None of these are stored in git.",
        [*CACHE_DIRS.items(), ("Processed MRI slices", IMAGE_DIR)],
        PROJECT_ROOT,
    )
    st.page_link(
        "pages/05_Results_Overview.py",
        label="Open Results Overview (works without local data)",
        icon=":material/monitoring:",
    )
    st.stop()


# ============================================================
# 2. PATIENT, SLICE AND MODALITY SELECTION
# ============================================================

st.subheader("Select MRI Data")

col1, col2, col3 = st.columns(3)

with col1:
    patient_id = st.selectbox(
        "BraTS patient",
        options=list(patient_files.keys()),
    )

available_files = patient_files[patient_id]

recommended_filename = find_informative_slice(
    patient_id,
    tuple(available_files),
)

with col2:
    selected_filename = st.selectbox(
        "MRI slice",
        options=available_files,
        index=available_files.index(
            recommended_filename
        ),
        format_func=lambda filename: (
            filename.split("_slice_")[-1]
            .replace(".npz", "")
        ),
        key=f"slice_{patient_id}",
    )

with col3:
    modality_index = st.selectbox(
        "MRI modality",
        options=[0, 1, 2, 3],
        format_func=lambda index: f"Channel {index}",
    )

st.caption(
    "The default slice has the most reference segmentation "
    "errors for the selected patient. Other slices can be "
    "selected manually. MRI channels are numbered until "
    "their modality order is confirmed."
)


# ============================================================
# 3. LOAD CACHED RESULTS
# ============================================================

mc_data = load_npz_dictionary(
    MC_DROPOUT_CACHE_DIR / selected_filename
)

tta_data = load_npz_dictionary(
    TTA_CACHE_DIR / selected_filename
)

de_data = load_npz_dictionary(
    DEEP_ENSEMBLE_CACHE_DIR / selected_filename
)

camuf_data = load_npz_dictionary(
    CAMUF_TEST_CACHE_DIR / selected_filename
)


# ============================================================
# 4. EXTRACT SEGMENTATION AND UNCERTAINTY
# ============================================================

ground_truth = np.squeeze(
    camuf_data["ground_truth"]
).astype(bool)

reference_prediction = np.squeeze(
    camuf_data["reference_prediction"]
).astype(bool)

mc_uncertainty = np.squeeze(
    mc_data["uncertainty"]
)

tta_uncertainty = np.squeeze(
    tta_data["uncertainty"]
)

de_uncertainty = np.squeeze(
    de_data["uncertainty"]
)

camuf_probability = np.squeeze(
    camuf_data["camuf_probability"]
)

# Each baseline provides a mean segmentation probability.
# Thresholding at 0.5 gives the method's binary segmentation.

mc_prediction = (
    np.squeeze(mc_data["mean_prediction"]) >= 0.5
)

tta_prediction = (
    np.squeeze(tta_data["mean_prediction"]) >= 0.5
)

de_prediction = (
    np.squeeze(de_data["mean_prediction"]) >= 0.5
)

# CAMUF's reference segmentation is Deep Ensemble.

if not np.array_equal(
    de_prediction,
    reference_prediction,
):
    st.error(
        "Deep Ensemble segmentation does not match "
        "the cached CAMUF reference prediction."
    )
    st.stop()

actual_error = (
    reference_prediction != ground_truth
)

cached_error_target = np.squeeze(
    camuf_data["error_target"]
).astype(bool)

if not np.array_equal(
    actual_error,
    cached_error_target,
):
    st.error(
        "CAMUF error target does not match the "
        "Deep Ensemble reference segmentation error."
    )
    st.stop()

# Verify spatial alignment.

expected_shape = ground_truth.shape

arrays_to_check = {
    "MC prediction": mc_prediction,
    "TTA prediction": tta_prediction,
    "Deep Ensemble prediction": de_prediction,
    "MC uncertainty": mc_uncertainty,
    "TTA uncertainty": tta_uncertainty,
    "Deep Ensemble uncertainty": de_uncertainty,
    "CAMUF probability": camuf_probability,
}

for name, array in arrays_to_check.items():
    if array.shape != expected_shape:
        st.error(
            f"{name} shape {array.shape} does not match "
            f"ground truth shape {expected_shape}."
        )
        st.stop()


# ============================================================
# 5. LOAD MRI
# ============================================================

source_filename = camuf_data.get(
    "source_filename",
    selected_filename,
)

input_mri, image_path = load_mri(
    source_filename,
    modality_index,
)

if input_mri is None:
    st.warning(
        f"MRI image not found: {Path(image_path).name}"
    )

elif input_mri.shape != expected_shape:
    st.error(
        f"MRI shape {input_mri.shape} does not match "
        f"ground truth shape {expected_shape}."
    )
    st.stop()


# ============================================================
# 6. SEGMENTATION DICE
# ============================================================

mc_dice = calculate_dice(
    mc_prediction,
    ground_truth,
)

tta_dice = calculate_dice(
    tta_prediction,
    ground_truth,
)

de_dice = calculate_dice(
    de_prediction,
    ground_truth,
)


# ============================================================
# 7. VISUALIZATION
# ============================================================

st.subheader("Segmentation and Uncertainty Maps")

show_overlay = st.checkbox(
    "Show uncertainty heatmaps over MRI",
    value=False,
    disabled=input_mri is None,
)

fig, axes = plt.subplots(
    2,
    4,
    figsize=(17, 8),
    constrained_layout=True,
)

if input_mri is not None:
    display_image(
        axes[0, 0],
        input_mri,
        "Input MRI",
    )
else:
    axes[0, 0].text(
        0.5,
        0.5,
        "MRI unavailable",
        ha="center",
        va="center",
    )
    axes[0, 0].axis("off")

display_image(
    axes[0, 1],
    ground_truth,
    "Ground Truth",
)

display_image(
    axes[0, 2],
    reference_prediction,
    "Deep Ensemble Prediction",
)

display_image(
    axes[0, 3],
    actual_error,
    "Actual Segmentation Error",
)

uncertainty_maps = [
    ("MC Dropout", mc_uncertainty),
    ("Enhanced TTA", tta_uncertainty),
    ("Deep Ensemble", de_uncertainty),
    ("CAMUF", camuf_probability),
]

for ax, (name, uncertainty) in zip(
    axes[1],
    uncertainty_maps,
):
    draw_uncertainty(
        ax=ax,
        uncertainty=uncertainty,
        title=name,
        is_camuf=(name == "CAMUF"),
        background_mri=input_mri,
        show_overlay=show_overlay,
    )

st.pyplot(fig)
plt.close(fig)

st.caption(
    "The Deep Ensemble segmentation defines the common "
    "pixel-level error target. Baseline uncertainty maps "
    "use method-specific percentile-based display scales; "
    "CAMUF uses a fixed 0–1 probability scale. "
    "When overlays are enabled, opacity is based on these "
    "display scales. Colors should not be interpreted as "
    "numerically equivalent across methods."
)


# ============================================================
# 8. DATASET-LEVEL EVALUATION RESULTS
# ============================================================

st.subheader("Controlled Evaluation Results")

metrics_df = pd.DataFrame({
    "Method": [
        "MC Dropout",
        "Enhanced TTA",
        "Deep Ensemble",
        "CAMUF",
    ],
    "AUROC ↑": [
        0.98996532,
        0.98923065,
        0.99133341,
        0.98152506,
    ],
    "AUPRC ↑": [
        0.28791755,
        0.18800637,
        0.30981070,
        0.32513532,
    ],
    "UCM ↓": [
        0.1889,
        0.2468,
        0.2569,
        0.0389,
    ],
    "U-E ↑": [
        0.394589,
        0.332488,
        0.409663,
        0.404513,
    ],
})

st.dataframe(
    metrics_df,
    hide_index=True,
    width="stretch",
    column_config={
        "AUROC ↑": st.column_config.NumberColumn(
            "AUROC ↑",
            format="%.4f",
        ),
        "AUPRC ↑": st.column_config.NumberColumn(
            "AUPRC ↑",
            format="%.4f",
        ),
        "UCM ↓": st.column_config.NumberColumn(
            "UCM ↓",
            format="%.4f",
        ),
        "U-E ↑": st.column_config.NumberColumn(
            "U-E ↑",
            format="%.4f",
        ),
    },
)

st.caption(
    "Dataset-level controlled results from Adult BraTS 2023: "
    "16,434 test slices and 269,254,656 pixels. "
    "All methods were evaluated against the same "
    "Deep Ensemble reference segmentation-error target. "
    "AUROC and AUPRC use the frozen high-resolution "
    "log-histogram evaluation."
)

st.info(
    "CAMUF achieved the highest AUPRC (0.3251) and "
    "lowest UCM (0.0389). Deep Ensemble achieved the "
    "highest AUROC (0.9913) and slightly higher "
    "U-E (0.4097 versus 0.4045)."
)


# ============================================================
# 9. SELECTED-SLICE DICE COMPARISON
# ============================================================

st.subheader("Selected-Slice Segmentation Dice")

dice_df = pd.DataFrame({
    "Method": [
        "MC Dropout",
        "Enhanced TTA",
        "Deep Ensemble",
        "CAMUF",
    ],
    "Dice": [
        f"{mc_dice:.4f}",
        f"{tta_dice:.4f}",
        f"{de_dice:.4f}",
        "N/A",
    ],
})

st.dataframe(
    dice_df,
    hide_index=True,
    width="stretch",
)

st.caption(
    "Dice is calculated for the selected MRI slice using "
    "each baseline method's mean segmentation probability "
    "thresholded at 0.5. An empty prediction and empty "
    "ground truth are assigned Dice = 1. "
    "CAMUF does not produce an independent segmentation."
)


# ============================================================
# 10. SELECTED-SLICE INFORMATION
# ============================================================

st.subheader("Selected Slice Information")

total_pixels = int(ground_truth.size)
error_pixels = int(actual_error.sum())

info_cols = st.columns(3)

info_cols[0].metric(
    "Deep Ensemble Dice",
    f"{de_dice:.4f}",
)

info_cols[1].metric(
    "Error pixels",
    f"{error_pixels:,}",
)

info_cols[2].metric(
    "Error prevalence",
    f"{100 * error_pixels / total_pixels:.3f}%",
)

st.caption(
    f"Patient: {patient_id} | "
    f"Slice: {selected_filename.split('_slice_')[-1].replace('.npz', '')}"
)


# ============================================================
# 11. CAMUF SELECTIVE REVIEW (COLLAPSIBLE)
# ============================================================

with st.expander(
    "CAMUF Selective Review — How errors are identified",
    expanded=False,
):

    st.write(
        "CAMUF predicts pixel-level segmentation-error "
        "probabilities. The frozen validation-selected "
        "threshold identifies pixels prioritized for review."
    )

    flagged_pixels = (
        camuf_probability >= CAMUF_THRESHOLD
    )

    true_positive_flags = np.logical_and(
        flagged_pixels,
        actual_error,
    )

    false_positive_flags = np.logical_and(
        flagged_pixels,
        ~actual_error,
    )

    missed_errors = np.logical_and(
        ~flagged_pixels,
        actual_error,
    )

    fig_review, review_axes = plt.subplots(
        1,
        4,
        figsize=(16, 4),
        constrained_layout=True,
    )

    review_maps = [
        ("Actual Errors", actual_error),
        ("CAMUF Flagged Pixels", flagged_pixels),
        ("Correctly Flagged", true_positive_flags),
        ("Missed Errors", missed_errors),
    ]

    for ax, (title, mask) in zip(
        review_axes,
        review_maps,
    ):
        display_image(
            ax,
            mask,
            title,
        )

    st.pyplot(fig_review)
    plt.close(fig_review)

    tp = int(true_positive_flags.sum())
    fp = int(false_positive_flags.sum())
    fn = int(missed_errors.sum())

    flagged_count = int(flagged_pixels.sum())

    precision = (
        tp / (tp + fp)
        if tp + fp > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0
        else 0.0
    )

    review_cols = st.columns(4)

    review_cols[0].metric(
        "Flagged pixels",
        f"{flagged_count:,}",
    )

    review_cols[1].metric(
        "Correctly flagged",
        f"{tp:,}",
    )

    review_cols[2].metric(
        "Precision",
        f"{precision:.3f}",
    )

    review_cols[3].metric(
        "Recall",
        f"{recall:.3f}",
    )

    st.caption(
        f"Frozen CAMUF threshold: {CAMUF_THRESHOLD:.4f}. "
        "Precision and recall are calculated for the "
        "selected slice only. This demonstrates research-level "
        "review prioritization, not clinical validation "
        "or automatic segmentation correction."
    )


# ============================================================
# 12. DATASET INFORMATION
# ============================================================

with st.expander("Dataset and Evaluation Information"):

    st.markdown(
        """
        **Dataset:** Adult BraTS 2023

        **Input:** Four MRI modalities — T1, T1ce, T2, FLAIR

        **Resolution:** 128 × 128

        **Segmentation target:** Binary tumor mask

        **Reference segmentation:** Deep Ensemble mean
        segmentation probability thresholded at 0.5

        **Test set:** 16,434 slices

        **Total evaluated pixels:** 269,254,656

        **Segmentation-error prevalence:** 0.3123%

        **Baseline uncertainty methods:**
        MC Dropout, Enhanced TTA, Deep Ensemble

        **CAMUF:** Calibrated Adaptive Multi-source
        Uncertainty Fusion

        **CAMUF output:** Pixel-level probability of
        reference segmentation error

        **Evaluation:** Frozen controlled error-detection
        metrics on the same reference target
        """
    )

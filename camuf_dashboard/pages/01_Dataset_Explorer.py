from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from utils.config import IMAGE_DIR, MASK_DIR, PROJECT_ROOT
from utils.data_loader import (
    discover_patient_slices,
    load_mask,
    load_multimodal_slice,
    normalize_for_display,
    parse_slice_filename,
)
from utils.theme import data_unavailable, page_header





# =========================================================
# Constants
# =========================================================

MODALITY_NAMES = [
    "FLAIR",
    "T1",
    "T1ce",
    "T2",
]

MODALITY_DESCRIPTIONS = {
    "FLAIR": (
        "Suppresses normal fluid signal and makes edema and "
        "many tumor-associated abnormalities more visible."
    ),
    "T1": (
        "Provides detailed anatomical structure and tissue contrast."
    ),
    "T1ce": (
        "Contrast-enhanced T1 image highlighting regions with "
        "blood-brain-barrier disruption and enhancing tumor."
    ),
    "T2": (
        "Fluid-sensitive sequence useful for visualizing edema, "
        "lesions, and surrounding tissue changes."
    ),
}

MODALITY_SHORT_LABELS = {
    "FLAIR": "Edema-sensitive",
    "T1": "Anatomical structure",
    "T1ce": "Enhancing tumor",
    "T2": "Fluid-sensitive",
}


# =========================================================
# Plotting helpers
# =========================================================

def render_image(
    image: np.ndarray,
    title: str,
    *,
    cmap: str = "gray",
    vmin: float | None = None,
    vmax: float | None = None,
    contour: np.ndarray | None = None,
    overlay: np.ndarray | None = None,
    overlay_alpha: float = 0.45,
    figsize: tuple[float, float] = (4.2, 4.2),
) -> None:
    """Render one MRI or mask image consistently."""

    fig, ax = plt.subplots(figsize=figsize)

    ax.imshow(
        image,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )

    if overlay is not None and np.any(overlay):
        masked_overlay = np.ma.masked_where(
            overlay == 0,
            overlay,
        )

        ax.imshow(
            masked_overlay,
            cmap="autumn",
            alpha=overlay_alpha,
            vmin=0,
            vmax=1,
        )

    if contour is not None and np.any(contour):
        ax.contour(
            contour,
            levels=[0.5],
            linewidths=1.6,
        )

    ax.set_title(
        title,
        fontsize=12,
        pad=10,
    )

    ax.axis("off")

    fig.tight_layout()

    st.pyplot(
        fig,
        clear_figure=True,
        width="stretch",
    )


def get_mask_path(image_name: str):
    """Return the mask path matching a processed MRI filename."""

    return MASK_DIR / image_name


def slice_contains_tumor(image_path) -> bool:
    """Check whether the corresponding mask contains tumor pixels."""

    mask_path = get_mask_path(image_path.name)

    if not mask_path.exists():
        return False

    try:
        mask = load_mask(mask_path)
    except (ValueError, OSError):
        return False

    return bool(np.any(mask > 0))


# =========================================================
# Header
# =========================================================

page_header(
    "BraTS Multimodal Dataset Explorer",
    "Explore the multimodal MRI slices used for brain-tumor segmentation. Each processed "
    "slice contains four aligned MRI modalities (FLAIR, T1, contrast-enhanced T1 and T2) "
    "together with the corresponding ground-truth tumor annotation.",
    eyebrow="Case explorer",
)


# =========================================================
# Validate dataset
# =========================================================

DATA_REQUIREMENTS = [
    ("Processed MRI slices", IMAGE_DIR),
    ("Tumor masks", MASK_DIR),
]

if not IMAGE_DIR.exists():
    data_unavailable(
        "Processed MRI slices are not available on this machine",
        "This page displays the preprocessed BraTS slices, which are not stored in git.",
        DATA_REQUIREMENTS,
        PROJECT_ROOT,
    )
    st.page_link(
        "pages/05_Results_Overview.py",
        label="Open Results Overview (works without local data)",
        icon=":material/monitoring:",
    )
    st.stop()

patient_slices = discover_patient_slices(IMAGE_DIR)

if not patient_slices:
    data_unavailable(
        "No processed MRI slices were found",
        "The MRI folder exists but contains no <patient>_slice_<idx>.npy files.",
        DATA_REQUIREMENTS,
        PROJECT_ROOT,
    )
    st.stop()


# =========================================================
# Sidebar controls
# =========================================================

st.sidebar.header("Dataset Controls")

patient_ids = list(patient_slices.keys())

selected_patient = st.sidebar.selectbox(
    "Patient",
    patient_ids,
    help="Select a BraTS patient from the processed dataset.",
)

all_patient_paths = patient_slices[selected_patient]

tumor_only = st.sidebar.checkbox(
    "Show tumor-containing slices only",
    value=True,
    help=(
        "When enabled, slices without any annotated tumor pixels "
        "are removed from the slice selector."
    ),
)

if tumor_only:
    with st.spinner("Finding tumor-containing slices..."):
        available_paths = [
            path
            for path in all_patient_paths
            if slice_contains_tumor(path)
        ]

    if not available_paths:
        st.sidebar.warning(
            "No tumor-containing slices were found. "
            "Displaying all available slices."
        )
        available_paths = all_patient_paths
else:
    available_paths = all_patient_paths


slice_options = {
    parse_slice_filename(path.name)[1]: path
    for path in available_paths
}

slice_indices = sorted(slice_options.keys())

if not slice_indices:
    st.error(
        f"No valid slices were found for {selected_patient}."
    )
    st.stop()


default_slice_position = len(slice_indices) // 2

selected_slice_index = st.sidebar.select_slider(
    "Slice index",
    options=slice_indices,
    value=slice_indices[default_slice_position],
    help="Move through the available axial MRI slices.",
)

selected_image_path = slice_options[selected_slice_index]
selected_mask_path = get_mask_path(selected_image_path.name)

display_mode = st.sidebar.radio(
    "Viewer mode",
    [
        "All modalities",
        "Focused modality",
    ],
)

selected_modality = st.sidebar.selectbox(
    "Focused MRI modality",
    MODALITY_NAMES,
    disabled=(display_mode != "Focused modality"),
)

show_overlay = st.sidebar.checkbox(
    "Show tumor overlay",
    value=True,
)

overlay_alpha = st.sidebar.slider(
    "Tumor-overlay opacity",
    min_value=0.10,
    max_value=1.00,
    value=0.45,
    step=0.05,
    disabled=not show_overlay,
)


# =========================================================
# Load selected slice
# =========================================================

try:
    image = load_multimodal_slice(selected_image_path)
except (ValueError, OSError) as error:
    st.error(
        f"Could not load MRI slice:\n\n{error}"
    )
    st.stop()

display_modalities = [
    normalize_for_display(image[channel_index])
    for channel_index in range(4)
]

if selected_mask_path.exists():
    try:
        ground_truth = load_mask(selected_mask_path)
    except (ValueError, OSError) as error:
        st.error(
            f"Could not load ground-truth mask:\n\n{error}"
        )
        st.stop()

    tumor_mask = (ground_truth > 0).astype(np.uint8)
else:
    ground_truth = np.zeros(
        image.shape[1:],
        dtype=np.uint8,
    )

    tumor_mask = ground_truth.copy()

    st.warning(
        f"No mask was found for `{selected_image_path.name}`."
    )


# =========================================================
# Slice statistics
# =========================================================

tumor_pixels = int(tumor_mask.sum())
total_pixels = int(tumor_mask.size)

tumor_fraction = (
    tumor_pixels / total_pixels
    if total_pixels > 0
    else 0.0
)

number_of_patient_slices = len(all_patient_paths)
number_of_displayed_slices = len(available_paths)

image_height = int(image.shape[1])
image_width = int(image.shape[2])


st.subheader("Selected Case")

metric_columns = st.columns(6)

metric_columns[0].metric(
    "Patient ID",
    selected_patient,
)

metric_columns[1].metric(
    "Slice",
    selected_slice_index,
)

metric_columns[2].metric(
    "MRI modalities",
    image.shape[0],
)

metric_columns[3].metric(
    "Image size",
    f"{image_height} × {image_width}",
)

metric_columns[4].metric(
    "Tumor pixels",
    f"{tumor_pixels:,}",
)

metric_columns[5].metric(
    "Tumor area",
    f"{100 * tumor_fraction:.2f}%",
)


if tumor_pixels > 0:
    st.success(
        "This slice contains an annotated tumor region."
    )
else:
    st.info(
        "No annotated tumor region is present in this slice."
    )


# =========================================================
# MRI modality viewer
# =========================================================

st.subheader("MRI Modality Viewer")

if display_mode == "All modalities":
    modality_columns = st.columns(4)

    for (
        column,
        modality_name,
        modality_image,
    ) in zip(
        modality_columns,
        MODALITY_NAMES,
        display_modalities,
    ):
        with column:
            render_image(
                modality_image,
                modality_name,
            )

            st.markdown(
                f"**{MODALITY_SHORT_LABELS[modality_name]}**"
            )

            st.caption(
                MODALITY_DESCRIPTIONS[modality_name]
            )

else:
    selected_channel = MODALITY_NAMES.index(
        selected_modality
    )

    focused_left, focused_right = st.columns(
        [1.3, 1]
    )

    with focused_left:
        render_image(
            display_modalities[selected_channel],
            f"{selected_modality} MRI",
            overlay=(
                tumor_mask
                if show_overlay
                else None
            ),
            overlay_alpha=overlay_alpha,
            figsize=(6.0, 6.0),
        )

    with focused_right:
        st.markdown(
            f"### {selected_modality}"
        )

        st.write(
            MODALITY_DESCRIPTIONS[selected_modality]
        )

        st.markdown("#### Current slice")

        st.write(
            {
                "patient": selected_patient,
                "slice": selected_slice_index,
                "tumor_pixels": tumor_pixels,
                "tumor_area_percent": round(
                    100 * tumor_fraction,
                    3,
                ),
                "minimum_intensity": float(
                    image[selected_channel].min()
                ),
                "maximum_intensity": float(
                    image[selected_channel].max()
                ),
                "mean_intensity": float(
                    image[selected_channel].mean()
                ),
            }
        )


# =========================================================
# Tumor annotation and context
# =========================================================

st.subheader("Tumor Annotation and Anatomical Context")

context_columns = st.columns(3)

with context_columns[0]:
    render_image(
        tumor_mask,
        "Ground-Truth Tumor Mask",
        cmap="gray",
        vmin=0,
        vmax=1,
    )

    st.caption(
        "Binary tumor annotation used as the segmentation target."
    )

with context_columns[1]:
    render_image(
        display_modalities[0],
        "FLAIR with Tumor Boundary",
        contour=tumor_mask,
    )

    st.caption(
        "The contour shows the location and shape of the "
        "annotated tumor boundary."
    )

with context_columns[2]:
    render_image(
        display_modalities[0],
        "FLAIR Tumor Overlay",
        overlay=(
            tumor_mask
            if show_overlay
            else None
        ),
        overlay_alpha=overlay_alpha,
    )

    st.caption(
        "The filled overlay shows the tumor region in its "
        "surrounding anatomical context."
    )


# =========================================================
# Patient slice overview
# =========================================================

st.subheader("Patient Slice Overview")

overview_columns = st.columns(4)

overview_columns[0].metric(
    "Total processed slices",
    number_of_patient_slices,
)

overview_columns[1].metric(
    "Currently selectable",
    number_of_displayed_slices,
)

overview_columns[2].metric(
    "Current slice has tumor",
    "Yes" if tumor_pixels > 0 else "No",
)

overview_columns[3].metric(
    "Mask available",
    "Yes" if selected_mask_path.exists() else "No",
)


# =========================================================
# Project pipeline
# =========================================================

st.subheader("How This Slice Is Used in the Project")

pipeline_labels = [
    ("1", "Four MRI modalities"),
    ("2", "U-Net segmentation"),
    ("3", "MC Dropout, TTA and Deep Ensemble"),
    ("4", "Uncertainty calibration"),
    ("5", "CAMUF feature extraction"),
    ("6", "Error-probability prediction"),
    ("7", "Prioritized clinical review"),
]

pipeline_columns = st.columns(len(pipeline_labels))

for column, (number, label) in zip(
    pipeline_columns,
    pipeline_labels,
):
    with column:
        st.markdown(
            f"""
            <div style="
                border: 1px solid #c7c7c7;
                border-radius: 12px;
                padding: 13px 8px;
                min-height: 112px;
                text-align: center;
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
            ">
                <div style="
                    border-radius: 50%;
                    width: 28px;
                    height: 28px;
                    line-height: 28px;
                    background: #e9eef7;
                    font-weight: 700;
                    margin-bottom: 8px;
                ">
                    {number}
                </div>
                <div style="font-weight: 600;">
                    {label}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# =========================================================
# Technical details
# =========================================================

with st.expander("Selected slice technical details"):
    st.write(
        {
            "patient_id": selected_patient,
            "slice_index": selected_slice_index,
            "image_file": selected_image_path.name,
            "mask_file": (
                selected_mask_path.name
                if selected_mask_path.exists()
                else "Missing"
            ),
            "image_shape": tuple(image.shape),
            "image_dtype": str(image.dtype),
            "mask_shape": tuple(tumor_mask.shape),
            "tumor_pixels": tumor_pixels,
            "total_pixels": total_pixels,
            "tumor_fraction": tumor_fraction,
            "all_patient_slices": number_of_patient_slices,
            "currently_displayed_slices": number_of_displayed_slices,
        }
    )


st.caption(
    """
    The processed MRI channel order is FLAIR, T1, T1ce, and T2.
    All modalities and masks are spatially aligned at 128 × 128 pixels.
    """
)

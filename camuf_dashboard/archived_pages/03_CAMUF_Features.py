from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from utils.config import (
    CALIBRATOR_DIR,
    CAMUF_MODEL_DIR,
    CAMUF_TEST_CACHE_DIR,
    DEEP_ENSEMBLE_CACHE_DIR,
    IMAGE_DIR,
    MC_DROPOUT_CACHE_DIR,
    TTA_CACHE_DIR,
)
from utils.data_loader import (
    load_multimodal_slice,
    normalize_for_display,
)
from utils.feature_engineering import (
    FEATURE_DESCRIPTIONS,
    FEATURE_DISPLAY_NAMES,
    FEATURE_GROUPS,
    FEATURE_NAMES,
    build_camuf_feature_maps,
    extract_pixel_feature_vector,
)
from utils.uncertainty_loader import (
    apply_calibrator,
    discover_common_cache_files,
    load_joblib_object,
    load_npz_dictionary,
    parse_cache_filename,
)


st.set_page_config(
    page_title="CAMUF Features",
    page_icon="🔬",
    layout="wide",
)


# =========================================================
# Configuration
# =========================================================

CACHE_DIRECTORIES = {
    "MC Dropout": MC_DROPOUT_CACHE_DIR,
    "TTA": TTA_CACHE_DIR,
    "Deep Ensemble": DEEP_ENSEMBLE_CACHE_DIR,
    "CAMUF-MLP": CAMUF_TEST_CACHE_DIR,
}

CALIBRATOR_PATHS = {
    "MC Dropout": (
        CALIBRATOR_DIR
        / "mc_dropout_calibrator.joblib"
    ),
    "TTA": (
        CALIBRATOR_DIR
        / "tta_calibrator.joblib"
    ),
    "Deep Ensemble": (
        CALIBRATOR_DIR
        / "deep_ensemble_calibrator.joblib"
    ),
}

REFERENCE_THRESHOLD = 0.5
LOCAL_WINDOW_SIZE = 5
DEFAULT_REVIEW_THRESHOLD = 0.268023


# =========================================================
# Plot helpers
# =========================================================

def show_crosshair_image(
    image: np.ndarray,
    title: str,
    row: int,
    column: int,
    *,
    cmap: str = "gray",
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar_label: str | None = None,
) -> None:
    fig, ax = plt.subplots(
        figsize=(4.5, 4.5)
    )

    plotted = ax.imshow(
        image,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )

    ax.axhline(
        row,
        linewidth=1.1,
        alpha=0.85,
    )

    ax.axvline(
        column,
        linewidth=1.1,
        alpha=0.85,
    )

    ax.scatter(
        [column],
        [row],
        s=55,
        marker="o",
        facecolors="none",
        linewidths=1.8,
    )

    ax.set_title(
        title,
        fontsize=11,
    )

    ax.axis("off")

    if colorbar_label is not None:
        colorbar = fig.colorbar(
            plotted,
            ax=ax,
            fraction=0.046,
            pad=0.04,
        )

        colorbar.set_label(
            colorbar_label,
            fontsize=8,
        )

    fig.tight_layout()

    st.pyplot(
        fig,
        clear_figure=True,
        use_container_width=True,
    )


def show_local_crop(
    image: np.ndarray,
    title: str,
    row: int,
    column: int,
    radius: int,
    *,
    cmap: str = "gray",
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    row_start = max(
        row - radius,
        0,
    )

    row_end = min(
        row + radius + 1,
        image.shape[0],
    )

    column_start = max(
        column - radius,
        0,
    )

    column_end = min(
        column + radius + 1,
        image.shape[1],
    )

    crop = image[
        row_start:row_end,
        column_start:column_end,
    ]

    local_row = row - row_start
    local_column = column - column_start

    fig, ax = plt.subplots(
        figsize=(4.4, 4.4)
    )

    ax.imshow(
        crop,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )

    ax.axhline(
        local_row,
        linewidth=1.2,
    )

    ax.axvline(
        local_column,
        linewidth=1.2,
    )

    ax.scatter(
        [local_column],
        [local_row],
        s=80,
        marker="o",
        facecolors="none",
        linewidths=2,
    )

    ax.set_title(title)
    ax.axis("off")

    fig.tight_layout()

    st.pyplot(
        fig,
        clear_figure=True,
        use_container_width=True,
    )


def unwrap_logistic_model(
    loaded_object: Any,
) -> Any | None:
    current_object = loaded_object

    if isinstance(
        current_object,
        dict,
    ):
        if "model" in current_object:
            current_object = (
                current_object["model"]
            )
        elif "classifier" in current_object:
            current_object = (
                current_object["classifier"]
            )

    if hasattr(
        current_object,
        "named_steps",
    ):
        possible_names = [
            "classifier",
            "logisticregression",
            "model",
        ]

        for name in possible_names:
            if name in current_object.named_steps:
                candidate = (
                    current_object
                    .named_steps[name]
                )

                if hasattr(
                    candidate,
                    "coef_",
                ):
                    return candidate

        for candidate in (
            current_object.named_steps.values()
        ):
            if hasattr(
                candidate,
                "coef_",
            ):
                return candidate

    if hasattr(
        current_object,
        "coef_",
    ):
        return current_object

    return None


# =========================================================
# Header
# =========================================================

st.title(
    "🔬 CAMUF Feature Engineering and Pixel Inspector"
)

st.write(
    """
    CAMUF converts multiple uncertainty signals, segmentation
    confidence, spatial context, and MRI information into a
    13-dimensional feature vector for every pixel. The MLP then
    predicts the probability that the Deep Ensemble reference
    segmentation is incorrect.
    """
)

st.info(
    """
    Select a patient, slice, row, and column to inspect exactly
    which values CAMUF receives for that pixel.
    """
)


# =========================================================
# Validate resources
# =========================================================

for name, directory in (
    CACHE_DIRECTORIES.items()
):
    if not directory.exists():
        st.error(
            f"Missing cache directory for {name}: "
            f"{directory}"
        )
        st.stop()

for name, path in (
    CALIBRATOR_PATHS.items()
):
    if not path.exists():
        st.error(
            f"Missing calibrator for {name}: {path}"
        )
        st.stop()


# =========================================================
# Discover common files
# =========================================================

patient_files = discover_common_cache_files(
    CACHE_DIRECTORIES
)

if not patient_files:
    st.error(
        "No files common to all four caches were found."
    )
    st.stop()


# =========================================================
# Sidebar controls
# =========================================================

st.sidebar.header(
    "Pixel Inspector Controls"
)

patient_ids = list(
    patient_files.keys()
)

selected_patient = st.sidebar.selectbox(
    "Patient",
    patient_ids,
)

slice_mapping = {}

for filename in patient_files[
    selected_patient
]:
    _, slice_index = parse_cache_filename(
        filename
    )

    slice_mapping[
        slice_index
    ] = filename

slice_indices = sorted(
    slice_mapping.keys()
)

selected_slice = st.sidebar.select_slider(
    "Slice index",
    options=slice_indices,
    value=slice_indices[
        len(slice_indices) // 2
    ],
)

selected_filename = slice_mapping[
    selected_slice
]


# =========================================================
# Load caches
# =========================================================

mc_data = load_npz_dictionary(
    MC_DROPOUT_CACHE_DIR
    / selected_filename
)

tta_data = load_npz_dictionary(
    TTA_CACHE_DIR
    / selected_filename
)

ensemble_data = load_npz_dictionary(
    DEEP_ENSEMBLE_CACHE_DIR
    / selected_filename
)

camuf_data = load_npz_dictionary(
    CAMUF_TEST_CACHE_DIR
    / selected_filename
)


# =========================================================
# Load MRI
# =========================================================

source_value = camuf_data.get(
    "source_filename"
)

if source_value is not None:
    source_filename = str(
        np.asarray(
            source_value
        ).item()
    )
else:
    source_filename = (
        selected_filename.replace(
            ".npz",
            ".npy",
        )
    )

image_path = (
    IMAGE_DIR
    / source_filename
)

if not image_path.exists():
    image_path = (
        IMAGE_DIR
        / selected_filename.replace(
            ".npz",
            ".npy",
        )
    )

if not image_path.exists():
    st.error(
        f"MRI image was not found: {image_path}"
    )
    st.stop()

multimodal_image = load_multimodal_slice(
    image_path
)

flair_raw = (
    multimodal_image[0]
    .astype(np.float32)
)

flair_display = normalize_for_display(
    flair_raw
)


# =========================================================
# Shared arrays
# =========================================================

ground_truth = (
    camuf_data["ground_truth"]
    >= 0.5
).astype(np.uint8)

reference_probability = (
    camuf_data[
        "reference_probability"
    ]
    .astype(np.float32)
)

reference_prediction = (
    camuf_data[
        "reference_prediction"
    ]
    >= 0.5
).astype(np.uint8)

true_error = (
    camuf_data[
        "error_target"
    ]
    .astype(np.uint8)
)

camuf_probability = np.clip(
    camuf_data[
        "camuf_probability"
    ].astype(np.float32),
    0.0,
    1.0,
)


# =========================================================
# Pixel controls
# =========================================================

image_height = int(
    ground_truth.shape[0]
)

image_width = int(
    ground_truth.shape[1]
)

error_locations = np.argwhere(
    true_error > 0
)

if error_locations.size > 0:
    midpoint = (
        len(error_locations) // 2
    )

    default_row = int(
        error_locations[
            midpoint,
            0,
        ]
    )

    default_column = int(
        error_locations[
            midpoint,
            1,
        ]
    )
else:
    default_row = (
        image_height // 2
    )

    default_column = (
        image_width // 2
    )

selected_row = st.sidebar.slider(
    "Pixel row",
    min_value=0,
    max_value=image_height - 1,
    value=default_row,
)

selected_column = st.sidebar.slider(
    "Pixel column",
    min_value=0,
    max_value=image_width - 1,
    value=default_column,
)

review_threshold = st.sidebar.slider(
    "CAMUF review threshold",
    min_value=0.0,
    max_value=1.0,
    value=float(
        DEFAULT_REVIEW_THRESHOLD
    ),
    step=0.001,
)

crop_radius = st.sidebar.slider(
    "Local crop radius",
    min_value=3,
    max_value=20,
    value=10,
    step=1,
)


# =========================================================
# Calibrate uncertainties
# =========================================================

calibrator_objects = {
    method_name:
        load_joblib_object(
            calibrator_path
        )
    for method_name, calibrator_path
    in CALIBRATOR_PATHS.items()
}

mc_calibrated = apply_calibrator(
    calibrator_objects[
        "MC Dropout"
    ],
    mc_data[
        "uncertainty"
    ].astype(np.float32),
)

tta_calibrated = apply_calibrator(
    calibrator_objects[
        "TTA"
    ],
    tta_data[
        "uncertainty"
    ].astype(np.float32),
)

ensemble_calibrated = apply_calibrator(
    calibrator_objects[
        "Deep Ensemble"
    ],
    ensemble_data[
        "uncertainty"
    ].astype(np.float32),
)


# =========================================================
# Rebuild feature maps
# =========================================================

feature_maps = build_camuf_feature_maps(
    mc_prediction=(
        mc_data[
            "mean_prediction"
        ].astype(np.float32)
    ),
    tta_prediction=(
        tta_data[
            "mean_prediction"
        ].astype(np.float32)
    ),
    ensemble_prediction=(
        ensemble_data[
            "mean_prediction"
        ].astype(np.float32)
    ),
    mc_calibrated=(
        mc_calibrated
    ),
    tta_calibrated=(
        tta_calibrated
    ),
    ensemble_calibrated=(
        ensemble_calibrated
    ),
    reference_threshold=(
        REFERENCE_THRESHOLD
    ),
    flair=flair_raw,
    local_window_size=(
        LOCAL_WINDOW_SIZE
    ),
)

pixel_vector = extract_pixel_feature_vector(
    feature_maps,
    selected_row,
    selected_column,
)


# =========================================================
# Selected pixel values
# =========================================================

pixel_ground_truth = int(
    ground_truth[
        selected_row,
        selected_column,
    ]
)

pixel_reference_prediction = int(
    reference_prediction[
        selected_row,
        selected_column,
    ]
)

pixel_true_error = int(
    true_error[
        selected_row,
        selected_column,
    ]
)

pixel_camuf_probability = float(
    camuf_probability[
        selected_row,
        selected_column,
    ]
)

pixel_flagged = (
    pixel_camuf_probability
    >= review_threshold
)

mc_pixel_value = float(
    feature_maps[
        "mc_calibrated_error_probability"
    ][
        selected_row,
        selected_column,
    ]
)

tta_pixel_value = float(
    feature_maps[
        "tta_calibrated_error_probability"
    ][
        selected_row,
        selected_column,
    ]
)

ensemble_pixel_value = float(
    feature_maps[
        "ensemble_calibrated_error_probability"
    ][
        selected_row,
        selected_column,
    ]
)

local_mc_value = float(
    feature_maps[
        "local_mean_mc_probability"
    ][
        selected_row,
        selected_column,
    ]
)

local_tta_value = float(
    feature_maps[
        "local_mean_tta_probability"
    ][
        selected_row,
        selected_column,
    ]
)

local_ensemble_value = float(
    feature_maps[
        "local_mean_ensemble_probability"
    ][
        selected_row,
        selected_column,
    ]
)

boundary_value = float(
    feature_maps[
        "boundary_proximity"
    ][
        selected_row,
        selected_column,
    ]
)


# =========================================================
# Pixel summary
# =========================================================

st.subheader(
    "Selected Pixel Summary"
)

summary_columns = st.columns(7)

summary_columns[0].metric(
    "Patient",
    selected_patient,
)

summary_columns[1].metric(
    "Slice",
    selected_slice,
)

summary_columns[2].metric(
    "Coordinate",
    (
        f"({selected_row}, "
        f"{selected_column})"
    ),
)

summary_columns[3].metric(
    "Ground truth",
    (
        "Tumor"
        if pixel_ground_truth == 1
        else "Background"
    ),
)

summary_columns[4].metric(
    "Reference prediction",
    (
        "Tumor"
        if pixel_reference_prediction == 1
        else "Background"
    ),
)

summary_columns[5].metric(
    "True segmentation error",
    (
        "Yes"
        if pixel_true_error == 1
        else "No"
    ),
)

summary_columns[6].metric(
    "CAMUF error probability",
    f"{pixel_camuf_probability:.4f}",
)

if pixel_flagged:
    st.warning(
        """
        At the selected threshold, CAMUF recommends
        this pixel for review.
        """
    )
else:
    st.success(
        """
        At the selected threshold, this pixel is not
        prioritized for review.
        """
    )


# =========================================================
# Tabs
# =========================================================

(
    inspector_tab,
    vector_tab,
    maps_tab,
    local_tab,
    importance_tab,
    pipeline_tab,
) = st.tabs(
    [
        "Pixel Inspector",
        "13-D Feature Vector",
        "Feature Maps",
        "Local Neighborhood",
        "Feature Importance",
        "CAMUF Pipeline",
    ]
)


# =========================================================
# Pixel inspector
# =========================================================

with inspector_tab:
    st.subheader(
        "Selected Pixel in Anatomical and Prediction Context"
    )

    inspector_columns = st.columns(4)

    with inspector_columns[0]:
        show_crosshair_image(
            flair_display,
            "FLAIR MRI",
            selected_row,
            selected_column,
        )

    with inspector_columns[1]:
        show_crosshair_image(
            reference_probability,
            "Reference Tumor Probability",
            selected_row,
            selected_column,
            cmap="viridis",
            vmin=0,
            vmax=1,
            colorbar_label=(
                "Tumor probability"
            ),
        )

    with inspector_columns[2]:
        show_crosshair_image(
            true_error,
            "True Segmentation Error",
            selected_row,
            selected_column,
            cmap="hot",
            vmin=0,
            vmax=1,
        )

    with inspector_columns[3]:
        show_crosshair_image(
            camuf_probability,
            "CAMUF Error Probability",
            selected_row,
            selected_column,
            cmap="hot",
            vmin=0,
            vmax=1,
            colorbar_label=(
                "Probability of error"
            ),
        )

    explanation_columns = (
        st.columns(3)
    )

    explanation_columns[0].metric(
        "MC calibrated probability",
        f"{mc_pixel_value:.5f}",
    )

    explanation_columns[1].metric(
        "TTA calibrated probability",
        f"{tta_pixel_value:.5f}",
    )

    explanation_columns[2].metric(
        "Ensemble calibrated probability",
        f"{ensemble_pixel_value:.5f}",
    )

    st.markdown(
        """
        The three uncertainty estimates may disagree at an
        individual pixel. CAMUF combines them with boundary,
        neighborhood, confidence, and MRI-gradient information
        rather than relying on only one uncertainty source.
        """
    )


# =========================================================
# Feature vector
# =========================================================

with vector_tab:
    st.subheader(
        "Complete CAMUF Feature Vector"
    )

    feature_rows = []

    for feature_index, feature_name in enumerate(
        FEATURE_NAMES
    ):
        feature_rows.append(
            {
                "Index":
                    feature_index,
                "Feature":
                    FEATURE_DISPLAY_NAMES[
                        feature_name
                    ],
                "Technical name":
                    feature_name,
                "Group":
                    FEATURE_GROUPS[
                        feature_name
                    ],
                "Value":
                    float(
                        pixel_vector[
                            feature_index
                        ]
                    ),
                "Explanation":
                    FEATURE_DESCRIPTIONS[
                        feature_name
                    ],
            }
        )

    feature_df = pd.DataFrame(
        feature_rows
    )

    st.dataframe(
        feature_df.style.format(
            {
                "Value": "{:.6f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    chart_df = (
        feature_df[
            [
                "Feature",
                "Value",
            ]
        ]
        .set_index("Feature")
    )

    st.bar_chart(
        chart_df,
        horizontal=True,
        height=520,
    )

    st.caption(
        """
        These thirteen values form the CAMUF input
        vector for the selected pixel.
        """
    )


# =========================================================
# Feature maps
# =========================================================

with maps_tab:
    st.subheader(
        "Inspect Individual CAMUF Feature Maps"
    )

    selected_feature = st.selectbox(
        "Feature map",
        FEATURE_NAMES,
        format_func=lambda name: (
            FEATURE_DISPLAY_NAMES[name]
        ),
    )

    selected_feature_map = (
        feature_maps[selected_feature]
    )

    selected_feature_value = float(
        selected_feature_map[
            selected_row,
            selected_column,
        ]
    )

    feature_min = float(
        np.nanmin(
            selected_feature_map
        )
    )

    feature_max = float(
        np.nanmax(
            selected_feature_map
        )
    )

    feature_mean = float(
        np.nanmean(
            selected_feature_map
        )
    )

    feature_std = float(
        np.nanstd(
            selected_feature_map
        )
    )

    map_columns = st.columns(
        [1.2, 1]
    )

    with map_columns[0]:
        show_crosshair_image(
            selected_feature_map,
            FEATURE_DISPLAY_NAMES[
                selected_feature
            ],
            selected_row,
            selected_column,
            cmap="hot",
            vmin=feature_min,
            vmax=feature_max,
            colorbar_label=(
                "Feature value"
            ),
        )

    with map_columns[1]:
        st.markdown(
            "### Feature explanation"
        )

        st.write(
            FEATURE_DESCRIPTIONS[
                selected_feature
            ]
        )

        st.metric(
            "Selected-pixel value",
            f"{selected_feature_value:.6f}",
        )

        st.write(
            {
                "feature_group":
                    FEATURE_GROUPS[
                        selected_feature
                    ],
                "minimum":
                    feature_min,
                "maximum":
                    feature_max,
                "mean":
                    feature_mean,
                "standard_deviation":
                    feature_std,
            }
        )


# =========================================================
# Local neighborhood
# =========================================================

with local_tab:
    st.subheader(
        "Local Neighborhood Around the Selected Pixel"
    )

    local_columns = st.columns(4)

    with local_columns[0]:
        show_local_crop(
            flair_display,
            "FLAIR Crop",
            selected_row,
            selected_column,
            crop_radius,
        )

    with local_columns[1]:
        show_local_crop(
            reference_prediction,
            "Reference Segmentation Crop",
            selected_row,
            selected_column,
            crop_radius,
            vmin=0,
            vmax=1,
        )

    with local_columns[2]:
        show_local_crop(
            true_error,
            "True Error Crop",
            selected_row,
            selected_column,
            crop_radius,
            cmap="hot",
            vmin=0,
            vmax=1,
        )

    with local_columns[3]:
        show_local_crop(
            camuf_probability,
            "CAMUF Probability Crop",
            selected_row,
            selected_column,
            crop_radius,
            cmap="hot",
            vmin=0,
            vmax=1,
        )

    neighborhood_columns = (
        st.columns(4)
    )

    neighborhood_columns[0].metric(
        "Local MC mean",
        f"{local_mc_value:.5f}",
    )

    neighborhood_columns[1].metric(
        "Local TTA mean",
        f"{local_tta_value:.5f}",
    )

    neighborhood_columns[2].metric(
        "Local Ensemble mean",
        f"{local_ensemble_value:.5f}",
    )

    neighborhood_columns[3].metric(
        "Boundary proximity",
        f"{boundary_value:.5f}",
    )

    st.markdown(
        """
        Local features help distinguish an isolated noisy
        pixel from a spatially consistent suspicious region.
        """
    )


# =========================================================
# Feature importance
# =========================================================

with importance_tab:
    st.subheader(
        "Global Feature Importance"
    )

    logistic_path = (
        CAMUF_MODEL_DIR
        / "camuf_logistic_regression.joblib"
    )

    if logistic_path.exists():
        loaded_logistic = load_joblib_object(
            logistic_path
        )

        logistic_classifier = (
            unwrap_logistic_model(
                loaded_logistic
            )
        )

        if logistic_classifier is not None:
            coefficients = np.asarray(
                logistic_classifier.coef_
            ).reshape(-1)

            if coefficients.size == len(
                FEATURE_NAMES
            ):
                importance_df = pd.DataFrame(
                    {
                        "Feature": [
                            FEATURE_DISPLAY_NAMES[
                                feature_name
                            ]
                            for feature_name
                            in FEATURE_NAMES
                        ],
                        "Coefficient":
                            coefficients,
                        "Absolute importance":
                            np.abs(
                                coefficients
                            ),
                    }
                ).sort_values(
                    "Absolute importance",
                    ascending=False,
                )

                st.dataframe(
                    importance_df.style.format(
                        {
                            "Coefficient":
                                "{:.5f}",
                            "Absolute importance":
                                "{:.5f}",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

                importance_chart = (
                    importance_df[
                        [
                            "Feature",
                            "Absolute importance",
                        ]
                    ]
                    .set_index("Feature")
                )

                st.bar_chart(
                    importance_chart,
                    horizontal=True,
                    height=520,
                )

                st.info(
                    """
                    Coefficient magnitude indicates global
                    importance for the logistic-regression CAMUF
                    model. It is not a local explanation of the
                    MLP for one individual pixel.
                    """
                )
            else:
                st.warning(
                    """
                    The logistic model coefficient count does not
                    match the thirteen CAMUF features.
                    """
                )
        else:
            st.warning(
                """
                The saved logistic model was found, but its
                coefficient array could not be extracted.
                """
            )
    else:
        st.info(
            """
            The saved logistic-regression CAMUF model was not
            found. The ablation page will still explain the
            contribution of the feature groups.
            """
        )


# =========================================================
# Pipeline
# =========================================================

with pipeline_tab:
    st.subheader(
        "How CAMUF Builds an Error Probability"
    )

    pipeline_steps = [
        (
            "1",
            "Segmentation predictions",
            (
                "MC Dropout, TTA, and Deep Ensemble "
                "produce tumor probabilities."
            ),
        ),
        (
            "2",
            "Raw uncertainty",
            (
                "Each baseline estimates uncertainty from "
                "a different source."
            ),
        ),
        (
            "3",
            "Calibration",
            (
                "Raw uncertainty is converted into estimated "
                "error probability."
            ),
        ),
        (
            "4",
            "Confidence and entropy",
            (
                "The reference probability provides confidence "
                "and entropy features."
            ),
        ),
        (
            "5",
            "Disagreement",
            (
                "CAMUF measures differences between predictions "
                "and uncertainty estimates."
            ),
        ),
        (
            "6",
            "Spatial context",
            (
                "Boundary proximity and neighborhood means "
                "describe nearby pixels."
            ),
        ),
        (
            "7",
            "MRI information",
            (
                "The FLAIR gradient represents local anatomical "
                "and lesion-boundary changes."
            ),
        ),
        (
            "8",
            "CAMUF model",
            (
                "The thirteen features are fused into an "
                "error probability."
            ),
        ),
        (
            "9",
            "Clinical review",
            (
                "Pixels above the threshold are prioritized "
                "for quality assurance."
            ),
        ),
    ]

    for (
        step_number,
        title,
        description,
    ) in pipeline_steps:
        st.markdown(
            f"""
            <div style="
                border-left: 5px solid #607d9d;
                border-radius: 8px;
                padding: 13px 18px;
                margin: 8px 0;
                background: rgba(120, 150, 180, 0.08);
            ">
                <div style="
                    font-size: 0.86rem;
                    font-weight: 700;
                    opacity: 0.75;
                ">
                    STEP {step_number}
                </div>
                <div style="
                    font-size: 1.08rem;
                    font-weight: 700;
                    margin-top: 3px;
                ">
                    {title}
                </div>
                <div style="margin-top: 4px;">
                    {description}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# =========================================================
# Technical details
# =========================================================

with st.expander(
    "Selected pixel technical details"
):
    st.write(
        {
            "patient":
                selected_patient,
            "slice":
                selected_slice,
            "cache_filename":
                selected_filename,
            "MRI_filename":
                image_path.name,
            "row":
                selected_row,
            "column":
                selected_column,
            "ground_truth":
                pixel_ground_truth,
            "reference_prediction":
                pixel_reference_prediction,
            "true_error":
                pixel_true_error,
            "CAMUF_probability":
                pixel_camuf_probability,
            "review_threshold":
                review_threshold,
            "flagged_for_review":
                pixel_flagged,
            "feature_vector":
                pixel_vector.tolist(),
            "feature_order":
                FEATURE_NAMES,
        }
    )


st.caption(
    """
    Pixel coordinates are represented as (row, column).
    Feature maps are reconstructed from the saved uncertainty
    caches using the same thirteen-feature design used during
    CAMUF training.
    """
)

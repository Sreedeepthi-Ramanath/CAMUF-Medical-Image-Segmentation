from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import precision_score, recall_score

from utils.config import (
    CAMUF_TEST_CACHE_DIR,
    FIGURE_DIR,
    FINAL_RESULTS_DIR,
    IMAGE_DIR,
)
from utils.data_loader import (
    load_multimodal_slice,
    normalize_for_display,
)
from utils.uncertainty_loader import (
    load_npz_dictionary,
    parse_cache_filename,
)


st.set_page_config(
    page_title="Clinical Utility",
    page_icon="🩺",
    layout="wide",
)


DEFAULT_THRESHOLD = 0.268023

EXACT_METRICS_CANDIDATES = [
    FINAL_RESULTS_DIR / "camuf_mlp_exact_metrics.json",
    FINAL_RESULTS_DIR / "camuf_mlp_final_test_summary.json",
]

THRESHOLD_ANALYSIS_CANDIDATES = [
    FINAL_RESULTS_DIR / "camuf_mlp_threshold_analysis.csv",
    FINAL_RESULTS_DIR / "camuf_threshold_analysis.csv",
]

CLINICAL_FIGURE_CANDIDATES = [
    FIGURE_DIR / "figure_04_error_capture_vs_review_coverage.png",
    FIGURE_DIR / "figure_4_error_capture_vs_review_coverage.png",
]

WORKFLOW_FIGURE_CANDIDATES = [
    FIGURE_DIR / "figure_15_clinical_workflow.png",
    FIGURE_DIR / "figure_15_camuf_clinical_workflow.png",
]


def first_existing_path(
    candidates: list[Path],
) -> Path | None:
    for path in candidates:
        if path.exists():
            return path
    return None


@st.cache_data(show_spinner=False)
def load_json(
    path: Path,
) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data(show_spinner=False)
def load_csv(
    path: Path,
) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def discover_camuf_files() -> Dict[str, list[str]]:
    patient_files: Dict[str, list[str]] = {}

    for path in CAMUF_TEST_CACHE_DIR.glob("*.npz"):
        try:
            patient_id, _ = parse_cache_filename(path.name)
        except ValueError:
            continue

        patient_files.setdefault(
            patient_id,
            [],
        ).append(path.name)

    for patient_id in patient_files:
        patient_files[patient_id].sort(
            key=lambda filename: parse_cache_filename(
                filename
            )[1]
        )

    return dict(sorted(patient_files.items()))


def calculate_threshold_metrics(
    error_target: np.ndarray,
    probability: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    labels = error_target.astype(
        np.uint8
    ).reshape(-1)

    scores = probability.astype(
        np.float64
    ).reshape(-1)

    predicted = (
        scores >= threshold
    ).astype(np.uint8)

    true_positive = int(
        np.logical_and(
            predicted == 1,
            labels == 1,
        ).sum()
    )

    true_negative = int(
        np.logical_and(
            predicted == 0,
            labels == 0,
        ).sum()
    )

    false_positive = int(
        np.logical_and(
            predicted == 1,
            labels == 0,
        ).sum()
    )

    false_negative = int(
        np.logical_and(
            predicted == 0,
            labels == 1,
        ).sum()
    )

    precision = float(
        precision_score(
            labels,
            predicted,
            zero_division=0,
        )
    )

    recall = float(
        recall_score(
            labels,
            predicted,
            zero_division=0,
        )
    )

    specificity = float(
        true_negative
        / max(
            true_negative + false_positive,
            1,
        )
    )

    false_positive_rate = float(
        false_positive
        / max(
            false_positive + true_negative,
            1,
        )
    )

    flagged_fraction = float(
        predicted.mean()
    )

    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "false_positive_rate": false_positive_rate,
        "flagged_fraction": flagged_fraction,
        "true_positive": true_positive,
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "flagged_pixels": int(predicted.sum()),
        "true_error_pixels": int(labels.sum()),
    }


def show_image(
    image: np.ndarray,
    title: str,
    *,
    cmap: str = "gray",
    vmin: float | None = None,
    vmax: float | None = None,
    contour: np.ndarray | None = None,
    colorbar_label: str | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(4.4, 4.4))

    plotted = ax.imshow(
        image,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )

    if contour is not None and np.any(contour):
        ax.contour(
            contour,
            levels=[0.5],
            linewidths=1.5,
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


def show_review_overlay(
    flair: np.ndarray,
    review_mask: np.ndarray,
    true_error: np.ndarray,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(4.8, 4.8))

    ax.imshow(
        flair,
        cmap="gray",
    )

    masked_review = np.ma.masked_where(
        review_mask == 0,
        review_mask,
    )

    ax.imshow(
        masked_review,
        cmap="autumn",
        alpha=0.70,
        vmin=0,
        vmax=1,
    )

    if np.any(true_error):
        ax.contour(
            true_error,
            levels=[0.5],
            linewidths=1.5,
        )

    ax.set_title(title)
    ax.axis("off")

    fig.tight_layout()

    st.pyplot(
        fig,
        clear_figure=True,
        use_container_width=True,
    )


def create_slice_tradeoff_table(
    error_target: np.ndarray,
    probability: np.ndarray,
    number_of_thresholds: int = 101,
) -> pd.DataFrame:
    thresholds = np.linspace(
        0.0,
        1.0,
        number_of_thresholds,
    )

    rows = []

    for threshold in thresholds:
        metrics = calculate_threshold_metrics(
            error_target,
            probability,
            float(threshold),
        )

        rows.append(
            {
                "Threshold": threshold,
                "Pixels reviewed (%)":
                    100
                    * metrics[
                        "flagged_fraction"
                    ],
                "Errors captured (%)":
                    100
                    * metrics["recall"],
                "Precision (%)":
                    100
                    * metrics["precision"],
                "Specificity (%)":
                    100
                    * metrics["specificity"],
                "False-positive rate (%)":
                    100
                    * metrics[
                        "false_positive_rate"
                    ],
            }
        )

    return pd.DataFrame(rows)


def create_tradeoff_figure(
    tradeoff_table: pd.DataFrame,
    selected_metrics: dict[str, float],
) -> plt.Figure:
    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.plot(
        tradeoff_table[
            "Pixels reviewed (%)"
        ],
        tradeoff_table[
            "Errors captured (%)"
        ],
        linewidth=2,
        label="CAMUF-guided review",
    )

    maximum_review = float(
        tradeoff_table[
            "Pixels reviewed (%)"
        ].max()
    )

    random_x = np.linspace(
        0.0,
        maximum_review,
        100,
    )

    ax.plot(
        random_x,
        random_x,
        linestyle="--",
        linewidth=1.5,
        label="Random pixel review",
    )

    selected_x = (
        100
        * selected_metrics[
            "flagged_fraction"
        ]
    )

    selected_y = (
        100
        * selected_metrics[
            "recall"
        ]
    )

    ax.scatter(
        [selected_x],
        [selected_y],
        s=75,
        zorder=5,
        label="Selected threshold",
    )

    annotation_text = (
        f"{selected_x:.3f}% reviewed\n"
        f"{selected_y:.1f}% errors captured"
    )

    ax.annotate(
        annotation_text,
        xy=(
            selected_x,
            selected_y,
        ),
        xytext=(15, -35),
        textcoords="offset points",
        arrowprops={
            "arrowstyle": "->",
        },
    )

    ax.set_title(
        "Selected-Slice Error Capture vs Review Coverage"
    )

    ax.set_xlabel(
        "Fraction of all pixels reviewed (%)"
    )

    ax.set_ylabel(
        "Fraction of segmentation errors captured (%)"
    )

    ax.set_xlim(left=0)
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    return fig


st.title(
    "🩺 Clinical Decision Support"
)

st.write(
    """
    CAMUF acts as a quality-assurance layer for an existing
    segmentation model. It estimates where the reference segmentation
    may be incorrect and helps prioritize suspicious pixels or regions
    for closer review.
    """
)

st.warning(
    """
    This dashboard demonstrates review prioritization. It does not
    validate automatic acceptance of low-risk predictions and does not
    replace radiologist assessment.
    """
)


if not CAMUF_TEST_CACHE_DIR.exists():
    st.error(
        f"CAMUF test cache not found: "
        f"{CAMUF_TEST_CACHE_DIR}"
    )
    st.stop()

if not IMAGE_DIR.exists():
    st.error(
        f"MRI image directory not found: "
        f"{IMAGE_DIR}"
    )
    st.stop()


patient_files = discover_camuf_files()

if not patient_files:
    st.error(
        "No CAMUF test-cache files were found."
    )
    st.stop()


exact_metrics_path = first_existing_path(
    EXACT_METRICS_CANDIDATES
)

threshold_analysis_path = first_existing_path(
    THRESHOLD_ANALYSIS_CANDIDATES
)

clinical_figure_path = first_existing_path(
    CLINICAL_FIGURE_CANDIDATES
)

workflow_figure_path = first_existing_path(
    WORKFLOW_FIGURE_CANDIDATES
)

exact_metrics = (
    load_json(exact_metrics_path)
    if exact_metrics_path is not None
    else None
)

threshold_analysis = (
    load_csv(threshold_analysis_path)
    if threshold_analysis_path is not None
    else None
)


st.sidebar.header(
    "Clinical Review Controls"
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

review_threshold = st.sidebar.slider(
    "CAMUF review threshold",
    min_value=0.0,
    max_value=1.0,
    value=float(
        DEFAULT_THRESHOLD
    ),
    step=0.001,
)

show_error_contour = st.sidebar.checkbox(
    "Show true-error contour",
    value=True,
)


camuf_data = load_npz_dictionary(
    CAMUF_TEST_CACHE_DIR
    / selected_filename
)

ground_truth = (
    camuf_data["ground_truth"]
    >= 0.5
).astype(np.uint8)

reference_prediction = (
    camuf_data[
        "reference_prediction"
    ]
    >= 0.5
).astype(np.uint8)

true_error = (
    camuf_data[
        "error_target"
    ].astype(np.uint8)
)

camuf_probability = np.clip(
    camuf_data[
        "camuf_probability"
    ].astype(np.float32),
    0.0,
    1.0,
)

review_mask = (
    camuf_probability
    >= review_threshold
).astype(np.uint8)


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
        f"MRI image not found: {image_path}"
    )
    st.stop()

multimodal_image = load_multimodal_slice(
    image_path
)

flair = normalize_for_display(
    multimodal_image[0]
)


selected_metrics = (
    calculate_threshold_metrics(
        true_error,
        camuf_probability,
        review_threshold,
    )
)

tradeoff_table = (
    create_slice_tradeoff_table(
        true_error,
        camuf_probability,
    )
)


flagged_percentage = (
    100
    * selected_metrics[
        "flagged_fraction"
    ]
)

captured_percentage = (
    100
    * selected_metrics["recall"]
)

precision_percentage = (
    100
    * selected_metrics["precision"]
)

specificity_percentage = (
    100
    * selected_metrics["specificity"]
)

false_positive_percentage = (
    100
    * selected_metrics[
        "false_positive_rate"
    ]
)


st.subheader(
    "Selected Review Scenario"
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
    "Threshold",
    f"{review_threshold:.3f}",
)

summary_columns[3].metric(
    "Pixels reviewed",
    f"{flagged_percentage:.3f}%",
)

summary_columns[4].metric(
    "Errors captured",
    f"{captured_percentage:.1f}%",
)

summary_columns[5].metric(
    "Precision",
    f"{precision_percentage:.1f}%",
)

summary_columns[6].metric(
    "Specificity",
    f"{specificity_percentage:.2f}%",
)


(
    review_tab,
    tradeoff_tab,
    cohort_tab,
    workflow_tab,
    limitations_tab,
) = st.tabs(
    [
        "Interactive Review",
        "Threshold Trade-off",
        "Full-Test Clinical Results",
        "Clinical Workflow",
        "Limitations and Safe Use",
    ]
)


with review_tab:
    st.subheader(
        "CAMUF-Assisted Segmentation Review"
    )

    review_columns = st.columns(5)

    with review_columns[0]:
        show_image(
            flair,
            "FLAIR MRI",
        )

    with review_columns[1]:
        show_image(
            ground_truth,
            "Ground Truth",
            vmin=0,
            vmax=1,
        )

    with review_columns[2]:
        show_image(
            reference_prediction,
            "Reference Segmentation",
            vmin=0,
            vmax=1,
        )

    with review_columns[3]:
        show_image(
            camuf_probability,
            "CAMUF Error Probability",
            cmap="hot",
            vmin=0,
            vmax=1,
            colorbar_label=(
                "Probability of error"
            ),
        )

    with review_columns[4]:
        contour = (
            true_error
            if show_error_contour
            else None
        )

        show_image(
            review_mask,
            "Prioritized Review Mask",
            cmap="gray",
            vmin=0,
            vmax=1,
            contour=contour,
        )


    st.subheader(
        "Review Overlay"
    )

    overlay_columns = st.columns(
        [1.3, 1]
    )

    with overlay_columns[0]:
        contour_for_overlay = (
            true_error
            if show_error_contour
            else np.zeros_like(
                true_error
            )
        )

        show_review_overlay(
            flair,
            review_mask,
            contour_for_overlay,
            (
                "High-Risk Regions Prioritized "
                "for Review"
            ),
        )

    with overlay_columns[1]:
        st.markdown(
            "### Selected operating point"
        )

        operating_table = pd.DataFrame(
            [
                {
                    "Metric":
                        "Pixels reviewed",
                    "Value":
                        f"{flagged_percentage:.3f}%",
                },
                {
                    "Metric":
                        "Errors captured",
                    "Value":
                        f"{captured_percentage:.1f}%",
                },
                {
                    "Metric":
                        "Precision",
                    "Value":
                        f"{precision_percentage:.1f}%",
                },
                {
                    "Metric":
                        "Specificity",
                    "Value":
                        f"{specificity_percentage:.2f}%",
                },
                {
                    "Metric":
                        "False-positive rate",
                    "Value":
                        f"{false_positive_percentage:.3f}%",
                },
                {
                    "Metric":
                        "True error pixels",
                    "Value":
                        f"{selected_metrics['true_error_pixels']:,}",
                },
                {
                    "Metric":
                        "Flagged pixels",
                    "Value":
                        f"{selected_metrics['flagged_pixels']:,}",
                },
            ]
        )

        st.dataframe(
            operating_table,
            use_container_width=True,
            hide_index=True,
        )

        st.markdown(
            """
            A highlighted pixel is not automatically an error.
            It is a location where the segmentation deserves
            increased attention.
            """
        )


with tradeoff_tab:
    st.subheader(
        "How the Threshold Changes Clinical Workload"
    )

    tradeoff_figure = create_tradeoff_figure(
        tradeoff_table,
        selected_metrics,
    )

    st.pyplot(
        tradeoff_figure,
        clear_figure=True,
        use_container_width=True,
    )

    st.markdown(
        """
        - Moving the threshold **lower** flags more pixels and captures
          more errors, but increases manual review.
        - Moving the threshold **higher** reduces workload, but some
          true segmentation errors may no longer be highlighted.
        """
    )

    selected_threshold_rows = (
        tradeoff_table.iloc[
            [
                5,
                10,
                20,
                30,
                40,
                50,
                70,
                90,
            ]
        ]
        .copy()
    )

    st.dataframe(
        selected_threshold_rows.style.format(
            {
                "Threshold": "{:.2f}",
                "Pixels reviewed (%)":
                    "{:.3f}",
                "Errors captured (%)":
                    "{:.2f}",
                "Precision (%)":
                    "{:.2f}",
                "Specificity (%)":
                    "{:.2f}",
                "False-positive rate (%)":
                    "{:.3f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    csv_data = tradeoff_table.to_csv(
        index=False
    ).encode("utf-8")

    download_filename = (
        f"{selected_patient}_"
        f"slice_{selected_slice:03d}_"
        "threshold_analysis.csv"
    )

    st.download_button(
        "Download selected-slice threshold analysis",
        data=csv_data,
        file_name=download_filename,
        mime="text/csv",
    )


with cohort_tab:
    st.subheader(
        "Full Held-Out Test Cohort"
    )

    cohort_columns = st.columns(4)

    cohort_columns[0].metric(
        "Selected review coverage",
        "0.36%",
    )

    cohort_columns[1].metric(
        "Errors captured",
        "43.8%",
    )

    cohort_columns[2].metric(
        "Specificity",
        "99.77%",
    )

    cohort_columns[3].metric(
        "False-positive rate",
        "0.23%",
    )

    st.info(
        """
        At the selected full-test operating point, CAMUF prioritized
        approximately 0.36% of pixels and captured approximately 43.8%
        of all reference-segmentation errors.
        """
    )

    if clinical_figure_path is not None:
        st.image(
            str(clinical_figure_path),
            caption=(
                "Full-test error capture versus "
                "manual review coverage"
            ),
            use_container_width=True,
        )
    else:
        st.warning(
            "The full-test clinical-efficiency figure was not found."
        )

    if threshold_analysis is not None:
        st.markdown(
            "### Saved Full-Test Threshold Analysis"
        )

        st.dataframe(
            threshold_analysis,
            use_container_width=True,
            hide_index=True,
        )

    if exact_metrics is not None:
        with st.expander(
            "Exact full-test evaluation summary"
        ):
            st.json(
                exact_metrics,
                expanded=True,
            )

    st.markdown(
        """
        ### Clinical interpretation

        CAMUF does not need to inspect every pixel equally. It
        concentrates a substantial proportion of segmentation errors
        into a much smaller review region.

        This can support a quality-assurance workflow in which
        radiologists first inspect the regions that CAMUF considers
        most suspicious.
        """
    )


with workflow_tab:
    st.subheader(
        "Conventional and CAMUF-Assisted Workflows"
    )

    if workflow_figure_path is not None:
        st.image(
            str(workflow_figure_path),
            use_container_width=True,
        )
    else:
        workflow_columns = st.columns(2)

        with workflow_columns[0]:
            st.markdown(
                """
                ### Conventional workflow

                1. MRI acquisition
                2. Automated segmentation
                3. Review the complete segmentation
                4. Correct detected errors
                5. Final clinical report
                """
            )

        with workflow_columns[1]:
            st.markdown(
                """
                ### CAMUF-assisted workflow

                1. MRI acquisition
                2. Automated segmentation
                3. CAMUF error-probability estimation
                4. Prioritize high-risk regions
                5. Routine review of remaining regions
                6. Final clinical report
                """
            )

    st.markdown(
        """
        ### How CAMUF can assist

        CAMUF acts as a **review-prioritization tool**. It provides an
        additional layer between automated segmentation and final
        clinical assessment.

        Its purpose is not to make the final decision, but to direct
        attention toward locations where segmentation failure is more
        likely.
        """
    )


with limitations_tab:
    st.subheader(
        "Limitations and Safe Interpretation"
    )

    limitations = [
        {
            "Topic": "Pixel-level evaluation",
            "Explanation": (
                "Current clinical-efficiency results are measured "
                "at pixel level. A clinical interface may instead "
                "need region-level or slice-level alerts."
            ),
        },
        {
            "Topic": "Retrospective dataset",
            "Explanation": (
                "The model was evaluated retrospectively on BraTS. "
                "Prospective clinical validation has not yet been "
                "performed."
            ),
        },
        {
            "Topic": "Reference segmentation",
            "Explanation": (
                "CAMUF evaluates the Deep Ensemble segmentation. "
                "Its behavior may change with another segmentation "
                "architecture or dataset."
            ),
        },
        {
            "Topic": "Threshold selection",
            "Explanation": (
                "The operating threshold should be selected on "
                "validation data and adjusted to the intended "
                "clinical workload and safety requirements."
            ),
        },
        {
            "Topic": "Low-risk predictions",
            "Explanation": (
                "Low CAMUF probability does not prove that a "
                "segmentation is correct. It indicates lower "
                "predicted error risk."
            ),
        },
        {
            "Topic": "Clinical responsibility",
            "Explanation": (
                "CAMUF is intended as decision support and does "
                "not replace expert radiological assessment."
            ),
        },
    ]

    limitations_df = pd.DataFrame(
        limitations
    )

    st.dataframe(
        limitations_df,
        use_container_width=True,
        hide_index=True,
    )

    st.error(
        """
        The current dashboard is a research demonstrator and must not
        be used for diagnosis or treatment decisions.
        """
    )


with st.expander(
    "Selected clinical case details"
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
            "review_threshold":
                review_threshold,
            "true_error_pixels":
                selected_metrics[
                    "true_error_pixels"
                ],
            "flagged_pixels":
                selected_metrics[
                    "flagged_pixels"
                ],
            "true_positive":
                selected_metrics[
                    "true_positive"
                ],
            "false_positive":
                selected_metrics[
                    "false_positive"
                ],
            "true_negative":
                selected_metrics[
                    "true_negative"
                ],
            "false_negative":
                selected_metrics[
                    "false_negative"
                ],
        }
    )


st.caption(
    """
    CAMUF estimates segmentation-error probability. The dashboard
    demonstrates prioritized quality assurance and is not a certified
    medical device.
    """
)

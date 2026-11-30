from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from utils.config import (
    EVALUATION_DIR,
    FIGURE_DIR,
    FINAL_RESULTS_DIR,
)


st.set_page_config(
    page_title="Ablation and Gallery",
    page_icon="🧪",
    layout="wide",
)


# =========================================================
# Candidate ablation files
# =========================================================

ABLATION_CANDIDATES = [
    FINAL_RESULTS_DIR
    / "camuf_feature_ablation_results.csv",
    EVALUATION_DIR
    / "camuf_feature_ablation_results.csv",
]


# =========================================================
# Figure metadata
# =========================================================

FIGURE_METADATA = [
    {
        "number": 1,
        "title": "Overall CAMUF Performance Summary",
        "category": "Summary",
        "keywords": [
            "summary",
            "performance",
            "metrics",
        ],
        "candidates": [
            "figure_01_overall_performance_summary.png",
            "figure_1_overall_performance_summary.png",
            "figure_01_camuf_performance_summary.png",
        ],
        "caption": (
            "Summarizes the principal segmentation, uncertainty, "
            "calibration, and clinical-review results."
        ),
        "presentation_note": (
            "Use this figure to provide a concise overview of the "
            "complete project."
        ),
    },
    {
        "number": 2,
        "title": "Baseline Uncertainty Method Comparison",
        "category": "Baseline Comparison",
        "keywords": [
            "baseline",
            "auroc",
            "mc dropout",
            "tta",
            "deep ensemble",
        ],
        "candidates": [
            "figure_02_baseline_auroc_comparison.png",
            "figure_2_baseline_auroc_comparison.png",
            "figure_02_global_auroc_baselines.png",
        ],
        "caption": (
            "Compares global error-detection performance of MC "
            "Dropout, TTA, and Deep Ensemble uncertainty."
        ),
        "presentation_note": (
            "The three baseline approaches capture different sources "
            "of uncertainty and already provide strong rankings."
        ),
    },
    {
        "number": 3,
        "title": "Clinical Error-Probability Overlay",
        "category": "Qualitative",
        "keywords": [
            "overlay",
            "clinical",
            "mri",
            "review region",
        ],
        "candidates": [
            "figure_03_camuf_clinical_overlay.png",
            "figure_3_camuf_clinical_overlay.png",
            "figure_03_error_probability_overlay.png",
        ],
        "caption": (
            "Shows the MRI, CAMUF error-probability overlay, and "
            "recommended review region for a representative slice."
        ),
        "presentation_note": (
            "This figure demonstrates how CAMUF output can be "
            "visualized over the original MRI."
        ),
    },
    {
        "number": 4,
        "title": "Error Capture vs Manual Review Coverage",
        "category": "Clinical Utility",
        "keywords": [
            "error capture",
            "review coverage",
            "clinical",
            "threshold",
        ],
        "candidates": [
            "figure_04_error_capture_vs_review_coverage.png",
            "figure_4_error_capture_vs_review_coverage.png",
        ],
        "caption": (
            "Demonstrates how many segmentation errors are captured "
            "as the fraction of reviewed pixels increases."
        ),
        "presentation_note": (
            "A small CAMUF-prioritized review region contains a much "
            "larger fraction of segmentation errors than random review."
        ),
    },
    {
        "number": 5,
        "title": "CAMUF Reliability Diagram",
        "category": "Calibration",
        "keywords": [
            "reliability",
            "calibration",
            "ece",
            "probability",
        ],
        "candidates": [
            "figure_05_camuf_full_test_reliability.png",
            "figure_5_camuf_full_test_reliability.png",
            "figure_05_reliability_diagram.png",
        ],
        "caption": (
            "Compares predicted CAMUF error probability with the "
            "observed segmentation-error frequency."
        ),
        "presentation_note": (
            "Points close to the diagonal indicate that predicted "
            "probabilities agree with observed error frequencies."
        ),
    },
    {
        "number": 6,
        "title": "Validation Error-Detection Comparison",
        "category": "Baseline Comparison",
        "keywords": [
            "validation",
            "auroc",
            "camuf lr",
            "comparison",
        ],
        "candidates": [
            "figure_06_validation_error_detection_comparison.png",
            "figure_6_validation_error_detection_comparison.png",
            "figure_06_validation_auroc_comparison.png",
        ],
        "caption": (
            "Compares baseline uncertainty methods and CAMUF-LR on "
            "the validation cohort."
        ),
        "presentation_note": (
            "These are validation results used for development and "
            "should be distinguished from the held-out test results."
        ),
    },
    {
        "number": 7,
        "title": "CAMUF-MLP Final Test Performance",
        "category": "Summary",
        "keywords": [
            "final",
            "test",
            "camuf mlp",
            "metrics",
        ],
        "candidates": [
            "figure_07_camuf_final_performance.png",
            "figure_7_camuf_final_performance.png",
            "figure_07_camuf_mlp_final_performance.png",
        ],
        "caption": (
            "Summarizes CAMUF-MLP error detection, calibration, and "
            "clinical-review efficiency on the held-out test set."
        ),
        "presentation_note": (
            "This is the principal quantitative summary of final "
            "CAMUF-MLP performance."
        ),
    },
    {
        "number": 8,
        "title": "Visual Comparison of Uncertainty Methods",
        "category": "Qualitative",
        "keywords": [
            "visual comparison",
            "mc dropout",
            "tta",
            "ensemble",
            "camuf",
        ],
        "candidates": [
            "figure_08_uncertainty_method_comparison.png",
            "figure_8_uncertainty_method_comparison.png",
            "figure_08_same_slice_comparison.png",
        ],
        "caption": (
            "Displays MC Dropout, TTA, Deep Ensemble, and CAMUF on "
            "the same MRI slice."
        ),
        "presentation_note": (
            "The baseline methods exhibit complementary uncertainty "
            "patterns that CAMUF learns to combine."
        ),
    },
    {
        "number": 9,
        "title": "Separation of Error and Correct Pixels",
        "category": "Error Detection",
        "keywords": [
            "separation",
            "error pixels",
            "correct pixels",
            "probability gap",
        ],
        "candidates": [
            "figure_09_error_correct_separation.png",
            "figure_9_error_correct_separation.png",
            "figure_09_probability_separation.png",
        ],
        "caption": (
            "Compares the mean predicted error score for true-error "
            "pixels and correctly segmented pixels."
        ),
        "presentation_note": (
            "A larger score gap means that a method distinguishes "
            "incorrect and correct pixels more clearly."
        ),
    },
    {
        "number": 10,
        "title": "Precision–Recall Comparison",
        "category": "Error Detection",
        "keywords": [
            "precision recall",
            "auprc",
            "rare errors",
            "comparison",
        ],
        "candidates": [
            "figure_10_precision_recall_comparison.png",
            "figure_10b_precision_recall_zoomed.png",
            "figure_10_pr_comparison.png",
        ],
        "caption": (
            "Compares precision and recall for identifying rare "
            "segmentation-error pixels."
        ),
        "presentation_note": (
            "AUPRC is particularly important because error pixels "
            "form a very small fraction of the test data."
        ),
    },
    {
        "number": 11,
        "title": "ROC and Low-False-Positive Comparison",
        "category": "Error Detection",
        "keywords": [
            "roc",
            "false positive",
            "sensitivity",
            "auroc",
        ],
        "candidates": [
            "figure_11_roc_comparison.png",
            "figure_11b_roc_low_false_positive_region.png",
            "figure_11_roc_low_fpr.png",
        ],
        "caption": (
            "Shows overall ROC performance and behavior in the "
            "clinically relevant low-false-positive region."
        ),
        "presentation_note": (
            "The enlarged low-FPR region shows method differences "
            "that are difficult to see on the complete ROC curve."
        ),
    },
    {
        "number": 12,
        "title": "CAMUF Error-Probability Distributions",
        "category": "Error Detection",
        "keywords": [
            "distribution",
            "histogram",
            "error probability",
            "correct pixels",
        ],
        "candidates": [
            "figure_12_camuf_probability_distribution.png",
            "figure_12_error_probability_distribution.png",
            "figure_12_probability_histogram.png",
        ],
        "caption": (
            "Shows the distribution of CAMUF probabilities for "
            "correct and incorrectly segmented pixels."
        ),
        "presentation_note": (
            "Correct pixels mostly concentrate near zero, while "
            "segmentation-error pixels receive higher probabilities."
        ),
    },
    {
        "number": 13,
        "title": "Calibration Comparison Across Methods",
        "category": "Calibration",
        "keywords": [
            "calibration comparison",
            "reliability",
            "ece",
            "brier",
        ],
        "candidates": [
            "figure_13_reliability_comparison.png",
            "figure_13b_reliability_comparison_zoomed.png",
            "figure_13c_calibration_metric_comparison.png",
        ],
        "caption": (
            "Compares reliability, ECE, and Brier score across the "
            "baseline methods and CAMUF."
        ),
        "presentation_note": (
            "Calibration and ranking performance measure different "
            "properties and should be interpreted together."
        ),
    },
    {
        "number": 14,
        "title": "CAMUF Feature Ablation Study",
        "category": "Ablation",
        "keywords": [
            "ablation",
            "features",
            "local context",
            "boundary",
        ],
        "candidates": [
            "figure_14a_camuf_feature_ablation_auprc.png",
            "figure_14b_camuf_feature_ablation_relative_gain.png",
            "figure_14_camuf_feature_ablation.png",
        ],
        "caption": (
            "Measures the contribution of uncertainty, confidence, "
            "disagreement, boundary, and local-context features."
        ),
        "presentation_note": (
            "The largest AUPRC improvements appear after introducing "
            "boundary and local-context information."
        ),
    },
    {
        "number": 15,
        "title": "CAMUF-Assisted Clinical Workflow",
        "category": "Clinical Utility",
        "keywords": [
            "workflow",
            "clinical",
            "quality assurance",
            "radiologist",
        ],
        "candidates": [
            "figure_15_clinical_workflow.png",
            "figure_15_camuf_clinical_workflow.png",
        ],
        "caption": (
            "Illustrates how CAMUF can prioritize suspicious "
            "segmentation regions before final clinical review."
        ),
        "presentation_note": (
            "CAMUF supports review prioritization and does not "
            "replace expert radiological assessment."
        ),
    },
]


# =========================================================
# Feature-group descriptions
# =========================================================

FEATURE_GROUP_EXPLANATIONS = [
    {
        "Configuration": "Uncertainty only",
        "Features": 3,
        "Explanation": (
            "Uses calibrated error probabilities from MC Dropout, "
            "TTA, and Deep Ensemble."
        ),
    },
    {
        "Configuration": "+ Reference confidence",
        "Features": 6,
        "Explanation": (
            "Adds the reference segmentation probability, entropy, "
            "and confidence margin."
        ),
    },
    {
        "Configuration": "+ Disagreement",
        "Features": 8,
        "Explanation": (
            "Adds disagreement between segmentation predictions and "
            "between calibrated uncertainty estimates."
        ),
    },
    {
        "Configuration": "+ Boundary",
        "Features": 9,
        "Explanation": (
            "Adds proximity to the predicted tumor boundary, where "
            "many segmentation mistakes occur."
        ),
    },
    {
        "Configuration": "+ Local context",
        "Features": 12,
        "Explanation": (
            "Adds neighborhood averages that indicate whether a "
            "suspicious pixel belongs to a consistent local region."
        ),
    },
    {
        "Configuration": "Full CAMUF",
        "Features": 13,
        "Explanation": (
            "Adds the FLAIR image-gradient feature to the complete "
            "multi-source feature representation."
        ),
    },
]


# =========================================================
# Utility functions
# =========================================================

def first_existing_path(
    candidates: list[Path],
) -> Path | None:
    for path in candidates:
        if path.exists():
            return path

    return None


@st.cache_data(show_spinner=False)
def load_csv(
    path: Path,
) -> pd.DataFrame:
    return pd.read_csv(path)


def normalize_text(
    value: Any,
) -> str:
    return (
        str(value)
        .strip()
        .lower()
        .replace("_", " ")
        .replace("-", " ")
    )


def find_column(
    dataframe: pd.DataFrame,
    possible_names: list[str],
) -> str | None:
    lookup = {
        normalize_text(column): column
        for column in dataframe.columns
    }

    for possible_name in possible_names:
        normalized_name = normalize_text(
            possible_name
        )

        if normalized_name in lookup:
            return lookup[
                normalized_name
            ]

    return None


def locate_figure(
    candidate_names: list[str],
) -> Path | None:
    for candidate_name in candidate_names:
        candidate_path = (
            FIGURE_DIR
            / candidate_name
        )

        if candidate_path.exists():
            return candidate_path

    return None


def discover_all_images(
    directory: Path,
) -> list[Path]:
    if not directory.exists():
        return []

    supported_extensions = {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
    }

    image_paths = [
        path
        for path in directory.iterdir()
        if (
            path.is_file()
            and path.suffix.lower()
            in supported_extensions
        )
    ]

    return sorted(
        image_paths,
        key=lambda path: path.name.lower(),
    )


def calculate_incremental_gains(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    result = dataframe.copy()

    auprc_column = find_column(
        result,
        [
            "Weighted AUPRC",
            "AUPRC",
        ],
    )

    auroc_column = find_column(
        result,
        ["AUROC"],
    )

    if auprc_column is not None:
        result[
            "AUPRC gain from previous"
        ] = (
            pd.to_numeric(
                result[auprc_column],
                errors="coerce",
            )
            .diff()
        )

    if auroc_column is not None:
        result[
            "AUROC gain from previous"
        ] = (
            pd.to_numeric(
                result[auroc_column],
                errors="coerce",
            )
            .diff()
        )

    return result


def create_ablation_chart(
    dataframe: pd.DataFrame,
    metric_column: str,
    title: str,
    y_label: str,
    *,
    lower_is_better: bool = False,
) -> plt.Figure:
    configuration_column = find_column(
        dataframe,
        [
            "Configuration",
            "Feature configuration",
        ],
    )

    if configuration_column is None:
        raise ValueError(
            "Ablation configuration column was not found."
        )

    plot_data = dataframe[
        [
            configuration_column,
            metric_column,
        ]
    ].copy()

    plot_data[
        metric_column
    ] = pd.to_numeric(
        plot_data[metric_column],
        errors="coerce",
    )

    plot_data = plot_data.dropna()

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    bars = ax.bar(
        plot_data[
            configuration_column
        ],
        plot_data[
            metric_column
        ],
    )

    ax.set_title(title)
    ax.set_xlabel(
        "Feature configuration"
    )
    ax.set_ylabel(y_label)

    ax.tick_params(
        axis="x",
        rotation=28,
    )

    ax.grid(
        axis="y",
        alpha=0.3,
    )

    values = plot_data[
        metric_column
    ].to_numpy(
        dtype=float
    )

    if values.size > 0:
        minimum_value = float(
            np.min(values)
        )

        maximum_value = float(
            np.max(values)
        )

        value_span = (
            maximum_value
            - minimum_value
        )

        padding = max(
            value_span * 0.25,
            abs(maximum_value) * 0.015,
            0.0005,
        )

        lower_limit = max(
            0.0,
            minimum_value - padding,
        )

        upper_limit = (
            maximum_value + padding
        )

        ax.set_ylim(
            lower_limit,
            upper_limit,
        )

    for bar, value in zip(
        bars,
        values,
    ):
        ax.text(
            bar.get_x()
            + bar.get_width() / 2,
            value,
            f"{value:.4f}",
            ha="center",
            va="bottom",
        )

    direction_text = (
        "Lower is better"
        if lower_is_better
        else "Higher is better"
    )

    ax.text(
        0.99,
        0.02,
        direction_text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        alpha=0.7,
    )

    fig.tight_layout()

    return fig


def create_relative_gain_chart(
    dataframe: pd.DataFrame,
) -> plt.Figure | None:
    configuration_column = find_column(
        dataframe,
        [
            "Configuration",
            "Feature configuration",
        ],
    )

    auprc_column = find_column(
        dataframe,
        [
            "Weighted AUPRC",
            "AUPRC",
        ],
    )

    auroc_column = find_column(
        dataframe,
        ["AUROC"],
    )

    if (
        configuration_column is None
        or auprc_column is None
        or auroc_column is None
    ):
        return None

    auprc_values = pd.to_numeric(
        dataframe[auprc_column],
        errors="coerce",
    )

    auroc_values = pd.to_numeric(
        dataframe[auroc_column],
        errors="coerce",
    )

    if (
        auprc_values.isna().all()
        or auroc_values.isna().all()
    ):
        return None

    baseline_auprc = float(
        auprc_values.iloc[0]
    )

    baseline_auroc = float(
        auroc_values.iloc[0]
    )

    relative_auprc_gain = (
        100
        * (
            auprc_values
            - baseline_auprc
        )
        / max(
            abs(baseline_auprc),
            1e-12,
        )
    )

    relative_auroc_gain = (
        100
        * (
            auroc_values
            - baseline_auroc
        )
        / max(
            abs(baseline_auroc),
            1e-12,
        )
    )

    x_positions = np.arange(
        len(dataframe)
    )

    bar_width = 0.36

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.bar(
        x_positions
        - bar_width / 2,
        relative_auroc_gain,
        width=bar_width,
        label="Relative AUROC gain",
    )

    ax.bar(
        x_positions
        + bar_width / 2,
        relative_auprc_gain,
        width=bar_width,
        label="Relative AUPRC gain",
    )

    ax.axhline(
        0.0,
        linewidth=1,
    )

    ax.set_xticks(
        x_positions
    )

    ax.set_xticklabels(
        dataframe[
            configuration_column
        ],
        rotation=28,
    )

    ax.set_title(
        "Performance Gain from Incremental CAMUF Features"
    )

    ax.set_ylabel(
        "Improvement over uncertainty-only model (%)"
    )

    ax.grid(
        axis="y",
        alpha=0.3,
    )

    ax.legend()

    fig.tight_layout()

    return fig


def style_ablation_table(
    dataframe: pd.DataFrame,
) -> Any:
    numeric_columns = (
        dataframe.select_dtypes(
            include=[np.number]
        )
        .columns
        .tolist()
    )

    format_map = {
        column: "{:.6f}"
        for column in numeric_columns
    }

    feature_count_column = find_column(
        dataframe,
        ["Feature count"],
    )

    if feature_count_column is not None:
        format_map[
            feature_count_column
        ] = "{:.0f}"

    styled_table = dataframe.style.format(
        format_map,
        na_rep="—",
    )

    higher_is_better = [
        column
        for column in [
            find_column(
                dataframe,
                ["AUROC"],
            ),
            find_column(
                dataframe,
                [
                    "Weighted AUPRC",
                    "AUPRC",
                ],
            ),
        ]
        if column is not None
    ]

    lower_is_better = [
        column
        for column in [
            find_column(
                dataframe,
                [
                    "Brier score",
                    "Brier Score",
                ],
            ),
            find_column(
                dataframe,
                ["ECE"],
            ),
            find_column(
                dataframe,
                [
                    "Log loss",
                    "Log Loss",
                ],
            ),
        ]
        if column is not None
    ]

    if higher_is_better:
        styled_table = (
            styled_table.highlight_max(
                subset=higher_is_better,
                color="#d9ead3",
            )
        )

    if lower_is_better:
        styled_table = (
            styled_table.highlight_min(
                subset=lower_is_better,
                color="#d9ead3",
            )
        )

    return styled_table


def get_best_configuration(
    dataframe: pd.DataFrame,
    metric_candidates: list[str],
    *,
    lower_is_better: bool = False,
) -> tuple[str, float] | None:
    configuration_column = find_column(
        dataframe,
        [
            "Configuration",
            "Feature configuration",
        ],
    )

    metric_column = find_column(
        dataframe,
        metric_candidates,
    )

    if (
        configuration_column is None
        or metric_column is None
    ):
        return None

    numeric_values = pd.to_numeric(
        dataframe[metric_column],
        errors="coerce",
    )

    if not numeric_values.notna().any():
        return None

    if lower_is_better:
        best_index = (
            numeric_values.idxmin()
        )
    else:
        best_index = (
            numeric_values.idxmax()
        )

    best_configuration = str(
        dataframe.loc[
            best_index,
            configuration_column,
        ]
    )

    best_value = float(
        numeric_values.loc[
            best_index
        ]
    )

    return (
        best_configuration,
        best_value,
    )


def image_download_button(
    image_path: Path,
    key: str,
) -> None:
    with image_path.open(
        "rb"
    ) as file:
        image_bytes = file.read()

    mime_lookup = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }

    mime_type = mime_lookup.get(
        image_path.suffix.lower(),
        "application/octet-stream",
    )

    st.download_button(
        label="Download figure",
        data=image_bytes,
        file_name=image_path.name,
        mime=mime_type,
        key=key,
    )


# =========================================================
# Load ablation results
# =========================================================

ablation_path = first_existing_path(
    ABLATION_CANDIDATES
)

if ablation_path is not None:
    ablation_df = load_csv(
        ablation_path
    )
else:
    ablation_df = None


# =========================================================
# Resolve gallery figures
# =========================================================

resolved_figures = []

for metadata in FIGURE_METADATA:
    resolved_path = locate_figure(
        metadata["candidates"]
    )

    if resolved_path is not None:
        resolved_item = dict(
            metadata
        )

        resolved_item[
            "path"
        ] = resolved_path

        resolved_figures.append(
            resolved_item
        )


known_paths = {
    item["path"].resolve()
    for item in resolved_figures
}


additional_images = []

for image_path in discover_all_images(
    FIGURE_DIR
):
    if (
        image_path.resolve()
        not in known_paths
    ):
        additional_images.append(
            {
                "number": None,
                "title": (
                    image_path.stem
                    .replace("_", " ")
                    .title()
                ),
                "category":
                    "Additional Figure",
                "keywords": [
                    "additional",
                    image_path.stem,
                ],
                "caption": (
                    "Additional project figure found in the "
                    "final-report figure directory."
                ),
                "presentation_note": (
                    "Review the figure content and filename before "
                    "using it in the final report."
                ),
                "path":
                    image_path,
            }
        )

resolved_figures.extend(
    additional_images
)


# =========================================================
# Header
# =========================================================

st.title(
    "🧪 Ablation Study and Publication Gallery"
)

st.write(
    """
    This page explains which CAMUF feature groups contribute to
    segmentation-error detection and provides a central gallery of
    publication-quality project figures.
    """
)

st.info(
    """
    The ablation study was conducted on the validation cohort to
    analyze feature contributions. Final performance claims should
    rely on the held-out test results shown on the Quantitative
    Results page.
    """
)


# =========================================================
# Tabs
# =========================================================

(
    ablation_tab,
    feature_groups_tab,
    gallery_tab,
) = st.tabs(
    [
        "Ablation Results",
        "Feature-Group Explanation",
        "Publication Gallery",
    ]
)


# =========================================================
# Ablation results
# =========================================================

with ablation_tab:
    st.subheader(
        "Incremental CAMUF Feature Ablation"
    )

    if ablation_df is None:
        st.warning(
            """
            The CAMUF ablation CSV file was not found in the final
            results or evaluation directory.
            """
        )

        st.code(
            str(
                ABLATION_CANDIDATES[0]
            ),
            language=None,
        )

    else:
        ablation_with_gains = (
            calculate_incremental_gains(
                ablation_df
            )
        )

        st.dataframe(
            style_ablation_table(
                ablation_with_gains
            ),
            use_container_width=True,
            hide_index=True,
        )

        best_auprc = get_best_configuration(
            ablation_df,
            [
                "Weighted AUPRC",
                "AUPRC",
            ],
        )

        best_auroc = get_best_configuration(
            ablation_df,
            ["AUROC"],
        )

        best_brier = get_best_configuration(
            ablation_df,
            [
                "Brier score",
                "Brier Score",
            ],
            lower_is_better=True,
        )

        best_ece = get_best_configuration(
            ablation_df,
            ["ECE"],
            lower_is_better=True,
        )

        summary_columns = st.columns(4)

        if best_auprc is not None:
            best_auprc_name = (
                best_auprc[0]
            )

            best_auprc_value = (
                best_auprc[1]
            )

            summary_columns[0].metric(
                "Best validation AUPRC",
                f"{best_auprc_value:.4f}",
            )

            summary_columns[0].caption(
                best_auprc_name
            )
        else:
            summary_columns[0].metric(
                "Best validation AUPRC",
                "—",
            )

        if best_auroc is not None:
            best_auroc_name = (
                best_auroc[0]
            )

            best_auroc_value = (
                best_auroc[1]
            )

            summary_columns[1].metric(
                "Best validation AUROC",
                f"{best_auroc_value:.4f}",
            )

            summary_columns[1].caption(
                best_auroc_name
            )
        else:
            summary_columns[1].metric(
                "Best validation AUROC",
                "—",
            )

        if best_brier is not None:
            best_brier_name = (
                best_brier[0]
            )

            best_brier_value = (
                best_brier[1]
            )

            summary_columns[2].metric(
                "Lowest Brier score",
                f"{best_brier_value:.6f}",
            )

            summary_columns[2].caption(
                best_brier_name
            )
        else:
            summary_columns[2].metric(
                "Lowest Brier score",
                "—",
            )

        if best_ece is not None:
            best_ece_name = (
                best_ece[0]
            )

            best_ece_value = (
                best_ece[1]
            )

            summary_columns[3].metric(
                "Lowest ECE",
                f"{best_ece_value:.6f}",
            )

            summary_columns[3].caption(
                best_ece_name
            )
        else:
            summary_columns[3].metric(
                "Lowest ECE",
                "—",
            )

        auprc_column = find_column(
            ablation_df,
            [
                "Weighted AUPRC",
                "AUPRC",
            ],
        )

        auroc_column = find_column(
            ablation_df,
            ["AUROC"],
        )

        chart_columns = st.columns(2)

        with chart_columns[0]:
            if auprc_column is not None:
                auprc_figure = (
                    create_ablation_chart(
                        dataframe=ablation_df,
                        metric_column=(
                            auprc_column
                        ),
                        title=(
                            "CAMUF Feature Ablation: "
                            "Precision–Recall Performance"
                        ),
                        y_label=(
                            "Weighted AUPRC"
                        ),
                    )
                )

                st.pyplot(
                    auprc_figure,
                    clear_figure=True,
                    use_container_width=True,
                )
            else:
                st.info(
                    "No AUPRC column was found."
                )

        with chart_columns[1]:
            if auroc_column is not None:
                auroc_figure = (
                    create_ablation_chart(
                        dataframe=ablation_df,
                        metric_column=(
                            auroc_column
                        ),
                        title=(
                            "CAMUF Feature Ablation: "
                            "Global Ranking Performance"
                        ),
                        y_label="AUROC",
                    )
                )

                st.pyplot(
                    auroc_figure,
                    clear_figure=True,
                    use_container_width=True,
                )
            else:
                st.info(
                    "No AUROC column was found."
                )

        relative_gain_figure = (
            create_relative_gain_chart(
                ablation_df
            )
        )

        if relative_gain_figure is not None:
            st.pyplot(
                relative_gain_figure,
                clear_figure=True,
                use_container_width=True,
            )

        st.markdown(
            """
            ### Main findings

            - The three calibrated uncertainty probabilities already
              provide strong error-detection performance.
            - Adding reference confidence alone provides limited
              AUPRC improvement.
            - Disagreement features capture differences between the
              baseline methods.
            - Boundary proximity improves rare-error identification
              because many segmentation failures occur around tumor
              borders.
            - Local-context features produce the largest AUPRC gain,
              showing that neighboring pixels provide useful evidence.
            - The complete model retains strong AUPRC, Brier, ECE,
              and log-loss performance using all thirteen features.
            """
        )

        csv_bytes = (
            ablation_with_gains
            .to_csv(index=False)
            .encode("utf-8")
        )

        download_filename = (
            ablation_path.name
            if ablation_path
            is not None
            else "camuf_ablation_results.csv"
        )

        st.download_button(
            "Download ablation results",
            data=csv_bytes,
            file_name=download_filename,
            mime="text/csv",
        )


# =========================================================
# Feature-group explanations
# =========================================================

with feature_groups_tab:
    st.subheader(
        "What Is Added at Each Ablation Stage?"
    )

    explanation_df = pd.DataFrame(
        FEATURE_GROUP_EXPLANATIONS
    )

    st.dataframe(
        explanation_df,
        use_container_width=True,
        hide_index=True,
    )

    for item in FEATURE_GROUP_EXPLANATIONS:
        configuration_name = (
            item["Configuration"]
        )

        feature_count = int(
            item["Features"]
        )

        explanation = (
            item["Explanation"]
        )

        st.markdown(
            f"""
            <div style="
                border-left: 5px solid #687d9b;
                border-radius: 8px;
                padding: 14px 18px;
                margin: 9px 0;
                background: rgba(110, 135, 165, 0.08);
            ">
                <div style="
                    font-size: 1.05rem;
                    font-weight: 700;
                ">
                    {configuration_name}
                </div>
                <div style="
                    font-size: 0.85rem;
                    opacity: 0.72;
                    margin-top: 2px;
                ">
                    {feature_count} total features
                </div>
                <div style="
                    margin-top: 6px;
                ">
                    {explanation}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        ### Why AUPRC is the primary ablation metric

        Segmentation-error pixels represent only a small proportion
        of all evaluated pixels. AUROC can remain high even when a
        method generates many false-positive alerts.

        AUPRC is more sensitive to whether an added feature helps
        identify true segmentation errors while maintaining useful
        precision on this rare class.
        """
    )

    st.markdown(
        """
        ### Practical conclusion

        Boundary and local-context features are important because
        segmentation errors are spatially structured. An error is
        rarely an isolated statistical event; it often forms part of
        an uncertain boundary or a locally inconsistent region.
        """
    )


# =========================================================
# Publication gallery
# =========================================================

with gallery_tab:
    st.subheader(
        "Publication Figure Gallery"
    )

    if not resolved_figures:
        st.warning(
            f"No image files were found in {FIGURE_DIR}."
        )

    else:
        category_options = sorted(
            {
                item["category"]
                for item in resolved_figures
            }
        )

        selected_categories = (
            st.multiselect(
                "Filter by category",
                category_options,
                default=category_options,
            )
        )

        search_text = st.text_input(
            "Search figures",
            placeholder=(
                "Examples: calibration, AUPRC, clinical, "
                "uncertainty..."
            ),
        )

        normalized_search = (
            normalize_text(
                search_text
            )
        )

        filtered_figures = []

        for item in resolved_figures:
            if (
                item["category"]
                not in selected_categories
            ):
                continue

            searchable_text = " ".join(
                [
                    str(item["title"]),
                    str(item["caption"]),
                    str(item["category"]),
                    " ".join(
                        item.get(
                            "keywords",
                            [],
                        )
                    ),
                    item["path"].name,
                ]
            )

            normalized_content = (
                normalize_text(
                    searchable_text
                )
            )

            if (
                normalized_search
                and normalized_search
                not in normalized_content
            ):
                continue

            filtered_figures.append(
                item
            )

        gallery_summary_columns = (
            st.columns(3)
        )

        gallery_summary_columns[0].metric(
            "Available figures",
            len(resolved_figures),
        )

        gallery_summary_columns[1].metric(
            "Currently displayed",
            len(filtered_figures),
        )

        gallery_summary_columns[2].metric(
            "Categories",
            len(category_options),
        )

        view_mode = st.radio(
            "Gallery layout",
            [
                "Cards",
                "Focused viewer",
            ],
            horizontal=True,
        )

        if not filtered_figures:
            st.info(
                """
                No figures match the current category and search
                filters.
                """
            )

        elif view_mode == "Cards":
            number_of_columns = st.slider(
                "Figures per row",
                min_value=2,
                max_value=4,
                value=3,
                step=1,
            )

            for start_index in range(
                0,
                len(filtered_figures),
                number_of_columns,
            ):
                row_items = filtered_figures[
                    start_index:
                    start_index
                    + number_of_columns
                ]

                columns = st.columns(
                    number_of_columns
                )

                for item_index, (
                    column,
                    item,
                ) in enumerate(
                    zip(
                        columns,
                        row_items,
                    )
                ):
                    with column:
                        if (
                            item["number"]
                            is not None
                        ):
                            figure_label = (
                                f"Figure "
                                f"{item['number']}"
                            )
                        else:
                            figure_label = (
                                "Additional Figure"
                            )

                        st.markdown(
                            f"### {figure_label}"
                        )

                        st.markdown(
                            f"**{item['title']}**"
                        )

                        st.image(
                            str(item["path"]),
                            use_container_width=True,
                        )

                        st.caption(
                            item["caption"]
                        )

                        with st.expander(
                            "Figure interpretation"
                        ):
                            st.write(
                                item[
                                    "presentation_note"
                                ]
                            )

                            st.code(
                                item["path"].name,
                                language=None,
                            )

                        download_key = (
                            "gallery_download_"
                            + str(
                                start_index
                            )
                            + "_"
                            + str(
                                item_index
                            )
                            + "_"
                            + item["path"].name
                        )

                        image_download_button(
                            item["path"],
                            download_key,
                        )

        else:
            figure_labels = []
            figure_lookup = {}

            for item_index, item in enumerate(
                filtered_figures
            ):
                if (
                    item["number"]
                    is not None
                ):
                    figure_number = (
                        f"Figure "
                        f"{item['number']}"
                    )
                else:
                    figure_number = (
                        "Additional"
                    )

                label = (
                    f"{figure_number} — "
                    f"{item['title']} "
                    f"[{item_index + 1}]"
                )

                figure_labels.append(
                    label
                )

                figure_lookup[
                    label
                ] = item

            selected_label = st.selectbox(
                "Select figure",
                figure_labels,
            )

            selected_item = figure_lookup[
                selected_label
            ]

            st.markdown(
                f"## {selected_label}"
            )

            st.image(
                str(
                    selected_item["path"]
                ),
                use_container_width=True,
            )

            information_columns = (
                st.columns(2)
            )

            with information_columns[0]:
                st.markdown(
                    "### Figure caption"
                )

                st.write(
                    selected_item[
                        "caption"
                    ]
                )

            with information_columns[1]:
                st.markdown(
                    "### Interpretation"
                )

                st.write(
                    selected_item[
                        "presentation_note"
                    ]
                )

            detail_table = pd.DataFrame(
                [
                    {
                        "Property":
                            "Category",
                        "Value":
                            selected_item[
                                "category"
                            ],
                    },
                    {
                        "Property":
                            "Filename",
                        "Value":
                            selected_item[
                                "path"
                            ].name,
                    },
                    {
                        "Property":
                            "File type",
                        "Value":
                            selected_item[
                                "path"
                            ].suffix.lower(),
                    },
                ]
            )

            st.dataframe(
                detail_table,
                use_container_width=True,
                hide_index=True,
            )

            image_download_button(
                selected_item["path"],
                "focused_figure_download",
            )


# =========================================================
# Final caption
# =========================================================

st.caption(
    """
    The gallery discovers publication figures from the configured
    final-report directory. Missing recognized figures are skipped,
    and additional image files are included automatically.
    """
)

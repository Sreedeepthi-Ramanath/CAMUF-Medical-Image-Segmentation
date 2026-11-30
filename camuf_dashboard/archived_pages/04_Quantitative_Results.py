from __future__ import annotations

import json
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
    page_title="Quantitative Results",
    page_icon="📈",
    layout="wide",
)


# =========================================================
# Candidate result files
# =========================================================

METHOD_COMPARISON_CANDIDATES = [
    EVALUATION_DIR
    / "uncertainty_method_comparison.csv",
    FINAL_RESULTS_DIR
    / "uncertainty_method_comparison.csv",
]

PR_SUMMARY_CANDIDATES = [
    FINAL_RESULTS_DIR
    / "full_test_precision_recall_summary.csv",
    EVALUATION_DIR
    / "full_test_precision_recall_summary.csv",
]

CALIBRATION_SUMMARY_CANDIDATES = [
    FINAL_RESULTS_DIR
    / "full_test_calibration_comparison.csv",
    EVALUATION_DIR
    / "full_test_calibration_comparison.csv",
]

FIXED_FPR_CANDIDATES = [
    FINAL_RESULTS_DIR
    / "sensitivity_at_fixed_false_positive_rates.csv",
    EVALUATION_DIR
    / "sensitivity_at_fixed_false_positive_rates.csv",
]

ROC_SUMMARY_CANDIDATES = [
    FINAL_RESULTS_DIR
    / "full_test_roc_summary.csv",
    EVALUATION_DIR
    / "full_test_roc_summary.csv",
]

ABLATION_CANDIDATES = [
    FINAL_RESULTS_DIR
    / "camuf_feature_ablation_results.csv",
    EVALUATION_DIR
    / "camuf_feature_ablation_results.csv",
]

CAMUF_EXACT_JSON_CANDIDATES = [
    FINAL_RESULTS_DIR
    / "camuf_mlp_exact_metrics.json",
    FINAL_RESULTS_DIR
    / "camuf_mlp_final_test_summary.json",
    EVALUATION_DIR
    / "camuf_mlp_exact_metrics.json",
    EVALUATION_DIR
    / "camuf_mlp_final_test_summary.json",
]

VALIDATION_COMPARISON_CANDIDATES = [
    EVALUATION_DIR
    / "camuf_lr_validation_comparison.csv",
    EVALUATION_DIR
    / "camuf_mlp_validation_comparison.csv",
]

FIGURE_CANDIDATES = {
    "Precision–Recall comparison": [
        FIGURE_DIR
        / "figure_10_precision_recall_comparison.png",
        FIGURE_DIR
        / "figure_10b_precision_recall_zoomed.png",
    ],
    "ROC comparison": [
        FIGURE_DIR
        / "figure_11_roc_comparison.png",
        FIGURE_DIR
        / "figure_11b_roc_low_false_positive_region.png",
    ],
    "Calibration comparison": [
        FIGURE_DIR
        / "figure_13_reliability_comparison.png",
        FIGURE_DIR
        / "figure_13b_reliability_comparison_zoomed.png",
        FIGURE_DIR
        / "figure_13c_calibration_metric_comparison.png",
    ],
    "Clinical review efficiency": [
        FIGURE_DIR
        / "figure_04_error_capture_vs_review_coverage.png",
        FIGURE_DIR
        / "figure_4_error_capture_vs_review_coverage.png",
    ],
    "Final performance summary": [
        FIGURE_DIR
        / "figure_07_camuf_final_performance.png",
        FIGURE_DIR
        / "figure_7_camuf_final_performance.png",
    ],
}


# =========================================================
# Data-loading helpers
# =========================================================

@st.cache_data(show_spinner=False)
def load_csv(
    path: Path,
) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_json(
    path: Path,
) -> dict[str, Any]:
    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def first_existing_path(
    candidates: list[Path],
) -> Path | None:
    for path in candidates:
        if path.exists():
            return path

    return None


def all_existing_paths(
    candidates: list[Path],
) -> list[Path]:
    return [
        path
        for path in candidates
        if path.exists()
    ]


def normalize_column_name(
    name: str,
) -> str:
    return (
        name.strip()
        .lower()
        .replace("–", "-")
        .replace("—", "-")
        .replace("_", " ")
        .replace("-", " ")
        .replace("/", " ")
    )


def find_column(
    dataframe: pd.DataFrame,
    possible_names: list[str],
) -> str | None:
    normalized_lookup = {
        normalize_column_name(column):
            column
        for column in dataframe.columns
    }

    for possible_name in possible_names:
        normalized_name = normalize_column_name(
            possible_name
        )

        if normalized_name in normalized_lookup:
            return normalized_lookup[
                normalized_name
            ]

    return None


def standardize_method_name(
    method_name: Any,
) -> str:
    text = str(method_name).strip()

    replacements = {
        "mc_dropout": "MC Dropout",
        "mc dropout": "MC Dropout",
        "tta": "TTA",
        "deep_ensemble": "Deep Ensemble",
        "deep ensemble": "Deep Ensemble",
        "camuf_lr": "CAMUF-LR",
        "camuf-lr": "CAMUF-LR",
        "camuf lr": "CAMUF-LR",
        "camuf_mlp": "CAMUF-MLP",
        "camuf-mlp": "CAMUF-MLP",
        "camuf mlp": "CAMUF-MLP",
    }

    return replacements.get(
        text.lower(),
        text,
    )


def format_metric_value(
    value: Any,
    digits: int = 4,
) -> str:
    try:
        numeric_value = float(value)
    except (
        TypeError,
        ValueError,
    ):
        return "—"

    if not np.isfinite(numeric_value):
        return "—"

    return f"{numeric_value:.{digits}f}"


def metric_from_json(
    data: dict[str, Any],
    possible_keys: list[str],
) -> float | None:
    normalized_data = {
        normalize_column_name(key):
            value
        for key, value in data.items()
    }

    for possible_key in possible_keys:
        normalized_key = normalize_column_name(
            possible_key
        )

        if normalized_key in normalized_data:
            try:
                return float(
                    normalized_data[
                        normalized_key
                    ]
                )
            except (
                TypeError,
                ValueError,
            ):
                return None

    return None


def dataframe_download_button(
    dataframe: pd.DataFrame,
    label: str,
    filename: str,
) -> None:
    csv_data = dataframe.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label=label,
        data=csv_data,
        file_name=filename,
        mime="text/csv",
    )


def json_download_button(
    data: dict[str, Any],
    label: str,
    filename: str,
) -> None:
    encoded = json.dumps(
        data,
        indent=2,
    ).encode("utf-8")

    st.download_button(
        label=label,
        data=encoded,
        file_name=filename,
        mime="application/json",
    )


# =========================================================
# Table styling
# =========================================================

def style_comparison_table(
    dataframe: pd.DataFrame,
) -> Any:
    styled = dataframe.style

    higher_is_better_candidates = [
        "Mean Dice",
        "Global AUROC",
        "Regional AUROC",
        "AUROC",
        "AUPRC",
        "Weighted AUPRC",
        "Calibrated AUROC",
        "Error/Correct Ratio",
        "Error/correct separation",
        "Sensitivity",
        "Specificity",
    ]

    lower_is_better_candidates = [
        "Brier score",
        "Brier Score",
        "ECE",
        "Log loss",
        "Log Loss",
        "Error Rate",
    ]

    higher_columns = [
        column
        for column in higher_is_better_candidates
        if column in dataframe.columns
    ]

    lower_columns = [
        column
        for column in lower_is_better_candidates
        if column in dataframe.columns
    ]

    numeric_columns = dataframe.select_dtypes(
        include=[np.number]
    ).columns.tolist()

    format_map = {
        column: "{:.6f}"
        for column in numeric_columns
    }

    styled = styled.format(
        format_map,
        na_rep="—",
    )

    if higher_columns:
        styled = styled.highlight_max(
            subset=higher_columns,
            color="#d9ead3",
        )

    if lower_columns:
        styled = styled.highlight_min(
            subset=lower_columns,
            color="#d9ead3",
        )

    return styled


# =========================================================
# Build a unified comparison table
# =========================================================

def build_unified_comparison_table(
    method_table: pd.DataFrame | None,
    pr_table: pd.DataFrame | None,
    calibration_table: pd.DataFrame | None,
    roc_table: pd.DataFrame | None,
    exact_json: dict[str, Any] | None,
) -> pd.DataFrame:
    rows: dict[str, dict[str, Any]] = {}

    def ensure_method(
        method_name: Any,
    ) -> dict[str, Any]:
        standardized = standardize_method_name(
            method_name
        )

        if standardized not in rows:
            rows[standardized] = {
                "Method": standardized,
            }

        return rows[standardized]

    if method_table is not None:
        method_column = find_column(
            method_table,
            [
                "Method",
                "method",
            ],
        )

        if method_column is not None:
            for _, row in method_table.iterrows():
                target = ensure_method(
                    row[method_column]
                )

                mappings = {
                    "Mean Dice": [
                        "Mean Dice",
                        "mean dice",
                    ],
                    "Global AUROC": [
                        "Global AUROC",
                        "AUROC",
                    ],
                    "Regional AUROC": [
                        "Regional AUROC",
                    ],
                    "Error Rate": [
                        "Error Rate",
                    ],
                    "Uncertainty on Errors": [
                        "Uncertainty on Errors",
                    ],
                    "Uncertainty on Correct": [
                        "Uncertainty on Correct",
                    ],
                    "Error/Correct Ratio": [
                        "Error/Correct Ratio",
                    ],
                }

                for output_name, candidates in (
                    mappings.items()
                ):
                    source_column = find_column(
                        method_table,
                        candidates,
                    )

                    if source_column is not None:
                        target[output_name] = (
                            row[source_column]
                        )

    if pr_table is not None:
        method_column = find_column(
            pr_table,
            ["Method"],
        )

        auprc_column = find_column(
            pr_table,
            [
                "Full-test approximate AUPRC",
                "Weighted AUPRC",
                "AUPRC",
            ],
        )

        if (
            method_column is not None
            and auprc_column is not None
        ):
            for _, row in pr_table.iterrows():
                target = ensure_method(
                    row[method_column]
                )

                target["AUPRC"] = row[
                    auprc_column
                ]

    if calibration_table is not None:
        method_column = find_column(
            calibration_table,
            ["Method"],
        )

        ece_column = find_column(
            calibration_table,
            ["ECE"],
        )

        brier_column = find_column(
            calibration_table,
            [
                "Approximate Brier score",
                "Brier score",
            ],
        )

        if method_column is not None:
            for _, row in (
                calibration_table.iterrows()
            ):
                target = ensure_method(
                    row[method_column]
                )

                if ece_column is not None:
                    target["ECE"] = row[
                        ece_column
                    ]

                if brier_column is not None:
                    target["Brier score"] = row[
                        brier_column
                    ]

    if roc_table is not None:
        method_column = find_column(
            roc_table,
            ["Method"],
        )

        auroc_column = find_column(
            roc_table,
            [
                "Approximate full-test AUROC",
                "AUROC",
            ],
        )

        if (
            method_column is not None
            and auroc_column is not None
        ):
            for _, row in roc_table.iterrows():
                target = ensure_method(
                    row[method_column]
                )

                target["AUROC"] = row[
                    auroc_column
                ]

    if exact_json is not None:
        target = ensure_method(
            exact_json.get(
                "method",
                "CAMUF-MLP",
            )
        )

        exact_auroc = metric_from_json(
            exact_json,
            [
                "exact_auroc",
                "auroc",
            ],
        )

        exact_auprc = metric_from_json(
            exact_json,
            [
                "exact_auprc",
                "weighted_auprc",
                "auprc",
            ],
        )

        exact_brier = metric_from_json(
            exact_json,
            [
                "brier_score",
                "brier",
            ],
        )

        exact_ece = metric_from_json(
            exact_json,
            ["ece"],
        )

        if exact_auroc is not None:
            target["AUROC"] = exact_auroc

        if exact_auprc is not None:
            target["AUPRC"] = exact_auprc

        if exact_brier is not None:
            target["Brier score"] = exact_brier

        if exact_ece is not None:
            target["ECE"] = exact_ece

    if not rows:
        return pd.DataFrame()

    result = pd.DataFrame(
        rows.values()
    )

    preferred_order = [
        "MC Dropout",
        "TTA",
        "Deep Ensemble",
        "CAMUF-LR",
        "CAMUF-MLP",
    ]

    order_lookup = {
        method: index
        for index, method in enumerate(
            preferred_order
        )
    }

    result["_order"] = (
        result["Method"]
        .map(order_lookup)
        .fillna(len(preferred_order))
    )

    result = (
        result
        .sort_values("_order")
        .drop(columns="_order")
        .reset_index(drop=True)
    )

    return result


# =========================================================
# Chart helpers
# =========================================================

def make_metric_bar_chart(
    dataframe: pd.DataFrame,
    metric_column: str,
    title: str,
    y_label: str,
    *,
    higher_is_better: bool = True,
) -> plt.Figure:
    plot_data = (
        dataframe[
            [
                "Method",
                metric_column,
            ]
        ]
        .dropna()
        .copy()
    )

    fig, ax = plt.subplots(
        figsize=(8.5, 5.5)
    )

    bars = ax.bar(
        plot_data["Method"],
        plot_data[metric_column],
    )

    ax.set_title(title)
    ax.set_ylabel(y_label)
    ax.set_xlabel("Method")
    ax.grid(
        axis="y",
        alpha=0.3,
    )

    metric_values = plot_data[
        metric_column
    ].to_numpy(
        dtype=float
    )

    if metric_values.size > 0:
        minimum = float(
            np.min(metric_values)
        )

        maximum = float(
            np.max(metric_values)
        )

        difference = maximum - minimum

        padding = max(
            difference * 0.25,
            abs(maximum) * 0.02,
            0.001,
        )

        lower_limit = max(
            0.0,
            minimum - padding,
        )

        upper_limit = maximum + padding

        ax.set_ylim(
            lower_limit,
            upper_limit,
        )

    for bar, value in zip(
        bars,
        metric_values,
    ):
        ax.text(
            bar.get_x()
            + bar.get_width() / 2,
            value,
            f"{value:.4f}",
            ha="center",
            va="bottom",
        )

    direction = (
        "Higher is better"
        if higher_is_better
        else "Lower is better"
    )

    ax.text(
        0.99,
        0.02,
        direction,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        alpha=0.7,
    )

    fig.tight_layout()

    return fig


# =========================================================
# Load available results
# =========================================================

method_comparison_path = first_existing_path(
    METHOD_COMPARISON_CANDIDATES
)

pr_summary_path = first_existing_path(
    PR_SUMMARY_CANDIDATES
)

calibration_summary_path = first_existing_path(
    CALIBRATION_SUMMARY_CANDIDATES
)

fixed_fpr_path = first_existing_path(
    FIXED_FPR_CANDIDATES
)

roc_summary_path = first_existing_path(
    ROC_SUMMARY_CANDIDATES
)

ablation_path = first_existing_path(
    ABLATION_CANDIDATES
)

exact_json_path = first_existing_path(
    CAMUF_EXACT_JSON_CANDIDATES
)

validation_paths = all_existing_paths(
    VALIDATION_COMPARISON_CANDIDATES
)


method_table = (
    load_csv(method_comparison_path)
    if method_comparison_path is not None
    else None
)

pr_table = (
    load_csv(pr_summary_path)
    if pr_summary_path is not None
    else None
)

calibration_table = (
    load_csv(calibration_summary_path)
    if calibration_summary_path is not None
    else None
)

fixed_fpr_table = (
    load_csv(fixed_fpr_path)
    if fixed_fpr_path is not None
    else None
)

roc_table = (
    load_csv(roc_summary_path)
    if roc_summary_path is not None
    else None
)

ablation_table = (
    load_csv(ablation_path)
    if ablation_path is not None
    else None
)

exact_metrics = (
    load_json(exact_json_path)
    if exact_json_path is not None
    else None
)

validation_tables = [
    (
        path,
        load_csv(path),
    )
    for path in validation_paths
]


unified_table = (
    build_unified_comparison_table(
        method_table=method_table,
        pr_table=pr_table,
        calibration_table=(
            calibration_table
        ),
        roc_table=roc_table,
        exact_json=exact_metrics,
    )
)


# =========================================================
# Header
# =========================================================

st.title(
    "📈 Quantitative Results"
)

st.write(
    """
    This page summarizes segmentation quality, uncertainty-based
    error detection, probability calibration, and clinical review
    efficiency. Unlike the slice-level results shown on the comparison
    page, the primary results here use the complete held-out test
    cohort.
    """
)

st.info(
    """
    **AUPRC is especially important in this project** because true
    segmentation-error pixels are rare. AUROC measures overall ranking
    quality, while AUPRC more directly measures how accurately the
    system identifies the small error class.
    """
)


# =========================================================
# Result-file status
# =========================================================

with st.expander(
    "Loaded result resources",
    expanded=False,
):
    resource_rows = [
        {
            "Resource":
                "Baseline method comparison",
            "Path":
                str(method_comparison_path)
                if method_comparison_path
                else "Not found",
            "Available":
                method_comparison_path
                is not None,
        },
        {
            "Resource":
                "Precision–recall summary",
            "Path":
                str(pr_summary_path)
                if pr_summary_path
                else "Not found",
            "Available":
                pr_summary_path is not None,
        },
        {
            "Resource":
                "Calibration summary",
            "Path":
                str(
                    calibration_summary_path
                )
                if calibration_summary_path
                else "Not found",
            "Available":
                calibration_summary_path
                is not None,
        },
        {
            "Resource":
                "Fixed-FPR sensitivity",
            "Path":
                str(fixed_fpr_path)
                if fixed_fpr_path
                else "Not found",
            "Available":
                fixed_fpr_path is not None,
        },
        {
            "Resource":
                "ROC summary",
            "Path":
                str(roc_summary_path)
                if roc_summary_path
                else "Not found",
            "Available":
                roc_summary_path is not None,
        },
        {
            "Resource":
                "Exact CAMUF metrics",
            "Path":
                str(exact_json_path)
                if exact_json_path
                else "Not found",
            "Available":
                exact_json_path is not None,
        },
    ]

    st.dataframe(
        pd.DataFrame(resource_rows),
        use_container_width=True,
        hide_index=True,
    )


# =========================================================
# Exact CAMUF summary cards
# =========================================================

st.subheader(
    "CAMUF-MLP Held-Out Test Summary"
)

if exact_metrics is not None:
    exact_auroc = metric_from_json(
        exact_metrics,
        [
            "exact_auroc",
            "auroc",
        ],
    )

    exact_auprc = metric_from_json(
        exact_metrics,
        [
            "exact_auprc",
            "weighted_auprc",
            "auprc",
        ],
    )

    total_pixels = metric_from_json(
        exact_metrics,
        ["total_pixels"],
    )

    total_errors = metric_from_json(
        exact_metrics,
        [
            "total_error_pixels",
            "total_errors",
        ],
    )

    error_rate = metric_from_json(
        exact_metrics,
        [
            "true_error_rate",
            "error_rate",
        ],
    )

    elapsed_minutes = metric_from_json(
        exact_metrics,
        ["elapsed_minutes"],
    )

    summary_columns = st.columns(6)

    summary_columns[0].metric(
        "Exact AUROC",
        format_metric_value(
            exact_auroc,
            4,
        ),
    )

    summary_columns[1].metric(
        "Exact AUPRC",
        format_metric_value(
            exact_auprc,
            4,
        ),
    )

    if total_pixels is not None:
        total_pixels_text = (
            f"{int(total_pixels):,}"
        )
    else:
        total_pixels_text = "—"

    summary_columns[2].metric(
        "Test pixels",
        total_pixels_text,
    )

    if total_errors is not None:
        total_errors_text = (
            f"{int(total_errors):,}"
        )
    else:
        total_errors_text = "—"

    summary_columns[3].metric(
        "Error pixels",
        total_errors_text,
    )

    if error_rate is not None:
        error_rate_text = (
            f"{100 * error_rate:.4f}%"
        )
    else:
        error_rate_text = "—"

    summary_columns[4].metric(
        "Error prevalence",
        error_rate_text,
    )

    if elapsed_minutes is not None:
        elapsed_text = (
            f"{elapsed_minutes:.2f} min"
        )
    else:
        elapsed_text = "—"

    summary_columns[5].metric(
        "Exact evaluation time",
        elapsed_text,
    )

else:
    st.warning(
        """
        The exact CAMUF full-test JSON file was not found.
        The page will use the available CSV summaries instead.
        """
    )


# =========================================================
# Main tabs
# =========================================================

(
    overview_tab,
    error_detection_tab,
    calibration_tab,
    clinical_tab,
    validation_tab,
    downloads_tab,
) = st.tabs(
    [
        "Overall Comparison",
        "Error Detection",
        "Calibration",
        "Clinical Operating Points",
        "Validation vs Test",
        "Downloads",
    ]
)


# =========================================================
# Overall comparison
# =========================================================

with overview_tab:
    st.subheader(
        "Unified Method Comparison"
    )

    if unified_table.empty:
        st.warning(
            """
            No comparison table could be assembled from the
            available result files.
            """
        )
    else:
        st.dataframe(
            style_comparison_table(
                unified_table
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown(
            """
            - **Mean Dice** evaluates tumor-segmentation quality.
            - **AUROC** evaluates global ranking of error pixels.
            - **AUPRC** focuses on the rare segmentation-error class.
            - **Brier score** evaluates probability accuracy.
            - **ECE** measures the gap between predicted and observed
              error probabilities.
            """
        )

        chart_metric_options = [
            column
            for column in [
                "Mean Dice",
                "Global AUROC",
                "AUROC",
                "AUPRC",
                "Brier score",
                "ECE",
                "Error/Correct Ratio",
            ]
            if column in unified_table.columns
        ]

        if chart_metric_options:
            selected_metric = st.selectbox(
                "Select metric to compare",
                chart_metric_options,
            )

            lower_is_better = (
                selected_metric
                in [
                    "Brier score",
                    "ECE",
                ]
            )

            metric_title = (
                f"{selected_metric} Comparison"
            )

            metric_figure = (
                make_metric_bar_chart(
                    dataframe=unified_table,
                    metric_column=(
                        selected_metric
                    ),
                    title=metric_title,
                    y_label=selected_metric,
                    higher_is_better=(
                        not lower_is_better
                    ),
                )
            )

            st.pyplot(
                metric_figure,
                clear_figure=True,
                use_container_width=True,
            )

        st.markdown(
            """
            ### Main interpretation

            The baseline methods already provide strong uncertainty
            rankings, but they respond to different sources of
            variation. CAMUF combines their complementary signals and
            improves precision–recall behavior for rare segmentation
            errors. The Deep Ensemble remains the strongest reference
            segmentation model, while CAMUF acts as a quality-assurance
            layer on top of it.
            """
        )


# =========================================================
# Error-detection tab
# =========================================================

with error_detection_tab:
    st.subheader(
        "Precision–Recall and ROC Performance"
    )

    if not unified_table.empty:
        available_error_metrics = [
            column
            for column in [
                "AUROC",
                "Global AUROC",
                "AUPRC",
            ]
            if column in unified_table.columns
        ]

        if available_error_metrics:
            error_chart_columns = st.columns(
                len(available_error_metrics)
            )

            for column, metric_name in zip(
                error_chart_columns,
                available_error_metrics,
            ):
                with column:
                    figure = (
                        make_metric_bar_chart(
                            dataframe=(
                                unified_table
                            ),
                            metric_column=(
                                metric_name
                            ),
                            title=metric_name,
                            y_label=metric_name,
                            higher_is_better=True,
                        )
                    )

                    st.pyplot(
                        figure,
                        clear_figure=True,
                        use_container_width=True,
                    )

    pr_figure_path = first_existing_path(
        FIGURE_CANDIDATES[
            "Precision–Recall comparison"
        ]
    )

    roc_figure_path = first_existing_path(
        FIGURE_CANDIDATES[
            "ROC comparison"
        ]
    )

    figure_columns = st.columns(2)

    with figure_columns[0]:
        if pr_figure_path is not None:
            st.image(
                str(pr_figure_path),
                caption=(
                    "Precision–Recall comparison "
                    "on the held-out test set"
                ),
                use_container_width=True,
            )
        else:
            st.info(
                "Precision–Recall figure not found."
            )

    with figure_columns[1]:
        if roc_figure_path is not None:
            st.image(
                str(roc_figure_path),
                caption=(
                    "ROC comparison on the "
                    "held-out test set"
                ),
                use_container_width=True,
            )
        else:
            st.info(
                "ROC comparison figure not found."
            )

    st.markdown(
        """
        ### How to interpret the results

        A curve closer to the upper-right area of the
        precision–recall plot is better. CAMUF achieved the strongest
        full-test AUPRC, showing that it identifies rare error pixels
        with fewer unnecessary alerts.

        The baseline methods may show slightly higher overall AUROC.
        This is not contradictory: AUROC summarizes ranking across all
        thresholds, whereas AUPRC is more sensitive to performance on
        the rare positive error class.
        """
    )


# =========================================================
# Calibration tab
# =========================================================

with calibration_tab:
    st.subheader(
        "Probability Calibration"
    )

    if calibration_table is not None:
        st.dataframe(
            style_comparison_table(
                calibration_table
            ),
            use_container_width=True,
            hide_index=True,
        )

        calibration_method_column = (
            find_column(
                calibration_table,
                ["Method"],
            )
        )

        calibration_metric_options = [
            column
            for column in [
                find_column(
                    calibration_table,
                    ["ECE"],
                ),
                find_column(
                    calibration_table,
                    [
                        "Approximate Brier score",
                        "Brier score",
                    ],
                ),
            ]
            if column is not None
        ]

        if (
            calibration_method_column
            is not None
            and calibration_metric_options
        ):
            temporary_table = (
                calibration_table.rename(
                    columns={
                        calibration_method_column:
                            "Method"
                    }
                )
            )

            metric_columns = st.columns(
                len(calibration_metric_options)
            )

            for column, source_metric in zip(
                metric_columns,
                calibration_metric_options,
            ):
                with column:
                    figure = (
                        make_metric_bar_chart(
                            dataframe=(
                                temporary_table
                            ),
                            metric_column=(
                                source_metric
                            ),
                            title=source_metric,
                            y_label=source_metric,
                            higher_is_better=False,
                        )
                    )

                    st.pyplot(
                        figure,
                        clear_figure=True,
                        use_container_width=True,
                    )

    else:
        st.warning(
            "Calibration summary CSV was not found."
        )

    calibration_figure_path = (
        first_existing_path(
            FIGURE_CANDIDATES[
                "Calibration comparison"
            ]
        )
    )

    if calibration_figure_path is not None:
        st.image(
            str(calibration_figure_path),
            caption=(
                "Reliability comparison across "
                "uncertainty methods"
            ),
            use_container_width=True,
        )

    st.markdown(
        """
        A reliability curve close to the diagonal means that predicted
        error probabilities agree with observed error frequencies.

        The individually calibrated baseline methods show very low ECE.
        CAMUF predicts error probabilities across a wider and more
        discriminative range. Its calibration should therefore be
        interpreted together with AUPRC, Brier score, and clinical
        review efficiency rather than using ECE alone.
        """
    )


# =========================================================
# Clinical operating-points tab
# =========================================================

with clinical_tab:
    st.subheader(
        "Sensitivity at Fixed False-Positive Rates"
    )

    if fixed_fpr_table is not None:
        method_column = find_column(
            fixed_fpr_table,
            ["Method"],
        )

        fpr_percent_column = find_column(
            fixed_fpr_table,
            [
                "False-positive rate (%)",
                "False positive rate (%)",
            ],
        )

        sensitivity_percent_column = (
            find_column(
                fixed_fpr_table,
                [
                    "Sensitivity (%)",
                    "TPR (%)",
                ],
            )
        )

        if (
            method_column is not None
            and fpr_percent_column is not None
            and sensitivity_percent_column
            is not None
        ):
            fixed_fpr_pivot = (
                fixed_fpr_table.pivot(
                    index=method_column,
                    columns=fpr_percent_column,
                    values=(
                        sensitivity_percent_column
                    ),
                )
            )

            fixed_fpr_pivot.columns = [
                (
                    f"TPR at "
                    f"{float(value):g}% FPR"
                )
                for value
                in fixed_fpr_pivot.columns
            ]

            fixed_fpr_pivot = (
                fixed_fpr_pivot
                .reset_index()
                .rename(
                    columns={
                        method_column:
                            "Method"
                    }
                )
            )

            st.dataframe(
                fixed_fpr_pivot.style.format(
                    {
                        column: "{:.2f}%"
                        for column
                        in fixed_fpr_pivot.columns
                        if column != "Method"
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

        else:
            st.dataframe(
                fixed_fpr_table,
                use_container_width=True,
                hide_index=True,
            )

    else:
        st.warning(
            """
            The sensitivity-at-fixed-FPR table was not found.
            """
        )

    clinical_figure_path = (
        first_existing_path(
            FIGURE_CANDIDATES[
                "Clinical review efficiency"
            ]
        )
    )

    if clinical_figure_path is not None:
        st.image(
            str(clinical_figure_path),
            caption=(
                "Segmentation errors captured "
                "versus manual review coverage"
            ),
            use_container_width=True,
        )

    st.markdown(
        """
        ### Practical interpretation

        The strict low-false-positive region is especially relevant
        for clinical quality assurance. At very low false-positive
        rates, CAMUF detects more true errors than the individual
        uncertainty methods.

        At the selected project operating point, approximately
        **0.36% of pixels are prioritized for review while about
        43.8% of segmentation errors are captured** across the full
        test cohort. This does not mean that the remaining pixels
        should be automatically accepted; it demonstrates a method
        for prioritizing limited review effort.
        """
    )


# =========================================================
# Validation-versus-test tab
# =========================================================

with validation_tab:
    st.subheader(
        "Validation and Held-Out Test Results"
    )

    if validation_tables:
        for path, dataframe in (
            validation_tables
        ):
            st.markdown(
                f"### {path.stem.replace('_', ' ').title()}"
            )

            st.dataframe(
                style_comparison_table(
                    dataframe
                ),
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.info(
            """
            Validation-comparison CSV files were not found in the
            evaluation directory.
            """
        )

    st.markdown(
        """
        ### Why both datasets are reported

        The validation set was used for model development,
        feature-group comparison, model selection, and operating-point
        selection. The held-out test cohort was not used to choose the
        model or threshold.

        The final test results therefore provide the stronger estimate
        of generalization. Validation and test metrics should not be
        placed in the same ranking chart unless the dataset distinction
        is shown clearly.
        """
    )

    if ablation_table is not None:
        st.markdown(
            "### Validation Feature Ablation"
        )

        st.dataframe(
            style_comparison_table(
                ablation_table
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            """
            The ablation experiment was performed on the validation
            cohort because it was used to study and select CAMUF
            feature configurations.
            """
        )


# =========================================================
# Downloads tab
# =========================================================

with downloads_tab:
    st.subheader(
        "Download Result Tables"
    )

    download_items: list[
        tuple[str, Path, Any]
    ] = []

    if method_table is not None:
        download_items.append(
            (
                "Baseline comparison",
                method_comparison_path,
                method_table,
            )
        )

    if pr_table is not None:
        download_items.append(
            (
                "Precision–Recall summary",
                pr_summary_path,
                pr_table,
            )
        )

    if calibration_table is not None:
        download_items.append(
            (
                "Calibration summary",
                calibration_summary_path,
                calibration_table,
            )
        )

    if fixed_fpr_table is not None:
        download_items.append(
            (
                "Sensitivity at fixed FPR",
                fixed_fpr_path,
                fixed_fpr_table,
            )
        )

    if roc_table is not None:
        download_items.append(
            (
                "ROC summary",
                roc_summary_path,
                roc_table,
            )
        )

    if ablation_table is not None:
        download_items.append(
            (
                "Feature ablation",
                ablation_path,
                ablation_table,
            )
        )

    if not unified_table.empty:
        download_items.insert(
            0,
            (
                "Unified comparison table",
                Path(
                    "camuf_unified_comparison.csv"
                ),
                unified_table,
            )
        )

    if download_items:
        for index, (
            title,
            path,
            dataframe,
        ) in enumerate(download_items):
            download_column, preview_column = (
                st.columns(
                    [1, 3]
                )
            )

            with download_column:
                st.markdown(
                    f"**{title}**"
                )

                dataframe_download_button(
                    dataframe=dataframe,
                    label="Download CSV",
                    filename=path.name,
                )

            with preview_column:
                st.dataframe(
                    dataframe.head(5),
                    use_container_width=True,
                    hide_index=True,
                )

            if index < len(
                download_items
            ) - 1:
                st.divider()

    if exact_metrics is not None:
        st.markdown(
            "### Exact CAMUF evaluation JSON"
        )

        json_download_button(
            data=exact_metrics,
            label="Download JSON",
            filename=(
                exact_json_path.name
                if exact_json_path
                else "camuf_exact_metrics.json"
            ),
        )

        st.json(
            exact_metrics,
            expanded=False,
        )

    if (
        not download_items
        and exact_metrics is None
    ):
        st.warning(
            "No downloadable result files were found."
        )


# =========================================================
# Final project conclusions
# =========================================================

st.divider()

st.subheader(
    "Quantitative Conclusions"
)

conclusion_columns = st.columns(4)

with conclusion_columns[0]:
    st.markdown(
        """
        ### Segmentation

        Deep Ensemble achieved the strongest mean Dice and was used
        as the reference segmentation for CAMUF.
        """
    )

with conclusion_columns[1]:
    st.markdown(
        """
        ### Error ranking

        Individual uncertainty methods achieved strong AUROC because
        they successfully rank many error pixels above correct pixels.
        """
    )

with conclusion_columns[2]:
    st.markdown(
        """
        ### Rare-error detection

        CAMUF achieved the strongest full-test AUPRC, showing better
        precision–recall performance on the rare segmentation-error
        class.
        """
    )

with conclusion_columns[3]:
    st.markdown(
        """
        ### Clinical utility

        CAMUF concentrates a large fraction of errors into a small
        review region, supporting prioritized quality assurance.
        """
    )


st.caption(
    """
    Primary claims should be based on the complete held-out test
    cohort. Slice-level results are included elsewhere in the
    dashboard for qualitative exploration and case-specific analysis.
    """
)

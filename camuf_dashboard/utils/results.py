"""Loaders for the tracked (version-controlled) result files.

Everything here reads small CSV/JSON files that are committed to git, so
the pages built on it work on any machine, without the large caches.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from utils.config import PROJECT_ROOT, RESULTS_DIR
from utils.theme import METHOD_ORDER, method_name


FINAL_DIR = RESULTS_DIR / "final_results"
EVAL_DIR = RESULTS_DIR / "evaluation"
REPORT_FIGURE_DIR = RESULTS_DIR / "figures" / "final_report"

RES240_DIR = PROJECT_ROOT / "experiments/resolution_240/results/final_comparison/tables"
AFRICA_DIR = PROJECT_ROOT / "external_validation/brats_africa/results/camuf_frozen"
PEDS_DIR = PROJECT_ROOT / "external_validation/brats_peds/pilot30/results"

# File stems used for the per-method curve and reliability files.
CURVE_STEMS = {
    "MC Dropout": "mc_dropout",
    "Enhanced TTA": "tta",
    "Deep Ensemble": "deep_ensemble",
    "CAMUF": "camuf_mlp",
}


def _read_csv(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def _order_methods(df: pd.DataFrame, column: str = "Method") -> pd.DataFrame:
    df = df.copy()
    df[column] = df[column].map(method_name)
    df[column] = pd.Categorical(df[column], categories=METHOD_ORDER, ordered=True)
    return df.sort_values(column).reset_index(drop=True)


# ============================================================
# ADULT 128 x 128 HELD-OUT TEST
# ============================================================

@st.cache_data(show_spinner=False)
def adult_test_metrics() -> pd.DataFrame | None:
    """AUROC, AUPRC, ECE and Brier per method on the full test cohort."""
    roc = _read_csv(FINAL_DIR / "full_test_roc_summary.csv")
    pr = _read_csv(FINAL_DIR / "full_test_precision_recall_summary.csv")
    cal = _read_csv(FINAL_DIR / "full_test_calibration_comparison.csv")
    if roc is None or pr is None or cal is None:
        return None

    roc = roc.rename(columns={roc.columns[1]: "AUROC"})
    pr = pr.rename(columns={pr.columns[1]: "AUPRC"})
    cal = cal.rename(columns={"Approximate Brier score": "Brier"})
    for frame in (roc, pr, cal):
        frame["Method"] = frame["Method"].map(method_name)

    df = roc.merge(pr, on="Method").merge(cal, on="Method")
    return _order_methods(df)[["Method", "AUROC", "AUPRC", "ECE", "Brier"]]


@st.cache_data(show_spinner=False)
def camuf_exact_summary() -> dict | None:
    path = FINAL_DIR / "camuf_mlp_exact_full_test_summary.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_data(show_spinner=False)
def roc_curves(points: int = 400) -> pd.DataFrame | None:
    """ROC curves resampled on a log-spaced FPR grid (dense at low FPR)."""
    grid = np.unique(np.concatenate([[0.0], np.logspace(-5, 0, points)]))
    frames = []
    for method, stem in CURVE_STEMS.items():
        df = _read_csv(FINAL_DIR / f"{stem}_roc_curve.csv")
        if df is None:
            return None
        df = df.sort_values(["false_positive_rate", "true_positive_rate"])
        tpr = np.interp(grid, df["false_positive_rate"], df["true_positive_rate"])
        frames.append(pd.DataFrame({"Method": method, "FPR": grid, "TPR": tpr}))
    return pd.concat(frames, ignore_index=True)


@st.cache_data(show_spinner=False)
def pr_curves(points: int = 400) -> pd.DataFrame | None:
    """Precision-recall curves thinned to evenly spaced points along the curve."""
    frames = []
    for method, stem in CURVE_STEMS.items():
        df = _read_csv(FINAL_DIR / f"{stem}_precision_recall_curve.csv")
        if df is None:
            return None
        # Drop the conventional (recall 0, precision 1) start point.
        df = df[df["recall"] > 0].sort_values("recall").reset_index(drop=True)
        index = np.unique(np.linspace(0, len(df) - 1, points).round().astype(int))
        thinned = df.iloc[index]
        frames.append(
            pd.DataFrame(
                {"Method": method, "Recall": thinned["recall"], "Precision": thinned["precision"]}
            )
        )
    return pd.concat(frames, ignore_index=True)


@st.cache_data(show_spinner=False)
def reliability(min_pixels: int = 1000) -> pd.DataFrame | None:
    """Reliability bins per method; sparsely populated bins are dropped."""
    frames = []
    for method, stem in CURVE_STEMS.items():
        name = "camuf_mlp_full_test_reliability.csv" if method == "CAMUF" else f"{stem}_reliability_data.csv"
        df = _read_csv(FINAL_DIR / name)
        if df is None:
            return None
        df = df[df["pixel_count"] >= min_pixels]
        frames.append(
            pd.DataFrame(
                {
                    "Method": method,
                    "Predicted": df["mean_predicted_probability"],
                    "Observed": df["observed_error_rate"],
                    "Pixels": df["pixel_count"],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


@st.cache_data(show_spinner=False)
def sensitivity_at_fpr() -> pd.DataFrame | None:
    df = _read_csv(FINAL_DIR / "sensitivity_at_fixed_false_positive_rates.csv")
    if df is None:
        return None
    df = df.rename(columns={"False-positive rate (%)": "FPR (%)", "Sensitivity (%)": "Sensitivity (%)"})
    return _order_methods(df)


@st.cache_data(show_spinner=False)
def review_curve(points: int = 500) -> pd.DataFrame | None:
    df = _read_csv(FINAL_DIR / "camuf_error_capture_review_curve.csv")
    if df is None:
        return None
    df = df[df["review_coverage_percent"] > 0].sort_values("review_coverage_percent")
    # Below 0.01 % of pixels the curve is flat and uninformative.
    grid = np.logspace(-2, 2, points)
    captured = np.interp(grid, df["review_coverage_percent"], df["error_capture_percent"])
    return pd.DataFrame({"Reviewed (%)": grid, "Errors captured (%)": captured})


@st.cache_data(show_spinner=False)
def review_operating_points() -> pd.DataFrame | None:
    df = _read_csv(FINAL_DIR / "camuf_clinical_review_operating_points.csv")
    if df is None:
        return None
    return df[
        ["Review coverage (%)", "Errors captured (%)", "Approximate probability threshold"]
    ].rename(columns={"Approximate probability threshold": "Probability threshold"})


@st.cache_data(show_spinner=False)
def feature_ablation() -> pd.DataFrame | None:
    df = _read_csv(FINAL_DIR / "camuf_feature_ablation_results.csv")
    if df is None:
        return None
    return df[["Configuration", "Feature count", "AUROC", "Weighted AUPRC", "Brier score", "ECE"]]


# ============================================================
# RESOLUTION STUDY
# ============================================================

@st.cache_data(show_spinner=False)
def resolution_methods() -> pd.DataFrame | None:
    df = _read_csv(RES240_DIR / "table_method_resolution_comparison.csv")
    if df is None:
        return None
    df["Method"] = df["Method"].map(method_name)
    df["Resolution"] = df["Resolution"].str.replace("x", " × ", regex=False)
    return df


@st.cache_data(show_spinner=False)
def resolution_validation_vs_test() -> pd.DataFrame | None:
    df = _read_csv(RES240_DIR / "table_validation_vs_test.csv")
    if df is None:
        return None
    df["Resolution"] = df["Resolution"].str.replace("x", " × ", regex=False)
    return df


# ============================================================
# EXTERNAL VALIDATION
# ============================================================

@st.cache_data(show_spinner=False)
def africa_metrics() -> pd.DataFrame | None:
    df = _read_csv(AFRICA_DIR / "evaluation_weighted/global_weighted_metrics.csv")
    if df is None:
        return None
    df = df.rename(
        columns={
            "method": "Method",
            "auroc": "AUROC",
            "auprc": "AUPRC",
            "auprc_prevalence_lift": "AUPRC lift",
            "brier": "Brier",
            "ece_15": "ECE",
        }
    )
    return df[["Method", "AUROC", "AUPRC", "AUPRC lift", "Brier", "ECE"]]


@st.cache_data(show_spinner=False)
def africa_bootstrap() -> pd.DataFrame | None:
    df = _read_csv(AFRICA_DIR / "bootstrap/patient_bootstrap_auprc_summary.csv")
    if df is None:
        return None
    return df.rename(
        columns={
            "metric": "Method",
            "original": "AUPRC",
            "bootstrap_mean": "Bootstrap mean",
            "ci_2.5": "CI low",
            "ci_97.5": "CI high",
        }
    )


COHORTS = ["Adult 128 × 128", "Adult 240 × 240", "BraTS-Africa"]


@st.cache_data(show_spinner=False)
def cohort_auprc() -> pd.DataFrame | None:
    """AUPRC per method in each cohort (raw baselines on BraTS-Africa)."""
    res = resolution_methods()
    africa = africa_metrics()
    if res is None or africa is None:
        return None
    adult = res.assign(Cohort="Adult " + res["Resolution"])[["Method", "Cohort", "AUPRC"]]
    external = africa[africa["Method"].isin(["MC raw", "TTA raw", "DE raw", "CAMUF"])].copy()
    external["Method"] = external["Method"].map(method_name)
    external["Cohort"] = "BraTS-Africa"
    return pd.concat([adult, external[["Method", "Cohort", "AUPRC"]]], ignore_index=True)


@st.cache_data(show_spinner=False)
def peds_metrics() -> pd.DataFrame | None:
    df = _read_csv(PEDS_DIR / "camuf_frozen/evaluation/global_same_target_metrics.csv")
    if df is None:
        return None
    df = df.rename(
        columns={"method": "Method", "auroc": "AUROC", "auprc": "AUPRC", "brier": "Brier", "ece_15": "ECE"}
    )
    return df[["Method", "AUROC", "AUPRC", "Brier", "ECE"]]


@st.cache_data(show_spinner=False)
def peds_segmentation_summary() -> dict | None:
    path = PEDS_DIR / "segmentation/summary.txt"
    if not path.exists():
        return None
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" in line:
            key, _, value = line.partition(":")
            values[key.strip()] = value.strip()
    return values


@st.cache_data(show_spinner=False)
def cohort_gain() -> pd.DataFrame | None:
    """CAMUF AUPRC gain over the best single-method baseline in each cohort."""
    df = cohort_auprc()
    if df is None:
        return None
    rows = []
    for cohort in COHORTS:
        part = df[df["Cohort"] == cohort].set_index("Method")["AUPRC"]
        best_name = part.drop("CAMUF").idxmax()
        best = part.drop("CAMUF").max()
        rows.append(
            {
                "Cohort": cohort,
                "CAMUF": part["CAMUF"],
                "Best baseline": best_name,
                "Baseline AUPRC": best,
                "Relative gain (%)": (part["CAMUF"] / best - 1) * 100,
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def africa_review_capture() -> pd.DataFrame | None:
    """Share of BraTS-Africa errors captured per method at each review budget."""
    df = _read_csv(AFRICA_DIR / "selective_review/error_capture_table.csv")
    if df is None:
        return None
    long = df.melt(id_vars="review_percent", var_name="Method", value_name="Errors captured (%)")
    long["Method"] = long["Method"].map(method_name)
    return long.rename(columns={"review_percent": "Reviewed (%)"})


@st.cache_data(show_spinner=False)
def patient_dice() -> pd.DataFrame | None:
    """Per-patient Dice of the frozen adult U-Net: adult test cohort vs BraTS-PEDs pilot."""
    adult = _read_csv(PROJECT_ROOT / "external_validation/brats_peds/adult_control/adult_test_patient_metrics.csv")
    peds = _read_csv(PEDS_DIR / "segmentation_diagnosis/patient_segmentation_diagnosis.csv")
    if adult is None or peds is None:
        return None
    return pd.concat(
        [
            adult[["patient", "dice"]].assign(Cohort=f"Adult test ({len(adult)} patients)"),
            peds[["patient", "dice"]].assign(Cohort=f"BraTS-PEDs pilot ({len(peds)} patients)"),
        ],
        ignore_index=True,
    ).rename(columns={"dice": "Dice"})


# Patient-level split of the 1,251 BraTS 2023 GLI training patients, as
# printed by notebooks/05 (train / calibration / test) and notebooks/10
# (calibration patients split into CAMUF-train and CAMUF-validation).
PATIENT_SPLIT = pd.DataFrame(
    {
        "Split": ["U-Net training", "CAMUF training", "CAMUF validation", "Held-out test"],
        "Patients": [875, 87, 38, 251],
    }
)


@st.cache_data(show_spinner=False)
def cohort_sizes() -> pd.DataFrame | None:
    """Patients and slices evaluated in each cohort, read from the result metadata."""
    summary = camuf_exact_summary()
    africa = _read_csv(AFRICA_DIR / "selective_review/selective_review_metadata.csv")
    peds = peds_segmentation_summary()
    adult = _read_csv(PROJECT_ROOT / "external_validation/brats_peds/adult_control/adult_test_patient_metrics.csv")
    if summary is None or africa is None or peds is None or adult is None:
        return None
    return pd.DataFrame(
        {
            "Cohort": ["Adult BraTS 2023 test", "BraTS-Africa", "BraTS-PEDs pilot"],
            "Patients": [len(adult), int(africa["patients"].iloc[0]), int(peds["Patients"])],
            "Slices": [int(summary["test_slice_count"]), int(africa["slices"].iloc[0]), int(peds["Slices"])],
        }
    )


# ============================================================
# REPORT FIGURES
# ============================================================

def report_figures() -> list[Path]:
    if not REPORT_FIGURE_DIR.exists():
        return []
    return sorted(REPORT_FIGURE_DIR.glob("*.png"))

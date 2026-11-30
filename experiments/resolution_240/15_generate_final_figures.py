from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "final_comparison"
SRC128 = OUT / "source_128"

FIG = OUT / "figures"
TAB = OUT / "tables"

FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. LOAD 128x128 SOURCES
# ============================================================

unc128 = pd.read_csv(
    SRC128 / "uncertainty_method_comparison.csv"
)

ablation = pd.read_csv(
    SRC128 / "camuf_feature_ablation_results.csv"
)

clinical = pd.read_csv(
    SRC128 / "camuf_clinical_review_operating_points.csv"
)

with open(
    SRC128 / "camuf_mlp_validation_summary.json"
) as f:
    val128 = json.load(f)


# Exact 128 CAMUF held-out test values recovered from
# camuf_mlp_exact_full_test_summary.json / exact metrics.
camuf128 = {
    "AUROC": 0.9815249295333057,
    "AUPRC": 0.32513673180031066,
    "Brier": 0.0024693105748000168,
    "ECE": 0.007583039154259867,
    "Precision": 0.37552446483959195,
    "Recall": 0.4383515059273968,
    "F1": 0.40451302308356996,
    "Specificity": 0.9977159991336655,
    "FPR": 0.0022840008663344933,
    "Threshold": 0.2680234113712375,
    "Error rate": 0.0031234743067915603,
}


# Approximate 128 baseline full-test metrics from saved summaries.
baseline128 = pd.DataFrame([
    {
        "Method": "MC Dropout",
        "Dice": 0.843721935317284,
        "AUROC": 0.9888686821375798,
        "AUPRC": 0.28615836451304955,
    },
    {
        "Method": "TTA",
        "Dice": 0.847015128392204,
        "AUROC": 0.9886273669136012,
        "AUPRC": 0.20830536240125042,
    },
    {
        "Method": "Deep Ensemble",
        "Dice": 0.8491343762760177,
        "AUROC": 0.9906205980973871,
        "AUPRC": 0.30651029242260774,
    },
    {
        "Method": "CAMUF-MLP",
        "Dice": np.nan,
        "AUROC": camuf128["AUROC"],
        "AUPRC": camuf128["AUPRC"],
    },
])


# ============================================================
# 2. LOAD 240x240 SOURCES
# ============================================================

baseline240 = pd.read_csv(
    OUT / "baseline_240_final_test_metrics.csv"
)

with open(
    ROOT
    / "results"
    / "evaluation"
    / "camuf_mlp_240_final_test_summary.json"
) as f:
    camuf240 = json.load(f)

with open(
    ROOT
    / "results"
    / "evaluation"
    / "camuf_mlp_240_validation_summary.json"
) as f:
    val240 = json.load(f)


# ============================================================
# 3. CONSOLIDATED TABLES
# ============================================================

baseline240_clean = pd.DataFrame([
    {
        "Method": row["Method"],
        "Dice": row["Mean Dice"],
        "AUROC": row["Raw AUROC"],
        "AUPRC": row["Raw AUPRC"],
    }
    for _, row in baseline240.iterrows()
])

baseline240_clean = pd.concat(
    [
        baseline240_clean,
        pd.DataFrame([{
            "Method": "CAMUF-MLP",
            "Dice": np.nan,
            "AUROC": camuf240["auroc"],
            "AUPRC": camuf240["weighted_auprc"],
        }])
    ],
    ignore_index=True,
)


method_order = [
    "MC Dropout",
    "TTA",
    "Deep Ensemble",
    "CAMUF-MLP",
]


table_method_resolution = []

for resolution, df in [
    ("128x128", baseline128),
    ("240x240", baseline240_clean),
]:
    for method in method_order:
        row = df[df["Method"] == method].iloc[0]

        table_method_resolution.append({
            "Resolution": resolution,
            "Method": method,
            "Dice": row["Dice"],
            "AUROC": row["AUROC"],
            "AUPRC": row["AUPRC"],
        })

table_method_resolution = pd.DataFrame(
    table_method_resolution
)

table_method_resolution.to_csv(
    TAB / "table_method_resolution_comparison.csv",
    index=False,
)


resolution_camuf = pd.DataFrame([
    {
        "Metric": "AUROC",
        "128x128": camuf128["AUROC"],
        "240x240": camuf240["auroc"],
    },
    {
        "Metric": "AUPRC",
        "128x128": camuf128["AUPRC"],
        "240x240": camuf240["weighted_auprc"],
    },
    {
        "Metric": "Precision",
        "128x128": camuf128["Precision"],
        "240x240": camuf240["precision"],
    },
    {
        "Metric": "Recall",
        "128x128": camuf128["Recall"],
        "240x240": camuf240["recall"],
    },
    {
        "Metric": "F1",
        "128x128": camuf128["F1"],
        "240x240": camuf240["f1"],
    },
    {
        "Metric": "Specificity",
        "128x128": camuf128["Specificity"],
        "240x240": camuf240["specificity"],
    },
])

resolution_camuf["Relative change (%)"] = (
    (
        resolution_camuf["240x240"]
        - resolution_camuf["128x128"]
    )
    / resolution_camuf["128x128"]
    * 100
)

resolution_camuf.to_csv(
    TAB / "table_camuf_resolution_comparison.csv",
    index=False,
)


ablation.to_csv(
    TAB / "table_camuf_ablation.csv",
    index=False,
)

clinical.to_csv(
    TAB / "table_clinical_review.csv",
    index=False,
)


generalization = pd.DataFrame([
    {
        "Resolution": "128x128",
        "Split": "Validation",
        "AUROC": val128["validation_auroc"],
        "AUPRC": val128["validation_weighted_auprc"],
        "Brier": val128["validation_brier_score"],
        "ECE": val128["validation_ece"],
        "F1": val128["threshold_f1"],
    },
    {
        "Resolution": "128x128",
        "Split": "Held-out test",
        "AUROC": camuf128["AUROC"],
        "AUPRC": camuf128["AUPRC"],
        "Brier": camuf128["Brier"],
        "ECE": camuf128["ECE"],
        "F1": camuf128["F1"],
    },
    {
        "Resolution": "240x240",
        "Split": "Validation",
        "AUROC": val240["validation_auroc"],
        "AUPRC": val240["validation_weighted_auprc"],
        "Brier": val240["validation_brier_score"],
        "ECE": val240["validation_ece"],
        "F1": val240["threshold_f1"],
    },
    {
        "Resolution": "240x240",
        "Split": "Held-out test",
        "AUROC": camuf240["auroc"],
        "AUPRC": camuf240["weighted_auprc"],
        "Brier": camuf240["brier_score"],
        "ECE": camuf240["ece"],
        "F1": camuf240["f1"],
    },
])

generalization.to_csv(
    TAB / "table_validation_vs_test.csv",
    index=False,
)


# ============================================================
# FIGURE 1 — Segmentation Dice vs resolution
# ============================================================

dice128 = baseline128[
    baseline128["Method"] != "CAMUF-MLP"
].set_index("Method")["Dice"]

dice240 = baseline240_clean[
    baseline240_clean["Method"] != "CAMUF-MLP"
].set_index("Method")["Dice"]

methods = [
    "MC Dropout",
    "TTA",
    "Deep Ensemble",
]

x = np.arange(len(methods))
width = 0.35

fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(
    x - width / 2,
    [dice128[m] for m in methods],
    width,
    label="128x128",
)

ax.bar(
    x + width / 2,
    [dice240[m] for m in methods],
    width,
    label="240x240",
)

ax.set_xticks(x)
ax.set_xticklabels(methods)
ax.set_ylabel("Mean Dice")
ax.set_title("Segmentation performance across spatial resolution")
ax.set_ylim(0.82, 0.87)
ax.legend()

fig.tight_layout()
fig.savefig(
    FIG / "fig1_segmentation_dice_resolution.png",
    dpi=300,
)
plt.close(fig)


# ============================================================
# FIGURE 2 — AUPRC across methods and resolution
# ============================================================

auprc128 = baseline128.set_index("Method")["AUPRC"]
auprc240 = baseline240_clean.set_index("Method")["AUPRC"]

x = np.arange(len(method_order))

fig, ax = plt.subplots(figsize=(9, 5))

ax.bar(
    x - width / 2,
    [auprc128[m] for m in method_order],
    width,
    label="128x128",
)

ax.bar(
    x + width / 2,
    [auprc240[m] for m in method_order],
    width,
    label="240x240",
)

ax.set_xticks(x)
ax.set_xticklabels(method_order)
ax.set_ylabel("AUPRC")
ax.set_title(
    "Rare segmentation-error detection across methods"
)
ax.legend()

fig.tight_layout()
fig.savefig(
    FIG / "fig2_auprc_method_resolution.png",
    dpi=300,
)
plt.close(fig)


# ============================================================
# FIGURE 3 — AUROC across methods and resolution
# ============================================================

auroc128 = baseline128.set_index("Method")["AUROC"]
auroc240 = baseline240_clean.set_index("Method")["AUROC"]

fig, ax = plt.subplots(figsize=(9, 5))

ax.bar(
    x - width / 2,
    [auroc128[m] for m in method_order],
    width,
    label="128x128",
)

ax.bar(
    x + width / 2,
    [auroc240[m] for m in method_order],
    width,
    label="240x240",
)

ax.set_xticks(x)
ax.set_xticklabels(method_order)
ax.set_ylabel("AUROC")
ax.set_title(
    "Global error-ranking performance across methods"
)
ax.set_ylim(0.97, 1.0)
ax.legend()

fig.tight_layout()
fig.savefig(
    FIG / "fig3_auroc_method_resolution.png",
    dpi=300,
)
plt.close(fig)


# ============================================================
# FIGURE 4 — CAMUF feature ablation
# ============================================================

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    ablation["Configuration"],
    ablation["Weighted AUPRC"],
    marker="o",
)

ax.set_ylabel("Weighted AUPRC")
ax.set_title(
    "CAMUF feature ablation: contribution of contextual features"
)

ax.tick_params(
    axis="x",
    rotation=25,
)

fig.tight_layout()
fig.savefig(
    FIG / "fig4_camuf_feature_ablation.png",
    dpi=300,
)
plt.close(fig)


# ============================================================
# FIGURE 5 — Clinical review efficiency
# ============================================================

fig, ax = plt.subplots(figsize=(7, 5))

ax.plot(
    clinical["Review coverage (%)"],
    clinical["Errors captured (%)"],
    marker="o",
)

ax.set_xlabel("Pixels reviewed (%)")
ax.set_ylabel("Segmentation errors captured (%)")
ax.set_title(
    "CAMUF uncertainty-guided clinical review efficiency"
)

ax.grid(
    True,
    alpha=0.25,
)

fig.tight_layout()
fig.savefig(
    FIG / "fig5_clinical_review_efficiency.png",
    dpi=300,
)
plt.close(fig)


# ============================================================
# FIGURE 6 — Validation to test generalization
# ============================================================

fig, ax = plt.subplots(figsize=(8, 5))

for resolution in [
    "128x128",
    "240x240",
]:
    subset = generalization[
        generalization["Resolution"] == resolution
    ]

    ax.plot(
        subset["Split"],
        subset["AUPRC"],
        marker="o",
        label=resolution,
    )

ax.set_ylabel("Weighted AUPRC")
ax.set_title(
    "CAMUF generalization from validation to held-out test"
)
ax.legend()

fig.tight_layout()
fig.savefig(
    FIG / "fig6_validation_to_test_auprc.png",
    dpi=300,
)
plt.close(fig)


# ============================================================
# FIGURE 7 — 128x128 PR CURVES
# ============================================================

pr_files = {
    "MC Dropout":
        SRC128 / "mc_dropout_precision_recall_curve.csv",
    "TTA":
        SRC128 / "tta_precision_recall_curve.csv",
    "Deep Ensemble":
        SRC128 / "deep_ensemble_precision_recall_curve.csv",
    "CAMUF-MLP":
        SRC128 / "camuf_mlp_precision_recall_curve.csv",
}

fig, ax = plt.subplots(figsize=(7, 6))

for method, path in pr_files.items():

    df = pd.read_csv(path)

    ax.plot(
        df["recall"],
        df["precision"],
        label=method,
    )

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title(
    "128x128 precision-recall curves"
)
ax.legend()

fig.tight_layout()
fig.savefig(
    FIG / "fig7_precision_recall_curves_128.png",
    dpi=300,
)
plt.close(fig)


# ============================================================
# FIGURE 8 — 128x128 ROC CURVES
# ============================================================

roc_files = {
    "MC Dropout":
        SRC128 / "mc_dropout_roc_curve.csv",
    "TTA":
        SRC128 / "tta_roc_curve.csv",
    "Deep Ensemble":
        SRC128 / "deep_ensemble_roc_curve.csv",
    "CAMUF-MLP":
        SRC128 / "camuf_mlp_roc_curve.csv",
}

fig, ax = plt.subplots(figsize=(7, 6))

for method, path in roc_files.items():

    df = pd.read_csv(path)

    ax.plot(
        df["false_positive_rate"],
        df["true_positive_rate"],
        label=method,
    )

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
)

ax.set_xlabel("False-positive rate")
ax.set_ylabel("True-positive rate")
ax.set_title(
    "128x128 ROC curves"
)
ax.legend()

fig.tight_layout()
fig.savefig(
    FIG / "fig8_roc_curves_128.png",
    dpi=300,
)
plt.close(fig)


print("=" * 78)
print("FINAL COMPARISON PACKAGE CREATED")
print("=" * 78)

print("\nTables:")
for path in sorted(TAB.glob("*.csv")):
    print(" ", path)

print("\nFigures:")
for path in sorted(FIG.glob("*.png")):
    print(" ", path)

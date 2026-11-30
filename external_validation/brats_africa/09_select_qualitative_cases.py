from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

PROB_DIR = Path(
    "external_validation/brats_africa/results/camuf_frozen/probabilities"
)
OUT_DIR = Path(
    "external_validation/brats_africa/results/camuf_frozen/qualitative"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)


def safe_metric(func, y, score):
    y = y.reshape(-1).astype(np.uint8)
    score = score.reshape(-1)

    if y.sum() == 0 or y.sum() == len(y):
        return np.nan

    return func(y, score)


files = sorted(PROB_DIR.glob("*.npz"))

if not files:
    raise RuntimeError(f"No files found in {PROB_DIR}")

print("=" * 78)
print("BRATS-AFRICA — OBJECTIVE QUALITATIVE CASE SELECTION")
print("=" * 78)
print("Slices:", len(files))

rows = []

for i, path in enumerate(files, 1):

    with np.load(path) as d:

        y = d["error_target"].reshape(-1).astype(np.uint8)

        if y.sum() == 0 or y.sum() == len(y):
            continue

        camuf = d["camuf_probability"].reshape(-1)
        de = d["ensemble_raw_uncertainty"].reshape(-1)
        mc = d["mc_raw_uncertainty"].reshape(-1)
        tta = d["tta_raw_uncertainty"].reshape(-1)

        pred = d["reference_prediction"].reshape(-1) > 0
        gt = d["ground_truth"].reshape(-1) > 0

        intersection = np.logical_and(pred, gt).sum()
        denominator = pred.sum() + gt.sum()

        dice = (
            2.0 * intersection / denominator
            if denominator > 0
            else 1.0
        )

        camuf_ap = safe_metric(
            average_precision_score, y, camuf
        )
        de_ap = safe_metric(
            average_precision_score, y, de
        )

        rows.append({
            "filename": path.name,
            "error_pixels": int(y.sum()),
            "error_fraction": float(y.mean()),
            "segmentation_dice": dice,

            "mc_auprc": safe_metric(
                average_precision_score, y, mc
            ),
            "tta_auprc": safe_metric(
                average_precision_score, y, tta
            ),
            "de_auprc": de_ap,
            "camuf_auprc": camuf_ap,

            "de_auroc": safe_metric(
                roc_auc_score, y, de
            ),
            "camuf_auroc": safe_metric(
                roc_auc_score, y, camuf
            ),

            "camuf_minus_de_auprc":
                camuf_ap - de_ap,
        })

    if i % 500 == 0 or i == len(files):
        print(f"Processed {i}/{len(files)}")


df = pd.DataFrame(rows)

print("\nEligible slices:", len(df))

# Require enough error pixels to make the visualization meaningful
candidates = df[
    df["error_pixels"] >= 25
].copy()

print(
    "Slices with >=25 error pixels:",
    len(candidates)
)


# ------------------------------------------------------------
# 1. CAMUF ADVANTAGE
# ------------------------------------------------------------

adv_pool = candidates[
    candidates["camuf_auprc"] >= 0.20
]

if len(adv_pool) == 0:
    adv_pool = candidates

advantage = (
    adv_pool
    .sort_values(
        "camuf_minus_de_auprc",
        ascending=False
    )
    .iloc[0]
)


# ------------------------------------------------------------
# 2. TYPICAL CASE
# ------------------------------------------------------------

median_ap = candidates["camuf_auprc"].median()
median_dice = candidates["segmentation_dice"].median()

ap_std = max(
    candidates["camuf_auprc"].std(),
    1e-8
)

dice_std = max(
    candidates["segmentation_dice"].std(),
    1e-8
)

candidates["typical_distance"] = np.sqrt(
    (
        (candidates["camuf_auprc"] - median_ap)
        / ap_std
    ) ** 2
    +
    (
        (candidates["segmentation_dice"] - median_dice)
        / dice_std
    ) ** 2
)

typical = (
    candidates[
        candidates["filename"]
        != advantage["filename"]
    ]
    .sort_values("typical_distance")
    .iloc[0]
)


# ------------------------------------------------------------
# 3. CAMUF LIMITATION
# ------------------------------------------------------------

limitation = (
    candidates[
        ~candidates["filename"].isin([
            advantage["filename"],
            typical["filename"],
        ])
    ]
    .sort_values(
        "camuf_minus_de_auprc"
    )
    .iloc[0]
)


selected = pd.DataFrame([
    {"case": "CAMUF advantage", **advantage.to_dict()},
    {"case": "Typical", **typical.to_dict()},
    {"case": "CAMUF limitation", **limitation.to_dict()},
])

show_cols = [
    "case",
    "filename",
    "segmentation_dice",
    "error_fraction",
    "mc_auprc",
    "tta_auprc",
    "de_auprc",
    "camuf_auprc",
    "camuf_minus_de_auprc",
]

print("\n" + "=" * 78)
print("SELECTED QUALITATIVE CASES")
print("=" * 78)

print(
    selected[show_cols].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


print("\n" + "=" * 78)
print("TOP 10 CAMUF ADVANTAGE SLICES")
print("=" * 78)

print(
    candidates
    .sort_values(
        "camuf_minus_de_auprc",
        ascending=False
    )
    [[
        "filename",
        "segmentation_dice",
        "error_fraction",
        "de_auprc",
        "camuf_auprc",
        "camuf_minus_de_auprc",
    ]]
    .head(10)
    .to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


print("\n" + "=" * 78)
print("TOP 10 CAMUF LIMITATION SLICES")
print("=" * 78)

print(
    candidates
    .sort_values("camuf_minus_de_auprc")
    [[
        "filename",
        "segmentation_dice",
        "error_fraction",
        "de_auprc",
        "camuf_auprc",
        "camuf_minus_de_auprc",
    ]]
    .head(10)
    .to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


df.to_csv(
    OUT_DIR / "all_slice_metrics.csv",
    index=False
)

selected.to_csv(
    OUT_DIR / "selected_cases.csv",
    index=False
)

print("\nSaved to:", OUT_DIR)
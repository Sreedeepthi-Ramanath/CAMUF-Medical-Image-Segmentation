from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

ROOT = Path(
    "external_validation/brats_africa/results/camuf_frozen"
)

PROB_DIR = ROOT / "probabilities"
OUTPUT_DIR = ROOT / "evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CAMUF_THRESHOLD = 0.268023

METHODS = {
    "MC raw": "mc_raw_uncertainty",
    "TTA raw": "tta_raw_uncertainty",
    "DE raw": "ensemble_raw_uncertainty",
    "MC calibrated": "mc_calibrated",
    "TTA calibrated": "tta_calibrated",
    "DE calibrated": "ensemble_calibrated",
    "CAMUF": "camuf_probability",
}


def expected_calibration_error(y_true, y_prob, n_bins=15):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    bins = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0

    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (
                (y_prob >= bins[i])
                & (y_prob <= bins[i + 1])
            )
        else:
            mask = (
                (y_prob >= bins[i])
                & (y_prob < bins[i + 1])
            )

        if not np.any(mask):
            continue

        accuracy = y_true[mask].mean()
        confidence = y_prob[mask].mean()

        ece += (
            mask.mean()
            * abs(accuracy - confidence)
        )

    return float(ece)


files = sorted(PROB_DIR.glob("*.npz"))

if not files:
    raise RuntimeError(f"No CAMUF files found in {PROB_DIR}")

print("=" * 80)
print("BRATS-AFRICA EXTERNAL VALIDATION — SAME DE ERROR TARGET")
print("=" * 80)
print("Slices:", len(files))


# ============================================================
# Load all external outputs
# ============================================================

targets = []
scores = {name: [] for name in METHODS}

patient_targets = {}
patient_scores = {}

for i, path in enumerate(files, start=1):

    with np.load(path) as data:

        target = data["error_target"].astype(np.uint8).reshape(-1)

        targets.append(target)

        for method, key in METHODS.items():
            scores[method].append(
                data[key].astype(np.float32).reshape(-1)
            )

        # Filename:
        # BraTS-PED-00002-000_slice_064
        stem = path.stem
        patient_id = stem.split("_slice_")[0]

        patient_targets.setdefault(patient_id, []).append(target)

        patient_scores.setdefault(
            patient_id,
            {name: [] for name in METHODS}
        )

        for method, key in METHODS.items():
            patient_scores[patient_id][method].append(
                data[key].astype(np.float32).reshape(-1)
            )

    if i % 250 == 0 or i == len(files):
        print(f"Loaded {i}/{len(files)}")


y = np.concatenate(targets)

all_scores = {
    method: np.concatenate(values)
    for method, values in scores.items()
}

print("\nTotal pixels:", len(y))
print("Error pixels:", int(y.sum()))
print("Error prevalence:", float(y.mean()))


# ============================================================
# Global discrimination/calibration
# ============================================================

global_rows = []

for method, score in all_scores.items():

    auroc = roc_auc_score(y, score)
    auprc = average_precision_score(y, score)

    row = {
        "method": method,
        "auroc": float(auroc),
        "auprc": float(auprc),
        "error_prevalence": float(y.mean()),
        "auprc_prevalence_lift": float(
            auprc / y.mean()
        ),
        "mean_score_error": float(score[y == 1].mean()),
        "mean_score_correct": float(score[y == 0].mean()),
    }

    # Brier/ECE are meaningful as probability-calibration
    # metrics only for calibrated scores and CAMUF.
    if method in [
        "MC calibrated",
        "TTA calibrated",
        "DE calibrated",
        "CAMUF",
    ]:
        row["brier"] = float(
            brier_score_loss(y, score)
        )

        row["ece_15"] = expected_calibration_error(
            y,
            score,
            n_bins=15,
        )

    else:
        row["brier"] = np.nan
        row["ece_15"] = np.nan

    global_rows.append(row)


global_df = pd.DataFrame(global_rows)

global_df.to_csv(
    OUTPUT_DIR / "global_same_target_metrics.csv",
    index=False,
)


# ============================================================
# Frozen CAMUF threshold evaluation
# ============================================================

camuf_score = all_scores["CAMUF"]

camuf_pred = (
    camuf_score >= CAMUF_THRESHOLD
).astype(np.uint8)

precision = precision_score(
    y,
    camuf_pred,
    zero_division=0,
)

recall = recall_score(
    y,
    camuf_pred,
    zero_division=0,
)

f1 = f1_score(
    y,
    camuf_pred,
    zero_division=0,
)

tn, fp, fn, tp = confusion_matrix(
    y,
    camuf_pred,
    labels=[0, 1],
).ravel()

specificity = tn / (tn + fp)
fpr = fp / (fp + tn)

flagged_fraction = camuf_pred.mean()

threshold_metrics = {
    "threshold": CAMUF_THRESHOLD,
    "precision": float(precision),
    "recall": float(recall),
    "f1": float(f1),
    "specificity": float(specificity),
    "fpr": float(fpr),
    "flagged_fraction": float(flagged_fraction),
    "tp": int(tp),
    "fp": int(fp),
    "tn": int(tn),
    "fn": int(fn),
}

with open(
    OUTPUT_DIR / "camuf_frozen_threshold_metrics.json",
    "w",
) as f:
    json.dump(threshold_metrics, f, indent=2)


# ============================================================
# Patient-level metrics
# ============================================================

patient_rows = []

for patient_id in sorted(patient_targets):

    py = np.concatenate(
        patient_targets[patient_id]
    )

    for method in METHODS:

        ps = np.concatenate(
            patient_scores[patient_id][method]
        )

        # Every patient should contain both classes,
        # but guard against degenerate cases.
        if len(np.unique(py)) < 2:
            auroc = np.nan
        else:
            auroc = roc_auc_score(py, ps)

        auprc = average_precision_score(
            py,
            ps,
        )

        patient_rows.append(
            {
                "patient_id": patient_id,
                "method": method,
                "pixels": int(len(py)),
                "error_pixels": int(py.sum()),
                "error_prevalence": float(py.mean()),
                "auroc": float(auroc),
                "auprc": float(auprc),
            }
        )


patient_df = pd.DataFrame(patient_rows)

patient_df.to_csv(
    OUTPUT_DIR / "patient_same_target_metrics.csv",
    index=False,
)


# ============================================================
# Patient-level summary
# ============================================================

patient_summary = (
    patient_df
    .groupby("method")
    .agg(
        patient_count=("patient_id", "count"),
        auroc_mean=("auroc", "mean"),
        auroc_sd=("auroc", "std"),
        auroc_median=("auroc", "median"),
        auprc_mean=("auprc", "mean"),
        auprc_sd=("auprc", "std"),
        auprc_median=("auprc", "median"),
    )
    .reset_index()
)

patient_summary.to_csv(
    OUTPUT_DIR / "patient_summary.csv",
    index=False,
)


# ============================================================
# Print results
# ============================================================

print("\n" + "=" * 80)
print("GLOBAL — SAME DE ERROR TARGET")
print("=" * 80)

display_cols = [
    "method",
    "auroc",
    "auprc",
    "auprc_prevalence_lift",
    "brier",
    "ece_15",
]

print(
    global_df[display_cols].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)


print("\n" + "=" * 80)
print("FROZEN ADULT CAMUF THRESHOLD ON PED")
print("=" * 80)

for key, value in threshold_metrics.items():
    print(f"{key}: {value}")


print("\n" + "=" * 80)
print("PATIENT-LEVEL")
print("=" * 80)

print(
    patient_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)


# ============================================================
# Save summary JSON
# ============================================================

summary = {
    "dataset": "BraTS-Africa Glioma95",
    "slices": len(files),
    "pixels": int(len(y)),
    "error_pixels": int(y.sum()),
    "error_prevalence": float(y.mean()),
    "target_definition":
        "Deep Ensemble prediction >= 0.5 != ground truth",
    "camuf_threshold_source":
        "Frozen Adult validation threshold",
    "camuf_threshold":
        CAMUF_THRESHOLD,
    "external_retraining": False,
    "external_recalibration": False,
    "external_threshold_tuning": False,
}

with open(
    OUTPUT_DIR / "external_evaluation_metadata.json",
    "w",
) as f:
    json.dump(summary, f, indent=2)

print("\nSaved to:", OUTPUT_DIR)

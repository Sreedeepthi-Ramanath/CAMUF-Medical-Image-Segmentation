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
OUTPUT_DIR = ROOT / "evaluation_weighted"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CAMUF_THRESHOLD = 0.268023
SAMPLES_PER_CLASS_PER_SLICE = 200
RANDOM_SEED = 42

METHODS = {
    "MC raw": "mc_raw_uncertainty",
    "TTA raw": "tta_raw_uncertainty",
    "DE raw": "ensemble_raw_uncertainty",
    "MC calibrated": "mc_calibrated",
    "TTA calibrated": "tta_calibrated",
    "DE calibrated": "ensemble_calibrated",
    "CAMUF": "camuf_probability",
}

CALIBRATED_METHODS = {
    "MC calibrated",
    "TTA calibrated",
    "DE calibrated",
    "CAMUF",
}


def ece_weighted(y_true, y_prob, weights, n_bins=15):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    total_weight = weights.sum()
    ece = 0.0

    for i in range(n_bins):
        if i == n_bins - 1:
            idx = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        else:
            idx = (y_prob >= bins[i]) & (y_prob < bins[i + 1])

        if not np.any(idx):
            continue

        w = weights[idx]
        bin_weight = w.sum()

        accuracy = np.average(y_true[idx], weights=w)
        confidence = np.average(y_prob[idx], weights=w)

        ece += (
            bin_weight / total_weight
        ) * abs(accuracy - confidence)

    return float(ece)


def patient_from_filename(filename):
    # BraTS-SSA-00002-000_slice_008.npz
    return filename.split("_slice_")[0]


files = sorted(PROB_DIR.glob("*.npz"))

if not files:
    raise RuntimeError(
        f"No CAMUF probability files found in {PROB_DIR}"
    )

print("=" * 78)
print("BRATS-AFRICA — MEMORY-SAFE WEIGHTED CAMUF EVALUATION")
print("=" * 78)
print("Slices:", len(files))
print("Sampling: up to 200 error + 200 correct pixels per slice")
print("Random seed:", RANDOM_SEED)
print("Same target for every method: Deep Ensemble segmentation error")

rng = np.random.default_rng(RANDOM_SEED)

targets = []
weights_all = []

method_scores = {
    method: []
    for method in METHODS
}

patient_records = []

total_pixels = 0
total_errors = 0
sampled_pixels = 0

for index, path in enumerate(files, 1):

    with np.load(path) as data:

        target = data["error_target"].astype(
            np.uint8
        ).reshape(-1)

        n_pixels = target.size
        n_errors = int(target.sum())
        n_correct = n_pixels - n_errors

        total_pixels += n_pixels
        total_errors += n_errors

        error_idx = np.flatnonzero(target == 1)
        correct_idx = np.flatnonzero(target == 0)

        n_error_sample = min(
            SAMPLES_PER_CLASS_PER_SLICE,
            len(error_idx)
        )

        n_correct_sample = min(
            SAMPLES_PER_CLASS_PER_SLICE,
            len(correct_idx)
        )

        if n_error_sample > 0:
            selected_error = rng.choice(
                error_idx,
                size=n_error_sample,
                replace=False
            )
        else:
            selected_error = np.array(
                [],
                dtype=np.int64
            )

        if n_correct_sample > 0:
            selected_correct = rng.choice(
                correct_idx,
                size=n_correct_sample,
                replace=False
            )
        else:
            selected_correct = np.array(
                [],
                dtype=np.int64
            )

        selected = np.concatenate(
            [selected_error, selected_correct]
        )

        slice_weights = np.concatenate([
            np.full(
                n_error_sample,
                n_errors / n_error_sample
                if n_error_sample > 0
                else 0.0,
                dtype=np.float64
            ),
            np.full(
                n_correct_sample,
                n_correct / n_correct_sample
                if n_correct_sample > 0
                else 0.0,
                dtype=np.float64
            )
        ])

        sampled_target = target[selected]

        targets.append(sampled_target)
        weights_all.append(slice_weights)

        sampled_pixels += len(selected)

        for method, key in METHODS.items():
            score = data[key].reshape(-1)
            method_scores[method].append(
                score[selected].astype(np.float32)
            )

        patient_records.append({
            "patient": patient_from_filename(path.name),
            "slice": path.stem,
            "pixels": n_pixels,
            "errors": n_errors,
            "error_prevalence": (
                n_errors / n_pixels
            ),
        })

    if index % 500 == 0 or index == len(files):
        print(
            f"Processed {index}/{len(files)} | "
            f"sampled pixels={sampled_pixels:,}"
        )


y_true = np.concatenate(targets)
weights = np.concatenate(weights_all)

scores = {
    method: np.concatenate(values)
    for method, values in method_scores.items()
}

prevalence = total_errors / total_pixels

print("\n" + "=" * 78)
print("POPULATION")
print("=" * 78)
print("Total pixels:", total_pixels)
print("Error pixels:", total_errors)
print("Error prevalence:", prevalence)
print("Sampled pixels:", len(y_true))
print("Weighted reconstructed pixels:", weights.sum())


rows = []

for method in METHODS:

    y_score = scores[method]

    auroc = roc_auc_score(
        y_true,
        y_score,
        sample_weight=weights
    )

    auprc = average_precision_score(
        y_true,
        y_score,
        sample_weight=weights
    )

    row = {
        "method": method,
        "auroc": auroc,
        "auprc": auprc,
        "prevalence": prevalence,
        "auprc_prevalence_lift": (
            auprc / prevalence
        ),
        "brier": np.nan,
        "ece_15": np.nan,
    }

    if method in CALIBRATED_METHODS:

        row["brier"] = brier_score_loss(
            y_true,
            y_score,
            sample_weight=weights
        )

        row["ece_15"] = ece_weighted(
            y_true,
            y_score,
            weights,
            n_bins=15
        )

    rows.append(row)


global_df = pd.DataFrame(rows)

print("\n" + "=" * 78)
print("GLOBAL WEIGHTED — SAME DE ERROR TARGET")
print("=" * 78)

print(
    global_df[
        [
            "method",
            "auroc",
            "auprc",
            "auprc_prevalence_lift",
            "brier",
            "ece_15",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# ============================================================
# FROZEN CAMUF THRESHOLD
# ============================================================

camuf_score = scores["CAMUF"]

camuf_pred = (
    camuf_score >= CAMUF_THRESHOLD
).astype(np.uint8)

precision = precision_score(
    y_true,
    camuf_pred,
    sample_weight=weights,
    zero_division=0
)

recall = recall_score(
    y_true,
    camuf_pred,
    sample_weight=weights,
    zero_division=0
)

f1 = f1_score(
    y_true,
    camuf_pred,
    sample_weight=weights,
    zero_division=0
)

tn, fp, fn, tp = confusion_matrix(
    y_true,
    camuf_pred,
    sample_weight=weights,
    labels=[0, 1]
).ravel()

specificity = tn / (tn + fp)
fpr = fp / (fp + tn)

flagged_fraction = (
    (tp + fp) /
    (tp + fp + tn + fn)
)

print("\n" + "=" * 78)
print("FROZEN ADULT CAMUF THRESHOLD ON AFRICA")
print("=" * 78)

print("threshold:", CAMUF_THRESHOLD)
print("precision:", precision)
print("recall:", recall)
print("f1:", f1)
print("specificity:", specificity)
print("fpr:", fpr)
print("flagged_fraction:", flagged_fraction)

print("weighted tp:", tp)
print("weighted fp:", fp)
print("weighted tn:", tn)
print("weighted fn:", fn)


# ============================================================
# SAVE
# ============================================================

global_df.to_csv(
    OUTPUT_DIR / "global_weighted_metrics.csv",
    index=False
)

pd.DataFrame(
    patient_records
).to_csv(
    OUTPUT_DIR / "slice_error_summary.csv",
    index=False
)

threshold_results = {
    "dataset": "BraTS-Africa Glioma95",
    "threshold": CAMUF_THRESHOLD,
    "precision": float(precision),
    "recall": float(recall),
    "f1": float(f1),
    "specificity": float(specificity),
    "fpr": float(fpr),
    "flagged_fraction": float(flagged_fraction),
    "tp_weighted": float(tp),
    "fp_weighted": float(fp),
    "tn_weighted": float(tn),
    "fn_weighted": float(fn),
}

with open(
    OUTPUT_DIR / "camuf_frozen_threshold.json",
    "w"
) as f:
    json.dump(
        threshold_results,
        f,
        indent=2
    )

metadata = {
    "dataset": "BraTS-Africa Glioma95",
    "slices": len(files),
    "total_pixels": int(total_pixels),
    "total_errors": int(total_errors),
    "error_prevalence": float(prevalence),
    "sampled_pixels": int(len(y_true)),
    "sampling_per_class_per_slice":
        SAMPLES_PER_CLASS_PER_SLICE,
    "random_seed": RANDOM_SEED,
    "target":
        "Deep Ensemble segmentation error at threshold 0.5",
    "camuf_threshold": CAMUF_THRESHOLD,
}

with open(
    OUTPUT_DIR / "evaluation_metadata.json",
    "w"
) as f:
    json.dump(
        metadata,
        f,
        indent=2
    )

print("\nSaved to:", OUTPUT_DIR)

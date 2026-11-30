import os
import glob
import numpy as np
import pandas as pd

PROJECT_ROOT = os.environ.get(
    "CAMUF_PROJECT_ROOT",
    "/home/pa_ss26_fayaz_group3/"
    "Uncertainity_aware_Medical_imaage_segmentation"
)

MASK_DIR = os.path.join(
    PROJECT_ROOT,
    "external_validation/brats_peds/pilot30/"
    "processed_128/masks"
)

PROB_DIR = os.path.join(
    PROJECT_ROOT,
    "external_validation/brats_peds/pilot30/"
    "results/segmentation/probabilities"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "external_validation/brats_peds/pilot30/"
    "results/segmentation_diagnosis"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

THRESHOLD = 0.5
EPS = 1e-8

mask_files = sorted(
    glob.glob(os.path.join(MASK_DIR, "*.npy"))
)

patient_stats = {}

global_tp = 0
global_fp = 0
global_fn = 0
global_tn = 0

for mask_path in mask_files:

    filename = os.path.basename(mask_path)

    patient = filename.split("_slice_")[0]

    mask = np.load(mask_path)[0] > 0.5

    probability = np.load(
        os.path.join(PROB_DIR, filename)
    )

    prediction = probability >= THRESHOLD

    tp = np.logical_and(
        prediction,
        mask
    ).sum()

    fp = np.logical_and(
        prediction,
        ~mask
    ).sum()

    fn = np.logical_and(
        ~prediction,
        mask
    ).sum()

    tn = np.logical_and(
        ~prediction,
        ~mask
    ).sum()

    global_tp += tp
    global_fp += fp
    global_fn += fn
    global_tn += tn

    if patient not in patient_stats:
        patient_stats[patient] = {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 0
        }

    patient_stats[patient]["tp"] += tp
    patient_stats[patient]["fp"] += fp
    patient_stats[patient]["fn"] += fn
    patient_stats[patient]["tn"] += tn


def calculate_metrics(tp, fp, fn, tn):

    dice = (
        2 * tp /
        (2 * tp + fp + fn + EPS)
    )

    precision = (
        tp /
        (tp + fp + EPS)
    )

    recall = (
        tp /
        (tp + fn + EPS)
    )

    iou = (
        tp /
        (tp + fp + fn + EPS)
    )

    specificity = (
        tn /
        (tn + fp + EPS)
    )

    return (
        dice,
        precision,
        recall,
        iou,
        specificity
    )


global_metrics = calculate_metrics(
    global_tp,
    global_fp,
    global_fn,
    global_tn
)

print("=" * 70)
print("FROZEN U-NET PED SEGMENTATION DIAGNOSIS")
print("=" * 70)

print("\nGLOBAL CONFUSION MATRIX")

print("TP:", global_tp)
print("FP:", global_fp)
print("FN:", global_fn)
print("TN:", global_tn)

print("\nGLOBAL METRICS")

print("Dice       :", global_metrics[0])
print("Precision  :", global_metrics[1])
print("Recall     :", global_metrics[2])
print("IoU        :", global_metrics[3])
print("Specificity:", global_metrics[4])

print("\nTumor pixels in GT:")
print(global_tp + global_fn)

print("\nTumor pixels predicted:")
print(global_tp + global_fp)

print(
    "\nPredicted / GT tumor volume ratio:",
    (global_tp + global_fp) /
    (global_tp + global_fn + EPS)
)


# ============================================================
# PATIENT METRICS
# ============================================================

records = []

for patient, values in patient_stats.items():

    metrics = calculate_metrics(
        values["tp"],
        values["fp"],
        values["fn"],
        values["tn"]
    )

    gt_pixels = (
        values["tp"] +
        values["fn"]
    )

    predicted_pixels = (
        values["tp"] +
        values["fp"]
    )

    records.append({
        "patient": patient,

        "dice": metrics[0],
        "precision": metrics[1],
        "recall": metrics[2],
        "iou": metrics[3],
        "specificity": metrics[4],

        "tp": values["tp"],
        "fp": values["fp"],
        "fn": values["fn"],
        "tn": values["tn"],

        "gt_tumor_pixels":
            gt_pixels,

        "predicted_tumor_pixels":
            predicted_pixels,

        "pred_gt_volume_ratio":
            predicted_pixels /
            (gt_pixels + EPS)
    })


df = pd.DataFrame(records)

df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "patient_segmentation_diagnosis.csv"
    ),
    index=False
)


print("\n" + "=" * 70)
print("PATIENT-LEVEL SUMMARY")
print("=" * 70)

for metric in [
    "dice",
    "precision",
    "recall",
    "iou",
    "pred_gt_volume_ratio"
]:

    print(
        f"\n{metric}:"
    )

    print(
        " mean   =",
        df[metric].mean()
    )

    print(
        " median =",
        df[metric].median()
    )


print("\nLowest Dice patients:")

print(
    df.sort_values("dice")[
        [
            "patient",
            "dice",
            "precision",
            "recall",
            "pred_gt_volume_ratio"
        ]
    ].head(10).to_string(index=False)
)


print("\nHighest Dice patients:")

print(
    df.sort_values(
        "dice",
        ascending=False
    )[
        [
            "patient",
            "dice",
            "precision",
            "recall",
            "pred_gt_volume_ratio"
        ]
    ].head(10).to_string(index=False)
)


print("\nSaved patient-level diagnosis.")

print("=" * 70)

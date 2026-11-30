import os
import sys
import glob
import time
import numpy as np
import pandas as pd
import torch

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = os.environ.get(
    "CAMUF_PROJECT_ROOT",
    "/home/pa_ss26_fayaz_group3/"
    "Uncertainity_aware_Medical_imaage_segmentation"
)

sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from src.unet import UNet

IMAGE_DIR = os.path.join(
    PROJECT_ROOT,
    "data/processed_multimodal/images"
)

MASK_DIR = os.path.join(
    PROJECT_ROOT,
    "data/processed_multimodal/masks"
)

SPLIT_FILE = os.path.join(
    PROJECT_ROOT,
    "data/splits/test_patients.npy"
)

CHECKPOINT_PATH = os.path.join(
    PROJECT_ROOT,
    "results/models/unet_multimodal_best.pth"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "external_validation/brats_peds/"
    "adult_control"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

THRESHOLD = 0.5
EPS = 1e-8


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("=" * 72)
print("ADULT BRATS FROZEN U-NET CONTROL")
print("=" * 72)

print("Device:", device)


# ============================================================
# LOAD EXACT TEST SPLIT
# ============================================================

test_patients = np.load(
    SPLIT_FILE,
    allow_pickle=True
)

test_patient_set = set(
    test_patients
)


def get_patient_id(path):

    filename = os.path.basename(path)

    return filename.split(
        "_slice_"
    )[0]


all_images = sorted(
    glob.glob(
        os.path.join(
            IMAGE_DIR,
            "*.npy"
        )
    )
)

test_images = [
    path
    for path in all_images
    if get_patient_id(path)
    in test_patient_set
]

print(
    "Test patients:",
    len(test_patients)
)

print(
    "Test slices:",
    len(test_images)
)

if len(test_images) != 16434:
    print(
        "WARNING: expected 16434 test slices."
    )


# ============================================================
# LOAD SAME FROZEN MODEL
# ============================================================

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device
)

state_dict = checkpoint[
    "model_state_dict"
]

input_channels = checkpoint.get(
    "input_channels",
    4
)

dropout = checkpoint.get(
    "dropout",
    0.2
)

model = UNet(
    in_channels=input_channels,
    out_channels=1,
    dropout=dropout
).to(device)

model.load_state_dict(
    state_dict
)

# IMPORTANT:
# deterministic inference
model.eval()

print("\nFrozen model loaded.")

print(
    "Checkpoint epoch:",
    checkpoint.get("epoch")
)

print(
    "Checkpoint validation Dice:",
    checkpoint.get(
        "validation_dice"
    )
)

print(
    "Input channels:",
    input_channels
)

print(
    "Dropout:",
    dropout
)


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    tp,
    fp,
    fn,
    tn
):

    dice = (
        2 * tp /
        (
            2 * tp
            + fp
            + fn
            + EPS
        )
    )

    precision = (
        tp /
        (
            tp
            + fp
            + EPS
        )
    )

    recall = (
        tp /
        (
            tp
            + fn
            + EPS
        )
    )

    iou = (
        tp /
        (
            tp
            + fp
            + fn
            + EPS
        )
    )

    specificity = (
        tn /
        (
            tn
            + fp
            + EPS
        )
    )

    return {
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "iou": iou,
        "specificity": specificity
    }


# ============================================================
# INFERENCE
# ============================================================

patient_stats = {}

global_tp = 0
global_fp = 0
global_fn = 0
global_tn = 0

start_time = time.time()


with torch.no_grad():

    for i, image_path in enumerate(
        test_images
    ):

        filename = os.path.basename(
            image_path
        )

        mask_path = os.path.join(
            MASK_DIR,
            filename
        )

        if not os.path.exists(mask_path):
            raise FileNotFoundError(
                mask_path
            )

        image = np.load(
            image_path
        ).astype(np.float32)

        mask = (
            np.load(mask_path)[0]
            > 0.5
        )

        x = torch.from_numpy(
            image
        ).unsqueeze(0).to(device)

        logits = model(x)

        probability = torch.sigmoid(
            logits
        )[0, 0].cpu().numpy()

        prediction = (
            probability >= THRESHOLD
        )

        tp = int(
            np.logical_and(
                prediction,
                mask
            ).sum()
        )

        fp = int(
            np.logical_and(
                prediction,
                ~mask
            ).sum()
        )

        fn = int(
            np.logical_and(
                ~prediction,
                mask
            ).sum()
        )

        tn = int(
            np.logical_and(
                ~prediction,
                ~mask
            ).sum()
        )

        global_tp += tp
        global_fp += fp
        global_fn += fn
        global_tn += tn

        patient = get_patient_id(
            image_path
        )

        if patient not in patient_stats:

            patient_stats[patient] = {
                "tp": 0,
                "fp": 0,
                "fn": 0,
                "tn": 0
            }

        patient_stats[
            patient
        ]["tp"] += tp

        patient_stats[
            patient
        ]["fp"] += fp

        patient_stats[
            patient
        ]["fn"] += fn

        patient_stats[
            patient
        ]["tn"] += tn

        if (
            (i + 1) % 1000 == 0
            or i == 0
        ):

            print(
                f"Processed "
                f"{i+1}/{len(test_images)}"
            )


# ============================================================
# GLOBAL RESULTS
# ============================================================

global_metrics = calculate_metrics(
    global_tp,
    global_fp,
    global_fn,
    global_tn
)

gt_tumor = (
    global_tp
    + global_fn
)

predicted_tumor = (
    global_tp
    + global_fp
)

volume_ratio = (
    predicted_tumor /
    (gt_tumor + EPS)
)


print("\n" + "=" * 72)
print("ADULT GLOBAL RESULTS")
print("=" * 72)

print("TP:", global_tp)
print("FP:", global_fp)
print("FN:", global_fn)
print("TN:", global_tn)

print()

print(
    "Dice:",
    global_metrics["dice"]
)

print(
    "Precision:",
    global_metrics["precision"]
)

print(
    "Recall:",
    global_metrics["recall"]
)

print(
    "IoU:",
    global_metrics["iou"]
)

print(
    "Specificity:",
    global_metrics["specificity"]
)

print()

print(
    "GT tumor pixels:",
    gt_tumor
)

print(
    "Predicted tumor pixels:",
    predicted_tumor
)

print(
    "Predicted / GT tumor volume ratio:",
    volume_ratio
)


# ============================================================
# PATIENT RESULTS
# ============================================================

records = []

for patient, values in (
    patient_stats.items()
):

    metrics = calculate_metrics(
        values["tp"],
        values["fp"],
        values["fn"],
        values["tn"]
    )

    gt_pixels = (
        values["tp"]
        + values["fn"]
    )

    predicted_pixels = (
        values["tp"]
        + values["fp"]
    )

    records.append({
        "patient": patient,

        "dice":
            metrics["dice"],

        "precision":
            metrics["precision"],

        "recall":
            metrics["recall"],

        "iou":
            metrics["iou"],

        "specificity":
            metrics["specificity"],

        "tp":
            values["tp"],

        "fp":
            values["fp"],

        "fn":
            values["fn"],

        "tn":
            values["tn"],

        "gt_tumor_pixels":
            gt_pixels,

        "predicted_tumor_pixels":
            predicted_pixels,

        "pred_gt_volume_ratio":
            predicted_pixels /
            (gt_pixels + EPS)
    })


df = pd.DataFrame(
    records
)

df = df.sort_values(
    "patient"
)

output_csv = os.path.join(
    OUTPUT_DIR,
    "adult_test_patient_metrics.csv"
)

df.to_csv(
    output_csv,
    index=False
)


# ============================================================
# PATIENT SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("ADULT PATIENT-LEVEL RESULTS")
print("=" * 72)

print(
    "Patients:",
    len(df)
)

for metric in [
    "dice",
    "precision",
    "recall",
    "iou",
    "pred_gt_volume_ratio"
]:

    values = df[metric]

    print(
        f"\n{metric}"
    )

    print(
        "Mean:",
        values.mean()
    )

    print(
        "SD:",
        values.std(ddof=1)
    )

    print(
        "Median:",
        values.median()
    )

    print(
        "Q1:",
        values.quantile(0.25)
    )

    print(
        "Q3:",
        values.quantile(0.75)
    )


elapsed = (
    time.time()
    - start_time
)

print("\n" + "=" * 72)
print("CONTROL COMPLETE")
print("=" * 72)

print(
    "Runtime seconds:",
    elapsed
)

print(
    "Seconds per slice:",
    elapsed /
    len(test_images)
)

print(
    "Saved:",
    output_csv
)

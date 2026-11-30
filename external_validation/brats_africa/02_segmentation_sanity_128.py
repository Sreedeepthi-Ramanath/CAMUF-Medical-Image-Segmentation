import os
import sys
import glob
import time
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = os.environ.get(
    "CAMUF_PROJECT_ROOT",
    "/home/pa_ss26_fayaz_group3/"
    "Uncertainity_aware_Medical_imaage_segmentation"
)

sys.path.insert(0, PROJECT_ROOT)

from src.unet import UNet


# ============================================================
# PATHS
# ============================================================

IMAGE_DIR = os.path.join(
    PROJECT_ROOT,
    "external_validation/brats_africa/"
    "processed_128/images"
)

MASK_DIR = os.path.join(
    PROJECT_ROOT,
    "external_validation/brats_africa/"
    "processed_128/masks"
)

CHECKPOINT = os.path.join(
    PROJECT_ROOT,
    "results/models/unet_multimodal_best.pth"
)

RESULT_DIR = os.path.join(
    PROJECT_ROOT,
    "external_validation/brats_africa/"
    "results/segmentation"
)

FIGURE_DIR = os.path.join(
    PROJECT_ROOT,
    "external_validation/brats_africa/"
    "figures/segmentation"
)

PRED_DIR = os.path.join(
    RESULT_DIR,
    "probabilities"
)

os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

THRESHOLD = 0.5
EPS = 1e-8

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("=" * 70)
print("EXTERNAL BRATS-AFRICA GLIOMA SEGMENTATION EVALUATION")
print("=" * 70)
print("Device:", device)
print("Checkpoint:", CHECKPOINT)


# ============================================================
# LOAD FROZEN MODEL
# ============================================================

checkpoint = torch.load(
    CHECKPOINT,
    map_location=device
)

print("\nCheckpoint metadata:")
for key in [
    "epoch",
    "validation_dice",
    "input_channels",
    "dropout",
    "learning_rate",
]:
    if key in checkpoint:
        print(f"  {key}: {checkpoint[key]}")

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
    checkpoint["model_state_dict"]
)

# CRITICAL:
# deterministic inference; dropout disabled
model.eval()

print("\nFrozen model loaded successfully.")
print("Input channels:", input_channels)
print("Dropout:", dropout)


# ============================================================
# DICE
# ============================================================

def dice_score(pred, target):
    pred = pred.astype(np.float32)
    target = target.astype(np.float32)

    intersection = (
        pred * target
    ).sum()

    denominator = (
        pred.sum() +
        target.sum()
    )

    if denominator == 0:
        return 1.0

    return (
        2.0 * intersection
        / (denominator + EPS)
    )


# ============================================================
# DATA
# ============================================================

image_files = sorted(
    glob.glob(
        os.path.join(
            IMAGE_DIR,
            "*.npy"
        )
    )
)

print(
    "\nExternal slices:",
    len(image_files)
)

if len(image_files) == 0:
    raise RuntimeError(
        "No processed BraTS-Africa slices found."
    )


# ============================================================
# INFERENCE
# ============================================================

records = []

start_time = time.time()

with torch.no_grad():

    for index, image_path in enumerate(
        image_files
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

        mask = np.load(
            mask_path
        ).astype(np.float32)[0]

        x = torch.from_numpy(
            image
        ).unsqueeze(0).to(device)

        logits = model(x)

        probability = torch.sigmoid(
            logits
        )[0, 0].cpu().numpy()

        prediction = (
            probability >= THRESHOLD
        ).astype(np.float32)

        dice = dice_score(
            prediction,
            mask
        )

        # ----------------------------------------------------
        # Parse patient + slice from filename
        #
        # Example:
        # BraTS-SSA-00002-000_slice_008.npy
        # ----------------------------------------------------

        stem = filename.replace(
            ".npy",
            ""
        )

        patient = stem.split(
            "_slice_"
        )[0]

        slice_idx = int(
            stem.split(
                "_slice_"
            )[1]
        )

        gt_pixels = int(
            mask.sum()
        )

        pred_pixels = int(
            prediction.sum()
        )

        error_pixels = int(
            np.not_equal(
                prediction,
                mask
            ).sum()
        )

        records.append({
            "patient": patient,
            "slice": slice_idx,
            "filename": filename,
            "dice": float(dice),
            "gt_pixels": gt_pixels,
            "pred_pixels": pred_pixels,
            "error_pixels": error_pixels,
        })

        # Save probability, not just binary prediction.
        # This can be reused later.
        np.save(
            os.path.join(
                PRED_DIR,
                filename
            ),
            probability.astype(
                np.float32
            )
        )

        if (
            (index + 1) % 100 == 0
            or index == 0
        ):
            print(
                f"Processed "
                f"{index + 1}/"
                f"{len(image_files)}"
            )


elapsed = time.time() - start_time


# ============================================================
# SLICE-LEVEL RESULTS
# ============================================================

df = pd.DataFrame(
    records
)

slice_csv = os.path.join(
    RESULT_DIR,
    "slice_metrics.csv"
)

df.to_csv(
    slice_csv,
    index=False
)


# ============================================================
# PATIENT-LEVEL VOLUMETRIC DICE
# ============================================================

patient_records = []

for patient, group in df.groupby(
    "patient"
):

    intersections = 0
    pred_total = 0
    gt_total = 0
    total_error = 0

    for filename in group[
        "filename"
    ]:

        mask = np.load(
            os.path.join(
                MASK_DIR,
                filename
            )
        )[0]

        probability = np.load(
            os.path.join(
                PRED_DIR,
                filename
            )
        )

        prediction = (
            probability >= THRESHOLD
        ).astype(np.float32)

        intersections += (
            prediction * mask
        ).sum()

        pred_total += (
            prediction.sum()
        )

        gt_total += (
            mask.sum()
        )

        total_error += (
            prediction != mask
        ).sum()

    patient_dice = (
        2.0 * intersections
        / (
            pred_total +
            gt_total +
            EPS
        )
    )

    patient_records.append({
        "patient": patient,
        "dice": float(
            patient_dice
        ),
        "n_slices": int(
            len(group)
        ),
        "gt_pixels": int(
            gt_total
        ),
        "pred_pixels": int(
            pred_total
        ),
        "error_pixels": int(
            total_error
        ),
    })


patient_df = pd.DataFrame(
    patient_records
)

patient_csv = os.path.join(
    RESULT_DIR,
    "patient_metrics.csv"
)

patient_df.to_csv(
    patient_csv,
    index=False
)


# ============================================================
# SUMMARY STATISTICS
# ============================================================

patient_dice_values = (
    patient_df["dice"].values
)

q1 = np.percentile(
    patient_dice_values,
    25
)

median = np.median(
    patient_dice_values
)

q3 = np.percentile(
    patient_dice_values,
    75
)

mean_dice = np.mean(
    patient_dice_values
)

std_dice = np.std(
    patient_dice_values,
    ddof=1
)

# ------------------------------------------------------------
# Global pooled Dice
# ------------------------------------------------------------

global_intersection = 0
global_pred = 0
global_gt = 0

for filename in df["filename"]:

    mask = np.load(
        os.path.join(
            MASK_DIR,
            filename
        )
    )[0]

    probability = np.load(
        os.path.join(
            PRED_DIR,
            filename
        )

    )

    prediction = (
        probability >= THRESHOLD
    ).astype(np.float32)

    global_intersection += (
        prediction * mask
    ).sum()

    global_pred += (
        prediction.sum()
    )

    global_gt += (
        mask.sum()
    )

global_dice = (
    2.0 * global_intersection
    / (
        global_pred +
        global_gt +
        EPS
    )
)


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n" + "=" * 70)
print("EXTERNAL SEGMENTATION RESULTS")
print("=" * 70)

print(
    "Patients:",
    len(patient_df)
)

print(
    "Slices:",
    len(df)
)

print(
    "\nPatient-level Dice"
)

print(
    "Mean:",
    mean_dice
)

print(
    "SD:",
    std_dice
)

print(
    "Median:",
    median
)

print(
    "Q1:",
    q1
)

print(
    "Q3:",
    q3
)

print(
    "\nGlobal pooled Dice:",
    global_dice
)

print(
    "\nBest patient:",
    patient_df.loc[
        patient_df["dice"].idxmax(),
        ["patient", "dice"]
    ].to_dict()
)

print(
    "Worst patient:",
    patient_df.loc[
        patient_df["dice"].idxmin(),
        ["patient", "dice"]
    ].to_dict()
)

print(
    "\nRuntime seconds:",
    elapsed
)

print(
    "Seconds per slice:",
    elapsed / len(df)
)


# ============================================================
# SAVE SUMMARY
# ============================================================

summary_path = os.path.join(
    RESULT_DIR,
    "summary.txt"
)

with open(
    summary_path,
    "w"
) as f:

    f.write(
        "BraTS-Africa Glioma External Segmentation Evaluation\n"
    )

    f.write(
        "Frozen Adult BraTS 2023 multimodal U-Net\n\n"
    )

    f.write(
        f"Patients: {len(patient_df)}\n"
    )

    f.write(
        f"Slices: {len(df)}\n"
    )

    f.write(
        f"Threshold: {THRESHOLD}\n\n"
    )

    f.write(
        f"Patient Dice mean: {mean_dice}\n"
    )

    f.write(
        f"Patient Dice SD: {std_dice}\n"
    )

    f.write(
        f"Patient Dice median: {median}\n"
    )

    f.write(
        f"Patient Dice Q1: {q1}\n"
    )

    f.write(
        f"Patient Dice Q3: {q3}\n"
    )

    f.write(
        f"Global pooled Dice: {global_dice}\n"
    )

    f.write(
        f"Runtime seconds: {elapsed}\n"
    )


# ============================================================
# QUALITATIVE CASES
# ============================================================

sorted_patients = patient_df.sort_values(
    "dice"
).reset_index(drop=True)

case_indices = {
    "worst": 0,
    "median": len(sorted_patients) // 2,
    "best": len(sorted_patients) - 1,
}

for case_name, patient_index in (
    case_indices.items()
):

    patient = sorted_patients.iloc[
        patient_index
    ]["patient"]

    patient_slices = df[
        df["patient"] == patient
    ].copy()

    # Pick slice with largest GT tumor area
    representative = (
        patient_slices
        .sort_values(
            "gt_pixels",
            ascending=False
        )
        .iloc[0]
    )

    filename = representative[
        "filename"
    ]

    image = np.load(
        os.path.join(
            IMAGE_DIR,
            filename
        )
    )

    mask = np.load(
        os.path.join(
            MASK_DIR,
            filename
        )
    )[0]

    probability = np.load(
        os.path.join(
            PRED_DIR,
            filename
        )
    )

    prediction = (
        probability >= THRESHOLD
    )

    error = (
        prediction != mask
    )

    fig, axes = plt.subplots(
        1,
        5,
        figsize=(18, 4)
    )

    axes[0].imshow(
        image[0],
        cmap="gray"
    )
    axes[0].set_title(
        "FLAIR"
    )

    axes[1].imshow(
        mask,
        cmap="gray"
    )
    axes[1].set_title(
        "Ground Truth"
    )

    axes[2].imshow(
        probability,
        cmap="viridis",
        vmin=0,
        vmax=1
    )
    axes[2].set_title(
        "Segmentation Probability"
    )

    axes[3].imshow(
        prediction,
        cmap="gray"
    )
    axes[3].set_title(
        "Prediction"
    )

    axes[4].imshow(
        error,
        cmap="gray"
    )
    axes[4].set_title(
        "Error"
    )

    for ax in axes:
        ax.axis("off")

    patient_dice = float(
        sorted_patients.iloc[
            patient_index
        ]["dice"]
    )

    fig.suptitle(
        f"{case_name.upper()} external case | "
        f"{patient} | "
        f"Patient Dice={patient_dice:.4f}"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            FIGURE_DIR,
            f"{case_name}_{patient}.png"
        ),
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


print("\nSaved:")
print(" ", slice_csv)
print(" ", patient_csv)
print(" ", summary_path)
print(" ", PRED_DIR)
print(" ", FIGURE_DIR)

print("\nSEGMENTATION EVALUATION COMPLETE")

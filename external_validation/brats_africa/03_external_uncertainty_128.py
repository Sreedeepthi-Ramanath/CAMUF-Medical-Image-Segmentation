import os
import sys
import glob
import time
import numpy as np
import pandas as pd
import torch

# ============================================================
# PROJECT
# ============================================================

PROJECT_ROOT = os.environ.get(
    "CAMUF_PROJECT_ROOT",
    "/home/pa_ss26_fayaz_group3/"
    "Uncertainity_aware_Medical_imaage_segmentation"
)

sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from src.unet import UNet

from src.uncertainty_methods.mc_dropout import (
    mc_dropout_prediction
)

from src.uncertainty_methods.tta import (
    enhanced_tta_prediction
)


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

BASELINE_CHECKPOINT = os.path.join(
    PROJECT_ROOT,
    "results/models/unet_multimodal_best.pth"
)

ENSEMBLE_PATHS = [
    os.path.join(
        PROJECT_ROOT,
        "results/models/ensemble/"
        "unet_multimodal_seed_42.pth"
    ),
    os.path.join(
        PROJECT_ROOT,
        "results/models/ensemble/"
        "unet_multimodal_seed_123.pth"
    ),
    os.path.join(
        PROJECT_ROOT,
        "results/models/ensemble/"
        "unet_multimodal_seed_456.pth"
    ),
]

RESULT_ROOT = os.path.join(
    PROJECT_ROOT,
    "external_validation/brats_africa/"
    "results/uncertainty"
)

METHOD_DIRS = {
    method: os.path.join(
        RESULT_ROOT,
        method
    )
    for method in [
        "mc",
        "tta",
        "ensemble"
    ]
}

for method_dir in METHOD_DIRS.values():
    os.makedirs(
        method_dir,
        exist_ok=True
    )


# ============================================================
# SETTINGS
# ============================================================

MC_SAMPLES = 30
SEG_THRESHOLD = 0.5

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("=" * 70)
print("BRATS-AFRICA EXTERNAL UNCERTAINTY CACHE GENERATION")
print("=" * 70)

print("Device:", device)
print("MC samples:", MC_SAMPLES)
print("TTA: enhanced")
print("Ensemble models:", len(ENSEMBLE_PATHS))


# ============================================================
# REPRODUCIBILITY
# ============================================================

np.random.seed(42)
torch.manual_seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


# ============================================================
# MODEL LOADING
# ============================================================

def load_model(checkpoint_path):

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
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

    else:
        state_dict = checkpoint
        input_channels = 4
        dropout = 0.2

    model = UNet(
        in_channels=input_channels,
        out_channels=1,
        dropout=dropout
    ).to(device)

    model.load_state_dict(
        state_dict
    )

    model.eval()

    return model


print("\nLoading baseline model...")

baseline_model = load_model(
    BASELINE_CHECKPOINT
)

print("Baseline loaded.")


print("\nLoading ensemble models...")

ensemble_models = []

for path in ENSEMBLE_PATHS:

    print(
        " ",
        os.path.basename(path)
    )

    ensemble_models.append(
        load_model(path)
    )

print(
    "Loaded",
    len(ensemble_models),
    "ensemble models."
)


# ============================================================
# ENSEMBLE INFERENCE
# ============================================================

def external_ensemble_prediction(
    models,
    image_tensor
):

    predictions = []

    image_tensor = image_tensor.to(
        device,
        non_blocking=True
    )

    with torch.no_grad():

        for model in models:

            model.eval()

            logits = model(
                image_tensor
            )

            probability = torch.sigmoid(
                logits
            )

            predictions.append(
                probability.cpu()
            )

    all_predictions = torch.stack(
        predictions,
        dim=0
    )

    mean_prediction = (
        all_predictions.mean(
            dim=0
        )
    )

    uncertainty = (
        all_predictions.var(
            dim=0,
            unbiased=False
        )
    )

    return (
        mean_prediction.numpy(),
        uncertainty.numpy()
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

if len(image_files) == 0:
    raise RuntimeError(
        "No BraTS-Africa images found."
    )

print(
    "\nSlices:",
    len(image_files)
)


# ============================================================
# METRIC HELPERS
# ============================================================

def dice_score(pred, target):

    intersection = (
        pred * target
    ).sum()

    denominator = (
        pred.sum()
        + target.sum()
    )

    if denominator == 0:
        return 1.0

    return (
        2.0 * intersection
        / (denominator + 1e-8)
    )


# ============================================================
# INFERENCE
# ============================================================

records = []

start = time.time()


for i, image_path in enumerate(
    image_files
):

    filename = os.path.basename(
        image_path
    )

    mask_path = os.path.join(
        MASK_DIR,
        filename
    )

    image = np.load(
        image_path
    ).astype(np.float32)

    mask = np.load(
        mask_path
    ).astype(np.float32)[0]

    x = torch.from_numpy(
        image
    ).unsqueeze(0)

    # ========================================================
    # MC DROPOUT
    # ========================================================

    mc_mean, mc_unc, _ = (
        mc_dropout_prediction(
            model=baseline_model,
            image_tensor=x,
            device=device,
            num_samples=MC_SAMPLES
        )
    )

    mc_mean = mc_mean[
        0, 0
    ].astype(np.float32)

    mc_unc = mc_unc[
        0, 0
    ].astype(np.float32)

    # Important:
    # MC function enables dropout.
    # Return baseline to deterministic eval mode before TTA.
    baseline_model.eval()


    # ========================================================
    # ENHANCED TTA
    # ========================================================

    tta_mean, tta_unc, _ = (
        enhanced_tta_prediction(
            model=baseline_model,
            image_tensor=x,
            device=device
        )
    )

    tta_mean = tta_mean[
        0, 0
    ].astype(np.float32)

    tta_unc = tta_unc[
        0, 0
    ].astype(np.float32)


    # ========================================================
    # DEEP ENSEMBLE
    # ========================================================

    ens_mean, ens_unc = (
        external_ensemble_prediction(
            ensemble_models,
            x
        )
    )

    ens_mean = ens_mean[
        0, 0
    ].astype(np.float32)

    ens_unc = ens_unc[
        0, 0
    ].astype(np.float32)


    # ========================================================
    # SAVE CACHES
    # ========================================================

    np.savez_compressed(
        os.path.join(
            METHOD_DIRS["mc"],
            filename.replace(
                ".npy",
                ".npz"
            )
        ),
        mean=mc_mean,
        uncertainty=mc_unc
    )

    np.savez_compressed(
        os.path.join(
            METHOD_DIRS["tta"],
            filename.replace(
                ".npy",
                ".npz"
            )
        ),
        mean=tta_mean,
        uncertainty=tta_unc
    )

    np.savez_compressed(
        os.path.join(
            METHOD_DIRS["ensemble"],
            filename.replace(
                ".npy",
                ".npz"
            )
        ),
        mean=ens_mean,
        uncertainty=ens_unc
    )


    # ========================================================
    # SEGMENTATION DICE FOR EACH METHOD
    # ========================================================

    mc_pred = (
        mc_mean >= SEG_THRESHOLD
    ).astype(np.float32)

    tta_pred = (
        tta_mean >= SEG_THRESHOLD
    ).astype(np.float32)

    ens_pred = (
        ens_mean >= SEG_THRESHOLD
    ).astype(np.float32)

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

    records.append({
        "patient": patient,
        "slice": slice_idx,
        "filename": filename,

        "mc_dice": float(
            dice_score(
                mc_pred,
                mask
            )
        ),

        "tta_dice": float(
            dice_score(
                tta_pred,
                mask
            )
        ),

        "ensemble_dice": float(
            dice_score(
                ens_pred,
                mask
            )
        ),

        "mc_mean_uncertainty":
            float(mc_unc.mean()),

        "tta_mean_uncertainty":
            float(tta_unc.mean()),

        "ensemble_mean_uncertainty":
            float(ens_unc.mean()),
    })


    if (
        (i + 1) % 50 == 0
        or i == 0
    ):

        elapsed = (
            time.time() - start
        )

        rate = (
            elapsed / (i + 1)
        )

        remaining = (
            rate
            * (
                len(image_files)
                - i - 1
            )
        )

        print(
            f"{i+1}/{len(image_files)} "
            f"| elapsed={elapsed:.1f}s "
            f"| ETA={remaining/60:.1f} min"
        )


# ============================================================
# SAVE SUMMARY
# ============================================================

elapsed = time.time() - start

df = pd.DataFrame(
    records
)

csv_path = os.path.join(
    RESULT_ROOT,
    "slice_summary.csv"
)

df.to_csv(
    csv_path,
    index=False
)


print("\n" + "=" * 70)
print("UNCERTAINTY CACHE GENERATION COMPLETE")
print("=" * 70)

print(
    "Slices:",
    len(df)
)

print(
    "Runtime seconds:",
    elapsed
)

print(
    "Runtime minutes:",
    elapsed / 60
)

print(
    "\nMean slice Dice:"
)

print(
    "MC:",
    df["mc_dice"].mean()
)

print(
    "TTA:",
    df["tta_dice"].mean()
)

print(
    "Ensemble:",
    df["ensemble_dice"].mean()
)

print(
    "\nMean raw uncertainty:"
)

print(
    "MC:",
    df[
        "mc_mean_uncertainty"
    ].mean()
)

print(
    "TTA:",
    df[
        "tta_mean_uncertainty"
    ].mean()
)

print(
    "Ensemble:",
    df[
        "ensemble_mean_uncertainty"
    ].mean()
)

print(
    "\nSaved:"
)

print(
    csv_path
)

for method, path in (
    METHOD_DIRS.items()
):
    print(
        method,
        len(
            glob.glob(
                os.path.join(
                    path,
                    "*.npz"
                )
            )
        ),
        "cache files"
    )

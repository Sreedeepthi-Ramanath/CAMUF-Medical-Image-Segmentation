from __future__ import annotations

import gc
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(
    os.environ.get(
        "CAMUF_PROJECT_ROOT",
        "/home/pa_ss26_fayaz_group3/"
        "Uncertainity_aware_Medical_imaage_segmentation"
    )
)

EXPERIMENT_DIR = (
    PROJECT_ROOT
    / "resolution_240_experiment"
)

IMAGE_DIR = (
    EXPERIMENT_DIR
    / "data"
    / "images"
)

MASK_DIR = (
    EXPERIMENT_DIR
    / "data"
    / "masks"
)

SPLIT_DIR = (
    EXPERIMENT_DIR
    / "splits"
)

CHECKPOINT_DIR = (
    EXPERIMENT_DIR
    / "checkpoints"
)

RESULT_DIR = (
    EXPERIMENT_DIR
    / "results"
    / "metrics"
)

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# EXPERIMENT PARAMETERS
# ============================================================

# IMPORTANT:
# Keep this fixed so all ensemble members use exactly
# the same patient-level train/validation partition
# as the original 240 model.
SPLIT_SEED = 42

VALIDATION_FRACTION = 0.10

# Independent ensemble members.
MODEL_SEEDS = [
    123,
    999,
]

BATCH_SIZE = 4
NUM_WORKERS = 4

NUM_EPOCHS = 20
LEARNING_RATE = 1e-4

DROPOUT = 0.20

IN_CHANNELS = 4
OUT_CHANNELS = 1

USE_AMP = True


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed: int):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# PATIENT HELPERS
# ============================================================

def get_patient_id(
    filename: str,
) -> str:

    return filename.split(
        "_slice_"
    )[0]


def load_patient_ids(
    path: Path,
) -> list[str]:

    values = np.load(
        path,
        allow_pickle=True,
    )

    return [
        str(value)
        for value in values
    ]


def build_fixed_patient_split(
    patient_ids: list[str],
):

    """
    Reconstruct exactly the same internal 90/10
    patient-level segmentation split used by Model 1.

    SPLIT_SEED remains 42 for every ensemble member.
    """

    patient_ids = sorted(
        set(patient_ids)
    )

    rng = np.random.default_rng(
        SPLIT_SEED
    )

    shuffled = np.array(
        patient_ids,
        dtype=object,
    )

    rng.shuffle(
        shuffled
    )

    number_validation = max(
        1,
        int(
            round(
                len(shuffled)
                * VALIDATION_FRACTION
            )
        ),
    )

    validation_patients = set(
        shuffled[
            :number_validation
        ].tolist()
    )

    training_patients = set(
        shuffled[
            number_validation:
        ].tolist()
    )

    return (
        training_patients,
        validation_patients,
    )


def collect_files(
    patient_ids: set[str],
):

    files = []

    for image_path in IMAGE_DIR.glob(
        "*.npy"
    ):

        patient = get_patient_id(
            image_path.name
        )

        if patient in patient_ids:

            mask_path = (
                MASK_DIR
                / image_path.name
            )

            if not mask_path.exists():

                raise FileNotFoundError(
                    f"Missing mask:\n"
                    f"{mask_path}"
                )

            files.append(
                image_path
            )

    return sorted(files)


# ============================================================
# DATASET
# ============================================================

class BraTS240Dataset(Dataset):

    def __init__(
        self,
        image_files,
    ):

        self.image_files = (
            image_files
        )

    def __len__(self):

        return len(
            self.image_files
        )

    def __getitem__(
        self,
        index,
    ):

        image_path = (
            self.image_files[
                index
            ]
        )

        mask_path = (
            MASK_DIR
            / image_path.name
        )

        image = np.load(
            image_path
        ).astype(
            np.float32
        )

        mask = np.load(
            mask_path
        ).astype(
            np.float32
        )

        if image.shape != (
            4,
            240,
            240,
        ):

            raise ValueError(
                f"Unexpected image shape "
                f"{image.shape}: "
                f"{image_path.name}"
            )

        if mask.shape != (
            240,
            240,
        ):

            raise ValueError(
                f"Unexpected mask shape "
                f"{mask.shape}: "
                f"{mask_path.name}"
            )

        mask = np.expand_dims(
            mask,
            axis=0,
        )

        return (
            torch.from_numpy(
                image
            ),
            torch.from_numpy(
                mask
            ),
        )


# ============================================================
# EXACT SAME U-NET AS MODEL 1
# ============================================================

class DoubleConv(nn.Module):

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float,
    ):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),

            nn.BatchNorm2d(
                out_channels
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.Dropout2d(
                p=dropout
            ),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),

            nn.BatchNorm2d(
                out_channels
            ),

            nn.ReLU(
                inplace=True
            ),
        )

    def forward(
        self,
        x,
    ):

        return self.block(x)


class UNet240(nn.Module):

    def __init__(
        self,
        in_channels=4,
        out_channels=1,
        dropout=0.20,
    ):

        super().__init__()

        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2,
        )

        self.enc1 = DoubleConv(
            in_channels,
            32,
            dropout,
        )

        self.enc2 = DoubleConv(
            32,
            64,
            dropout,
        )

        self.enc3 = DoubleConv(
            64,
            128,
            dropout,
        )

        self.enc4 = DoubleConv(
            128,
            256,
            dropout,
        )

        self.bottleneck = DoubleConv(
            256,
            512,
            dropout,
        )

        self.up4 = nn.ConvTranspose2d(
            512,
            256,
            kernel_size=2,
            stride=2,
        )

        self.dec4 = DoubleConv(
            512,
            256,
            dropout,
        )

        self.up3 = nn.ConvTranspose2d(
            256,
            128,
            kernel_size=2,
            stride=2,
        )

        self.dec3 = DoubleConv(
            256,
            128,
            dropout,
        )

        self.up2 = nn.ConvTranspose2d(
            128,
            64,
            kernel_size=2,
            stride=2,
        )

        self.dec2 = DoubleConv(
            128,
            64,
            dropout,
        )

        self.up1 = nn.ConvTranspose2d(
            64,
            32,
            kernel_size=2,
            stride=2,
        )

        self.dec1 = DoubleConv(
            64,
            32,
            dropout,
        )

        self.output = nn.Conv2d(
            32,
            out_channels,
            kernel_size=1,
        )

    def forward(
        self,
        x,
    ):

        e1 = self.enc1(x)

        e2 = self.enc2(
            self.pool(e1)
        )

        e3 = self.enc3(
            self.pool(e2)
        )

        e4 = self.enc4(
            self.pool(e3)
        )

        bottleneck = (
            self.bottleneck(
                self.pool(e4)
            )
        )

        d4 = self.up4(
            bottleneck
        )

        d4 = torch.cat(
            [d4, e4],
            dim=1,
        )

        d4 = self.dec4(
            d4
        )

        d3 = self.up3(
            d4
        )

        d3 = torch.cat(
            [d3, e3],
            dim=1,
        )

        d3 = self.dec3(
            d3
        )

        d2 = self.up2(
            d3
        )

        d2 = torch.cat(
            [d2, e2],
            dim=1,
        )

        d2 = self.dec2(
            d2
        )

        d1 = self.up1(
            d2
        )

        d1 = torch.cat(
            [d1, e1],
            dim=1,
        )

        d1 = self.dec1(
            d1
        )

        return self.output(
            d1
        )


# ============================================================
# LOSS
# ============================================================

class DiceBCELoss(nn.Module):

    def __init__(self):

        super().__init__()

        self.bce = (
            nn.BCEWithLogitsLoss()
        )

    def forward(
        self,
        logits,
        targets,
    ):

        bce_loss = self.bce(
            logits,
            targets,
        )

        probabilities = (
            torch.sigmoid(
                logits
            )
        )

        smooth = 1e-6

        intersection = (
            probabilities
            * targets
        ).sum(
            dim=(1, 2, 3)
        )

        denominator = (
            probabilities.sum(
                dim=(1, 2, 3)
            )
            + targets.sum(
                dim=(1, 2, 3)
            )
        )

        dice = (
            2.0
            * intersection
            + smooth
        ) / (
            denominator
            + smooth
        )

        dice_loss = (
            1.0
            - dice.mean()
        )

        return (
            bce_loss
            + dice_loss
        )


# ============================================================
# DICE
# ============================================================

@torch.no_grad()
def batch_dice(
    logits,
    targets,
):

    probability = torch.sigmoid(
        logits
    )

    prediction = (
        probability
        >= 0.5
    ).float()

    smooth = 1e-6

    intersection = (
        prediction
        * targets
    ).sum(
        dim=(1, 2, 3)
    )

    denominator = (
        prediction.sum(
            dim=(1, 2, 3)
        )
        + targets.sum(
            dim=(1, 2, 3)
        )
    )

    dice = (
        2.0
        * intersection
        + smooth
    ) / (
        denominator
        + smooth
    )

    return float(
        dice.mean().item()
    )


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    loss_function,
    scaler,
    device,
):

    model.train()

    running_loss = 0.0

    for images, masks in loader:

        images = images.to(
            device,
            non_blocking=True,
        )

        masks = masks.to(
            device,
            non_blocking=True,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        with torch.amp.autocast(
            device_type="cuda",
            enabled=(
                USE_AMP
                and device.type
                == "cuda"
            ),
        ):

            logits = model(
                images
            )

            loss = loss_function(
                logits,
                masks,
            )

        scaler.scale(
            loss
        ).backward()

        scaler.step(
            optimizer
        )

        scaler.update()

        running_loss += float(
            loss.item()
        )

    return (
        running_loss
        / max(
            len(loader),
            1,
        )
    )


# ============================================================
# VALIDATION
# ============================================================

@torch.no_grad()
def validate(
    model,
    loader,
    loss_function,
    device,
):

    model.eval()

    running_loss = 0.0
    running_dice = 0.0

    for images, masks in loader:

        images = images.to(
            device,
            non_blocking=True,
        )

        masks = masks.to(
            device,
            non_blocking=True,
        )

        with torch.amp.autocast(
            device_type="cuda",
            enabled=(
                USE_AMP
                and device.type
                == "cuda"
            ),
        ):

            logits = model(
                images
            )

            loss = loss_function(
                logits,
                masks,
            )

        dice = batch_dice(
            logits,
            masks,
        )

        running_loss += float(
            loss.item()
        )

        running_dice += dice

    n = max(
        len(loader),
        1,
    )

    return (
        running_loss / n,
        running_dice / n,
    )


# ============================================================
# TRAIN ONE ENSEMBLE MEMBER
# ============================================================

def train_model(
    seed,
    train_files,
    validation_files,
    train_patient_count,
    validation_patient_count,
    device,
):

    print()
    print("=" * 76)
    print(
        f"TRAINING 240 ENSEMBLE MEMBER - SEED {seed}"
    )
    print("=" * 76)

    checkpoint_path = (
        CHECKPOINT_DIR
        / f"unet_240_ensemble_seed{seed}.pth"
    )

    history_path = (
        RESULT_DIR
        / f"unet_240_ensemble_seed{seed}_history.csv"
    )

    summary_path = (
        RESULT_DIR
        / f"unet_240_ensemble_seed{seed}_summary.json"
    )

    # --------------------------------------------------------
    # Safe restart behavior
    # --------------------------------------------------------

    if checkpoint_path.exists():

        print(
            "Checkpoint already exists:"
        )

        print(
            checkpoint_path
        )

        print(
            "Skipping this ensemble member."
        )

        return

    set_seed(
        seed
    )

    train_dataset = BraTS240Dataset(
        train_files
    )

    validation_dataset = BraTS240Dataset(
        validation_files
    )

    # Separate DataLoader generator ensures that minibatch
    # shuffling differs between ensemble members.
    loader_generator = (
        torch.Generator()
    )

    loader_generator.manual_seed(
        seed
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=(
            NUM_WORKERS > 0
        ),
        generator=loader_generator,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=(
            NUM_WORKERS > 0
        ),
    )

    model = UNet240(
        in_channels=IN_CHANNELS,
        out_channels=OUT_CHANNELS,
        dropout=DROPOUT,
    ).to(
        device
    )

    loss_function = (
        DiceBCELoss()
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(
            USE_AMP
            and device.type
            == "cuda"
        ),
    )

    best_validation_dice = (
        -1.0
    )

    best_epoch = None

    history = []

    training_start = (
        time.time()
    )

    for epoch in range(
        1,
        NUM_EPOCHS + 1,
    ):

        epoch_start = (
            time.time()
        )

        train_loss = (
            train_one_epoch(
                model,
                train_loader,
                optimizer,
                loss_function,
                scaler,
                device,
            )
        )

        (
            validation_loss,
            validation_dice,
        ) = validate(
            model,
            validation_loader,
            loss_function,
            device,
        )

        epoch_minutes = (
            time.time()
            - epoch_start
        ) / 60.0

        print()
        print(
            f"Seed {seed} | "
            f"Epoch "
            f"{epoch:02d}/"
            f"{NUM_EPOCHS:02d}"
        )

        print(
            f"Train loss : "
            f"{train_loss:.6f}"
        )

        print(
            f"Val loss   : "
            f"{validation_loss:.6f}"
        )

        print(
            f"Val Dice   : "
            f"{validation_dice:.6f}"
        )

        print(
            f"Time       : "
            f"{epoch_minutes:.2f} min"
        )

        history.append(
            {
                "seed":
                    seed,

                "epoch":
                    epoch,

                "train_loss":
                    train_loss,

                "validation_loss":
                    validation_loss,

                "validation_dice":
                    validation_dice,

                "epoch_minutes":
                    epoch_minutes,
            }
        )

        if (
            validation_dice
            > best_validation_dice
        ):

            best_validation_dice = (
                validation_dice
            )

            best_epoch = epoch

            torch.save(
                {
                    "model_state_dict":
                        model.state_dict(),

                    "optimizer_state_dict":
                        optimizer.state_dict(),

                    "epoch":
                        epoch,

                    "validation_dice":
                        validation_dice,

                    "seed":
                        seed,

                    "split_seed":
                        SPLIT_SEED,

                    "resolution":
                        240,

                    "in_channels":
                        IN_CHANNELS,

                    "dropout":
                        DROPOUT,
                },
                checkpoint_path,
            )

            print(
                "✓ Saved new best "
                "ensemble checkpoint"
            )

    runtime_minutes = (
        time.time()
        - training_start
    ) / 60.0

    pd.DataFrame(
        history
    ).to_csv(
        history_path,
        index=False,
    )

    summary = {

        "resolution":
            240,

        "ensemble_seed":
            seed,

        "split_seed":
            SPLIT_SEED,

        "train_patients":
            train_patient_count,

        "validation_patients":
            validation_patient_count,

        "training_slices":
            len(train_files),

        "validation_slices":
            len(validation_files),

        "epochs":
            NUM_EPOCHS,

        "batch_size":
            BATCH_SIZE,

        "learning_rate":
            LEARNING_RATE,

        "dropout":
            DROPOUT,

        "best_epoch":
            best_epoch,

        "best_validation_dice":
            best_validation_dice,

        "runtime_minutes":
            runtime_minutes,

        "checkpoint":
            str(
                checkpoint_path
            ),
    }

    with summary_path.open(
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
        )

    print()
    print(
        f"SEED {seed} COMPLETE"
    )

    print(
        "Best epoch:",
        best_epoch,
    )

    print(
        "Best validation Dice:",
        f"{best_validation_dice:.6f}",
    )

    print(
        "Runtime:",
        f"{runtime_minutes:.2f} min",
    )

    print(
        "Checkpoint:"
    )

    print(
        checkpoint_path
    )

    # --------------------------------------------------------
    # Free GPU memory before next model
    # --------------------------------------------------------

    del model
    del optimizer
    del scaler
    del train_loader
    del validation_loader

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 76)
    print(
        "240 x 240 DEEP ENSEMBLE TRAINING"
    )
    print("=" * 76)

    print()
    print(
        "Existing baseline member:"
    )

    print(
        CHECKPOINT_DIR
        / "unet_240_best.pth"
    )

    if not (
        CHECKPOINT_DIR
        / "unet_240_best.pth"
    ).exists():

        raise FileNotFoundError(
            "Original 240 checkpoint missing."
        )

    # --------------------------------------------------------
    # Load exactly the same original training cohort
    # --------------------------------------------------------

    original_train_patients = (
        load_patient_ids(
            SPLIT_DIR
            / "train_patients.npy"
        )
    )

    test_patients = set(
        load_patient_ids(
            SPLIT_DIR
            / "test_patients.npy"
        )
    )

    calibration_patients = set(
        load_patient_ids(
            SPLIT_DIR
            / "calibration_patients.npy"
        )
    )

    (
        train_patients,
        validation_patients,
    ) = build_fixed_patient_split(
        original_train_patients
    )

    # --------------------------------------------------------
    # Leakage checks
    # --------------------------------------------------------

    assert not (
        train_patients
        & validation_patients
    )

    assert not (
        train_patients
        & test_patients
    )

    assert not (
        validation_patients
        & test_patients
    )

    assert not (
        train_patients
        & calibration_patients
    )

    assert not (
        validation_patients
        & calibration_patients
    )

    print()
    print(
        "Original train cohort :",
        len(
            original_train_patients
        ),
    )

    print(
        "Actual train patients :",
        len(
            train_patients
        ),
    )

    print(
        "Validation patients   :",
        len(
            validation_patients
        ),
    )

    print(
        "Final test patients   :",
        len(
            test_patients
        ),
        "(NOT USED)",
    )

    print(
        "Calibration patients  :",
        len(
            calibration_patients
        ),
        "(NOT USED)",
    )

    train_files = collect_files(
        train_patients
    )

    validation_files = collect_files(
        validation_patients
    )

    print()
    print(
        "Training slices:",
        f"{len(train_files):,}",
    )

    print(
        "Validation slices:",
        f"{len(validation_files):,}",
    )

    if not train_files:

        raise RuntimeError(
            "No training files found."
        )

    if not validation_files:

        raise RuntimeError(
            "No validation files found."
        )

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print()
    print(
        "Device:",
        device,
    )

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(
                0
            ),
        )

        print(
            "GPU memory:",
            round(
                torch.cuda.get_device_properties(
                    0
                ).total_memory
                / 1024**3,
                2,
            ),
            "GiB",
        )

    # --------------------------------------------------------
    # Train independent models sequentially
    # --------------------------------------------------------

    for seed in MODEL_SEEDS:

        train_model(
            seed=seed,

            train_files=train_files,

            validation_files=(
                validation_files
            ),

            train_patient_count=len(
                train_patients
            ),

            validation_patient_count=len(
                validation_patients
            ),

            device=device,
        )

    print()
    print("=" * 76)
    print(
        "240 DEEP ENSEMBLE TRAINING COMPLETE"
    )
    print("=" * 76)

    print()
    print(
        "Expected ensemble checkpoints:"
    )

    print(
        CHECKPOINT_DIR
        / "unet_240_best.pth"
    )

    for seed in MODEL_SEEDS:

        print(
            CHECKPOINT_DIR
            / (
                f"unet_240_ensemble_"
                f"seed{seed}.pth"
            )
        )

    print("=" * 76)


if __name__ == "__main__":
    main()

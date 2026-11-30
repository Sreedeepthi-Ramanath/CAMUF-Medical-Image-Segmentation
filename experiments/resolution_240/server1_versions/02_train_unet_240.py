from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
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


# ------------------------------------------------------------
# Training parameters
# ------------------------------------------------------------

SEED = 42

IN_CHANNELS = 4
OUT_CHANNELS = 1

BATCH_SIZE = 4
NUM_WORKERS = 4

LEARNING_RATE = 1e-4

# Same general scale as the main experiment.
NUM_EPOCHS = 20

# We take 10% of the original TRAIN patients as an internal
# segmentation validation set.
VALIDATION_FRACTION = 0.10

DROPOUT = 0.20

USE_AMP = True


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# PATIENT / FILE HELPERS
# ============================================================

def get_patient_id(filename: str) -> str:
    """
    Example filename:

    BraTS-GLI-00642-000_slice_104.npy

    becomes

    BraTS-GLI-00642-000
    """

    return filename.split("_slice_")[0]


def load_patient_ids(path: Path) -> list[str]:
    values = np.load(
        path,
        allow_pickle=True,
    )

    return [
        str(value)
        for value in values
    ]


def build_patient_level_split(
    patient_ids: list[str],
    validation_fraction: float,
    seed: int,
) -> tuple[set[str], set[str]]:
    """
    Deterministically split the original segmentation-training
    patients into train and internal validation patients.

    Test and calibration patients remain untouched.
    """

    patient_ids = sorted(
        set(patient_ids)
    )

    rng = np.random.default_rng(seed)

    shuffled = np.array(
        patient_ids,
        dtype=object,
    )

    rng.shuffle(shuffled)

    number_validation = max(
        1,
        int(
            round(
                len(shuffled)
                * validation_fraction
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


def collect_files_for_patients(
    patient_ids: set[str],
) -> list[Path]:

    files = []

    for image_path in IMAGE_DIR.glob(
        "*.npy"
    ):
        patient_id = get_patient_id(
            image_path.name
        )

        if patient_id in patient_ids:
            mask_path = (
                MASK_DIR
                / image_path.name
            )

            if not mask_path.exists():
                raise FileNotFoundError(
                    f"Missing mask for:\n"
                    f"{image_path}"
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
        image_files: list[Path],
    ):
        self.image_files = (
            image_files
        )

    def __len__(self) -> int:
        return len(
            self.image_files
        )

    def __getitem__(
        self,
        index: int,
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
                f"{image.shape} for "
                f"{image_path.name}"
            )

        if mask.shape != (
            240,
            240,
        ):
            raise ValueError(
                f"Unexpected mask shape "
                f"{mask.shape} for "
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
# U-NET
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
        in_channels: int = 4,
        out_channels: int = 1,
        dropout: float = 0.20,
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

        d4 = self.dec4(d4)

        d3 = self.up3(d4)

        d3 = torch.cat(
            [d3, e3],
            dim=1,
        )

        d3 = self.dec3(d3)

        d2 = self.up2(d3)

        d2 = torch.cat(
            [d2, e2],
            dim=1,
        )

        d2 = self.dec2(d2)

        d1 = self.up1(d2)

        d1 = torch.cat(
            [d1, e1],
            dim=1,
        )

        d1 = self.dec1(d1)

        return self.output(d1)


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
# DICE METRIC
# ============================================================

@torch.no_grad()
def batch_dice_score(
    logits,
    targets,
) -> float:

    probabilities = (
        torch.sigmoid(
            logits
        )
    )

    predictions = (
        probabilities
        >= 0.5
    ).float()

    smooth = 1e-6

    intersection = (
        predictions
        * targets
    ).sum(
        dim=(1, 2, 3)
    )

    denominator = (
        predictions.sum(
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
# TRAINING / VALIDATION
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

    total_loss = 0.0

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

        with autocast(
            enabled=(
                USE_AMP
                and device.type
                == "cuda"
            )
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

        total_loss += float(
            loss.item()
        )

    return (
        total_loss
        / max(
            len(loader),
            1,
        )
    )


@torch.no_grad()
def validate(
    model,
    loader,
    loss_function,
    device,
):

    model.eval()

    total_loss = 0.0
    total_dice = 0.0

    for images, masks in loader:

        images = images.to(
            device,
            non_blocking=True,
        )

        masks = masks.to(
            device,
            non_blocking=True,
        )

        with autocast(
            enabled=(
                USE_AMP
                and device.type
                == "cuda"
            )
        ):
            logits = model(
                images
            )

            loss = loss_function(
                logits,
                masks,
            )

        dice = batch_dice_score(
            logits,
            masks,
        )

        total_loss += float(
            loss.item()
        )

        total_dice += dice

    number_batches = max(
        len(loader),
        1,
    )

    return (
        total_loss
        / number_batches,
        total_dice
        / number_batches,
    )


# ============================================================
# MAIN
# ============================================================

def main(
    smoke_test: bool,
):

    set_seed(SEED)

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Safety checks
    # --------------------------------------------------------

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"Image directory not found:\n"
            f"{IMAGE_DIR}"
        )

    if not MASK_DIR.exists():
        raise FileNotFoundError(
            f"Mask directory not found:\n"
            f"{MASK_DIR}"
        )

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
    ) = build_patient_level_split(
        original_train_patients,
        VALIDATION_FRACTION,
        SEED,
    )

    # --------------------------------------------------------
    # Leakage checks
    # --------------------------------------------------------

    assert (
        train_patients
        & validation_patients
    ) == set()

    assert (
        train_patients
        & test_patients
    ) == set()

    assert (
        validation_patients
        & test_patients
    ) == set()

    assert (
        train_patients
        & calibration_patients
    ) == set()

    assert (
        validation_patients
        & calibration_patients
    ) == set()

    # --------------------------------------------------------
    # Smoke test option
    # --------------------------------------------------------

    if smoke_test:

        train_patients = set(
            sorted(
                train_patients
            )[:20]
        )

        validation_patients = set(
            sorted(
                validation_patients
            )[:5]
        )

        number_epochs = 1

        print()
        print(
            "SMOKE TEST MODE ENABLED"
        )

    else:

        number_epochs = (
            NUM_EPOCHS
        )

    # --------------------------------------------------------
    # Collect files
    # --------------------------------------------------------

    train_files = (
        collect_files_for_patients(
            train_patients
        )
    )

    validation_files = (
        collect_files_for_patients(
            validation_patients
        )
    )

    print("=" * 72)
    print(
        "240 x 240 U-NET TRAINING"
    )
    print("=" * 72)

    print(
        "Original segmentation "
        f"train patients : "
        f"{len(original_train_patients)}"
    )

    print(
        "Actual train patients     : "
        f"{len(train_patients)}"
    )

    print(
        "Internal val patients     : "
        f"{len(validation_patients)}"
    )

    print(
        "Final test patients used? : "
        "NO"
    )

    print(
        "Calibration patients used?: "
        "NO"
    )

    print()
    print(
        f"Training slices   : "
        f"{len(train_files):,}"
    )

    print(
        f"Validation slices : "
        f"{len(validation_files):,}"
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
    # Data loaders
    # --------------------------------------------------------

    train_dataset = (
        BraTS240Dataset(
            train_files
        )
    )

    validation_dataset = (
        BraTS240Dataset(
            validation_files
        )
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

        total_memory = (
            torch.cuda.get_device_properties(
                0
            ).total_memory
            / (1024 ** 3)
        )

        print(
            f"GPU memory: "
            f"{total_memory:.2f} GiB"
        )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = UNet240(
        in_channels=IN_CHANNELS,
        out_channels=OUT_CHANNELS,
        dropout=DROPOUT,
    ).to(device)

    loss_function = (
        DiceBCELoss()
    )

    optimizer = (
        torch.optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE,
        )
    )

    scaler = GradScaler(
        enabled=(
            USE_AMP
            and device.type
            == "cuda"
        )
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    best_validation_dice = (
        -1.0
    )

    history = []

    best_checkpoint_path = (
        CHECKPOINT_DIR
        / "unet_240_best.pth"
    )

    start_time = time.time()

    for epoch in range(
        1,
        number_epochs + 1,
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
            f"Epoch "
            f"{epoch:02d}/"
            f"{number_epochs:02d}"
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

            checkpoint = {
                "model_state_dict":
                    model.state_dict(),
                "optimizer_state_dict":
                    optimizer.state_dict(),
                "epoch":
                    epoch,
                "validation_dice":
                    validation_dice,
                "in_channels":
                    IN_CHANNELS,
                "resolution":
                    240,
                "dropout":
                    DROPOUT,
            }

            torch.save(
                checkpoint,
                best_checkpoint_path,
            )

            print(
                "✓ Saved new best "
                "checkpoint"
            )

    total_minutes = (
        time.time()
        - start_time
    ) / 60.0

    # --------------------------------------------------------
    # Save training history
    # --------------------------------------------------------

    history_df = pd.DataFrame(
        history
    )

    history_path = (
        RESULT_DIR
        / "unet_240_training_history.csv"
    )

    history_df.to_csv(
        history_path,
        index=False,
    )

    # --------------------------------------------------------
    # Save experiment configuration
    # --------------------------------------------------------

    config = {
        "resolution":
            240,
        "modalities":
            [
                "FLAIR",
                "T1",
                "T1ce",
                "T2",
            ],
        "in_channels":
            IN_CHANNELS,
        "batch_size":
            BATCH_SIZE,
        "learning_rate":
            LEARNING_RATE,
        "epochs":
            number_epochs,
        "dropout":
            DROPOUT,
        "seed":
            SEED,
        "validation_fraction":
            VALIDATION_FRACTION,
        "number_original_train_patients":
            len(
                original_train_patients
            ),
        "number_training_patients":
            len(
                train_patients
            ),
        "number_validation_patients":
            len(
                validation_patients
            ),
        "number_training_slices":
            len(
                train_files
            ),
        "number_validation_slices":
            len(
                validation_files
            ),
        "best_validation_dice":
            best_validation_dice,
        "total_training_minutes":
            total_minutes,
        "smoke_test":
            smoke_test,
    }

    config_path = (
        RESULT_DIR
        / (
            "unet_240_smoke_test.json"
            if smoke_test
            else
            "unet_240_training_summary.json"
        )
    )

    with config_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            config,
            file,
            indent=2,
        )

    print()
    print("=" * 72)
    print(
        "TRAINING COMPLETE"
    )
    print("=" * 72)

    print(
        "Best validation Dice:",
        f"{best_validation_dice:.6f}",
    )

    print(
        "Total time:",
        f"{total_minutes:.2f} min",
    )

    print(
        "Best checkpoint:"
    )

    print(
        best_checkpoint_path
    )

    print()
    print(
        "Training history:"
    )

    print(
        history_path
    )

    print("=" * 72)


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help=(
            "Train for one epoch using only "
            "20 train patients and 5 validation "
            "patients."
        ),
    )

    args = parser.parse_args()

    main(
        smoke_test=(
            args.smoke_test
        )
    )

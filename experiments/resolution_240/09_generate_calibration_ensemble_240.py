from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ============================================================
# CONFIGURATION
# ============================================================

EXPERIMENT_DIR = Path(__file__).resolve().parent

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

TEST_PATIENTS_PATH = (
    EXPERIMENT_DIR
    / "splits"
    / "calibration_patients.npy"
)

CHECKPOINT_PATHS = [
    (
        EXPERIMENT_DIR
        / "checkpoints"
        / "unet_240_best.pth"
    ),
    (
        EXPERIMENT_DIR
        / "checkpoints"
        / "unet_240_ensemble_seed123.pth"
    ),
    (
        EXPERIMENT_DIR
        / "checkpoints"
        / "unet_240_ensemble_seed999.pth"
    ),
]

CACHE_DIR = (
    EXPERIMENT_DIR
    / "caches_calibration"
    / "deep_ensemble"
)

RESULT_DIR = (
    EXPERIMENT_DIR
    / "results"
    / "metrics"
)

CACHE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

BATCH_SIZE = 4
NUM_WORKERS = 4

SEGMENTATION_THRESHOLD = 0.5

OVERWRITE = False


# ============================================================
# HELPERS
# ============================================================

def get_patient_id(
    filename: str,
) -> str:

    return filename.split(
        "_slice_"
    )[0]


# ============================================================
# DATASET
# ============================================================

class BraTS240Dataset(Dataset):

    def __init__(
        self,
        patient_ids: set[str],
    ):

        self.files = []

        for image_path in IMAGE_DIR.glob(
            "*.npy"
        ):

            patient_id = (
                get_patient_id(
                    image_path.name
                )
            )

            if patient_id in patient_ids:

                mask_path = (
                    MASK_DIR
                    / image_path.name
                )

                if not mask_path.exists():

                    raise FileNotFoundError(
                        f"Missing mask: "
                        f"{mask_path}"
                    )

                self.files.append(
                    image_path
                )

        self.files = sorted(
            self.files
        )

    def __len__(self):

        return len(
            self.files
        )

    def __getitem__(
        self,
        index,
    ):

        image_path = (
            self.files[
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
            np.uint8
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

        return (
            torch.from_numpy(
                image
            ),
            torch.from_numpy(
                mask
            ),
            image_path.name,
        )


# ============================================================
# EXACT SAME U-NET AS TRAINING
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

        return self.block(
            x
        )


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

        e1 = self.enc1(
            x
        )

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
# LOAD ENSEMBLE
# ============================================================

def load_ensemble(
    device,
):

    models = []

    print()
    print(
        "Loading ensemble members..."
    )

    for index, checkpoint_path in enumerate(
        CHECKPOINT_PATHS,
        start=1,
    ):

        if not checkpoint_path.exists():

            raise FileNotFoundError(
                f"Missing checkpoint:\n"
                f"{checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
        )

        if (
            isinstance(
                checkpoint,
                dict,
            )
            and "model_state_dict"
            in checkpoint
        ):

            state_dict = checkpoint[
                "model_state_dict"
            ]

            epoch = checkpoint.get(
                "epoch",
                "unknown",
            )

            validation_dice = (
                checkpoint.get(
                    "validation_dice",
                    "unknown",
                )
            )

            seed = checkpoint.get(
                "seed",
                (
                    42
                    if index == 1
                    else "unknown"
                ),
            )

        else:

            state_dict = checkpoint

            epoch = "unknown"
            validation_dice = "unknown"
            seed = "unknown"

        model = UNet240(
            in_channels=4,
            out_channels=1,
            dropout=0.20,
        ).to(
            device
        )

        model.load_state_dict(
            state_dict
        )

        model.eval()

        models.append(
            model
        )

        print()
        print(
            f"Member {index}"
        )

        print(
            "  checkpoint:",
            checkpoint_path.name,
        )

        print(
            "  seed:",
            seed,
        )

        print(
            "  epoch:",
            epoch,
        )

        print(
            "  validation Dice:",
            validation_dice,
        )

    print()
    print(
        "Ensemble members loaded:",
        len(models),
    )

    return models


# ============================================================
# DEEP ENSEMBLE PREDICTION
# ============================================================

@torch.inference_mode()
def ensemble_prediction(
    models,
    images,
):

    predictions = []

    for model in models:

        model.eval()

        logits = model(
            images
        )

        probability = (
            torch.sigmoid(
                logits
            )
        )

        predictions.append(
            probability
        )

    prediction_stack = (
        torch.stack(
            predictions,
            dim=0,
        )
    )

    mean_probability = (
        prediction_stack.mean(
            dim=0
        )
    )

    uncertainty = (
        prediction_stack.var(
            dim=0,
            unbiased=False,
        )
    )

    return (
        mean_probability,
        uncertainty,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 72)
    print(
        "CAMUF 240 - CALIBRATION DEEP ENSEMBLE CACHE GENERATION"
    )
    print("=" * 72)

    # --------------------------------------------------------
    # Safety checks
    # --------------------------------------------------------

    required_paths = [
        IMAGE_DIR,
        MASK_DIR,
        TEST_PATIENTS_PATH,
        *CHECKPOINT_PATHS,
    ]

    for required in required_paths:

        if not required.exists():

            raise FileNotFoundError(
                f"Missing: {required}"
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

    if device.type != "cuda":

        raise RuntimeError(
            "GPU is required for this "
            "cluster experiment."
        )

    # --------------------------------------------------------
    # Test cohort
    # --------------------------------------------------------

    test_patients = set(
        str(x)
        for x in np.load(
            TEST_PATIENTS_PATH,
            allow_pickle=True,
        )
    )

    dataset = BraTS240Dataset(
        test_patients
    )

    represented = set(
        get_patient_id(
            path.name
        )
        for path in dataset.files
    )

    if represented != test_patients:

        raise RuntimeError(
            "Held-out test cohort mismatch."
        )

    print()
    print(
        "Test patients:",
        len(test_patients),
    )

    print(
        "Test slices:",
        len(dataset),
    )

    print(
        "Ensemble members:",
        len(
            CHECKPOINT_PATHS
        ),
    )

    print(
        "Batch size:",
        BATCH_SIZE,
    )

    print(
        "Segmentation threshold:",
        SEGMENTATION_THRESHOLD,
    )

    # --------------------------------------------------------
    # Existing caches
    # --------------------------------------------------------

    existing = len(
        list(
            CACHE_DIR.glob(
                "*.npz"
            )
        )
    )

    print(
        "Existing caches:",
        existing,
    )

    # --------------------------------------------------------
    # Load models
    # --------------------------------------------------------

    models = load_ensemble(
        device
    )

    # --------------------------------------------------------
    # DataLoader
    # --------------------------------------------------------

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=(
            NUM_WORKERS > 0
        ),
    )

    # --------------------------------------------------------
    # Inference
    # --------------------------------------------------------

    processed = 0
    saved = 0
    skipped = 0

    start_time = time.time()

    print()
    print(
        "Generating Deep Ensemble caches..."
    )

    for (
        images,
        masks,
        filenames,
    ) in loader:

        output_paths = [

            CACHE_DIR
            / Path(
                filename
            ).with_suffix(
                ".npz"
            ).name

            for filename in filenames
        ]

        # Safe restart after interruption.
        if (
            not OVERWRITE
            and all(
                output_path.exists()
                for output_path
                in output_paths
            )
        ):

            processed += len(
                filenames
            )

            skipped += len(
                filenames
            )

            continue

        images = images.to(
            device,
            non_blocking=True,
        )

        (
            mean_probability,
            uncertainty,
        ) = ensemble_prediction(
            models,
            images,
        )

        mean_probability_np = (
            mean_probability
            .cpu()
            .numpy()
        )

        uncertainty_np = (
            uncertainty
            .cpu()
            .numpy()
        )

        masks_np = (
            masks.numpy()
        )

        for batch_index, filename in enumerate(
            filenames
        ):

            cache_path = (
                output_paths[
                    batch_index
                ]
            )

            if (
                cache_path.exists()
                and not OVERWRITE
            ):

                skipped += 1
                continue

            probability = (
                mean_probability_np[
                    batch_index,
                    0,
                ]
            )

            uncertainty_map = (
                uncertainty_np[
                    batch_index,
                    0,
                ]
            )

            ground_truth = (
                masks_np[
                    batch_index
                ]
                > 0
            ).astype(
                np.uint8
            )

            prediction = (
                probability
                >= SEGMENTATION_THRESHOLD
            ).astype(
                np.uint8
            )

            error_mask = (
                prediction
                != ground_truth
            ).astype(
                np.uint8
            )

            patient_id = (
                get_patient_id(
                    filename
                )
            )

            np.savez_compressed(
                cache_path,

                # Keep naming compatible with
                # the current 240 cache format.
                mean_probability=(
                    probability.astype(
                        np.float32
                    )
                ),

                # Also save the original-project
                # name to simplify CAMUF reuse.
                mean_prediction=(
                    probability.astype(
                        np.float32
                    )
                ),

                uncertainty=(
                    uncertainty_map.astype(
                        np.float32
                    )
                ),

                prediction=(
                    prediction.astype(
                        np.uint8
                    )
                ),

                ground_truth=(
                    ground_truth.astype(
                        np.uint8
                    )
                ),

                error_mask=(
                    error_mask.astype(
                        np.uint8
                    )
                ),

                source_filename=(
                    filename
                ),

                patient_id=(
                    patient_id
                ),
            )

            saved += 1

        processed += len(
            filenames
        )

        if (
            processed % 500 == 0
            or processed
            == len(dataset)
        ):

            elapsed_minutes = (
                time.time()
                - start_time
            ) / 60.0

            rate = (
                processed
                / max(
                    elapsed_minutes,
                    1e-8,
                )
            )

            remaining = (
                len(dataset)
                - processed
            )

            eta = (
                remaining
                / max(
                    rate,
                    1e-8,
                )
            )

            print(
                f"Processed "
                f"{processed:,}/"
                f"{len(dataset):,} | "
                f"saved={saved:,} | "
                f"skipped={skipped:,} | "
                f"{elapsed_minutes:.1f} min | "
                f"ETA {eta:.1f} min",
                flush=True,
            )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    runtime_seconds = (
        time.time()
        - start_time
    )

    final_cache_count = len(
        list(
            CACHE_DIR.glob(
                "*.npz"
            )
        )
    )

    summary = {

        "method":
            "Deep Ensemble",

        "resolution":
            240,

        "ensemble_members":
            len(
                CHECKPOINT_PATHS
            ),

        "checkpoints": [
            path.name
            for path
            in CHECKPOINT_PATHS
        ],

        "test_patients":
            len(
                test_patients
            ),

        "expected_test_slices":
            len(
                dataset
            ),

        "cache_files":
            final_cache_count,

        "newly_saved":
            saved,

        "skipped_existing":
            skipped,

        "batch_size":
            BATCH_SIZE,

        "runtime_minutes":
            runtime_seconds
            / 60.0,

        "uncertainty_definition":
            (
                "Pixel-wise variance "
                "across three independently "
                "trained U-Net probability maps."
            ),
    }

    summary_path = (
        RESULT_DIR
        / "calibration_deep_ensemble_240_cache_generation.json"
    )

    with summary_path.open(
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
        )

    print()
    print("=" * 72)
    print(
        "DEEP ENSEMBLE CACHE GENERATION COMPLETE"
    )
    print("=" * 72)

    print(
        "Expected caches:",
        len(dataset),
    )

    print(
        "Actual caches:",
        final_cache_count,
    )

    print(
        "Newly saved:",
        saved,
    )

    print(
        "Skipped:",
        skipped,
    )

    print(
        "Runtime:",
        f"{runtime_seconds / 60:.2f} min",
    )

    print()
    print(
        "Cache directory:"
    )

    print(
        CACHE_DIR
    )

    print("=" * 72)

    if final_cache_count != len(
        dataset
    ):

        raise RuntimeError(
            "Deep Ensemble cache "
            "generation incomplete."
        )


if __name__ == "__main__":
    main()

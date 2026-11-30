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

IMAGE_DIR = EXPERIMENT_DIR / "data" / "images"
MASK_DIR = EXPERIMENT_DIR / "data" / "masks"

TEST_PATIENTS_PATH = (
    EXPERIMENT_DIR
    / "splits"
    / "calibration_patients.npy"
)

CHECKPOINT_PATH = (
    EXPERIMENT_DIR
    / "checkpoints"
    / "unet_240_best.pth"
)

CACHE_DIR = (
    EXPERIMENT_DIR
    / "caches_calibration"
    / "tta"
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

BATCH_SIZE = 6
NUM_WORKERS = 4

SEGMENTATION_THRESHOLD = 0.5

NOISE_STD = 0.03

OVERWRITE = False


# ============================================================
# HELPERS
# ============================================================

def get_patient_id(filename: str) -> str:
    return filename.split("_slice_")[0]


# ============================================================
# DATASET
# ============================================================

class BraTS240Dataset(Dataset):

    def __init__(
        self,
        patient_ids: set[str],
    ):
        self.files = []

        for image_path in IMAGE_DIR.glob("*.npy"):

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
                        f"Missing mask: {mask_path}"
                    )

                self.files.append(
                    image_path
                )

        self.files = sorted(
            self.files
        )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):

        image_path = self.files[index]

        mask_path = (
            MASK_DIR
            / image_path.name
        )

        image = np.load(
            image_path
        ).astype(np.float32)

        mask = np.load(
            mask_path
        ).astype(np.uint8)

        if image.shape != (
            4,
            240,
            240,
        ):
            raise ValueError(
                f"Unexpected image shape "
                f"{image.shape}"
            )

        if mask.shape != (
            240,
            240,
        ):
            raise ValueError(
                f"Unexpected mask shape "
                f"{mask.shape}"
            )

        return (
            torch.from_numpy(image),
            torch.from_numpy(mask),
            image_path.name,
        )


# ============================================================
# SAME U-NET AS TRAINING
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

    def forward(self, x):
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

    def forward(self, x):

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

        bottleneck = self.bottleneck(
            self.pool(e4)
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
# MODEL
# ============================================================

def load_model(device):

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict"
        in checkpoint
    ):
        state_dict = checkpoint[
            "model_state_dict"
        ]
    else:
        state_dict = checkpoint

    model = UNet240(
        in_channels=4,
        out_channels=1,
        dropout=0.20,
    ).to(device)

    model.load_state_dict(
        state_dict
    )

    model.eval()

    return model


# ============================================================
# ENHANCED TTA
# ============================================================

def apply_tta_transform(
    image_tensor,
    transform_name,
):

    if transform_name == "original":
        return image_tensor.clone()

    if transform_name == "hflip":
        return torch.flip(
            image_tensor,
            dims=[3],
        )

    if transform_name == "bright":
        return image_tensor * 1.05

    if transform_name == "dark":
        return image_tensor * 0.95

    raise ValueError(
        f"Unknown TTA transform: {transform_name}"
    )


def reverse_tta_transform(
    prediction,
    transform_name,
):

    if transform_name == "hflip":

        return torch.flip(
            prediction,
            dims=[3],
        )

    return prediction


@torch.inference_mode()
def enhanced_tta_prediction(
    model,
    image_tensor,
    noise_std=0.03,
):

    predictions = []

    transforms = [
        "original",
        "hflip",
        "bright",
        "dark",
    ]

    for transform_name in transforms:

        transformed_input = (
            apply_tta_transform(
                image_tensor,
                transform_name,
            )
        )

        logits = model(
            transformed_input
        )

        probability = torch.sigmoid(
            logits
        )

        probability = (
            reverse_tta_transform(
                probability,
                transform_name,
            )
        )

        predictions.append(
            probability
        )

    # Exactly as in the 128 experiment:
    # two independent noise realizations.
    for _ in range(2):

        noise = torch.randn_like(
            image_tensor
        ) * noise_std

        noisy_input = (
            image_tensor
            + noise
        )

        logits = model(
            noisy_input
        )

        probability = torch.sigmoid(
            logits
        )

        predictions.append(
            probability
        )

    prediction_stack = torch.stack(
        predictions,
        dim=0,
    )

    mean_prediction = (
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
        mean_prediction,
        uncertainty,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 72)
    print(
        "CAMUF 240 - CALIBRATION ENHANCED TTA CACHE GENERATION"
    )
    print("=" * 72)

    for required in [
        IMAGE_DIR,
        MASK_DIR,
        TEST_PATIENTS_PATH,
        CHECKPOINT_PATH,
    ]:

        if not required.exists():

            raise FileNotFoundError(
                f"Missing: {required}"
            )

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
            f.name
        )
        for f in dataset.files
    )

    if represented != test_patients:

        raise RuntimeError(
            "Test cohort mismatch."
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
        "TTA predictions per slice: 6"
    )

    print(
        "Transforms:"
    )

    print(
        "  original"
    )

    print(
        "  horizontal flip"
    )

    print(
        "  brightness x1.05"
    )

    print(
        "  darkness x0.95"
    )

    print(
        "  Gaussian noise #1"
    )

    print(
        "  Gaussian noise #2"
    )

    print(
        "Noise std:",
        NOISE_STD,
    )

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

    model = load_model(
        device
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(
            device.type == "cuda"
        ),
        persistent_workers=(
            NUM_WORKERS > 0
        ),
    )

    processed = 0
    saved = 0
    skipped = 0

    start = time.time()

    for (
        images,
        masks,
        filenames,
    ) in loader:

        output_paths = [
            CACHE_DIR
            / Path(filename)
            .with_suffix(
                ".npz"
            )
            .name
            for filename in filenames
        ]

        if (
            not OVERWRITE
            and all(
                path.exists()
                for path in output_paths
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
        ) = enhanced_tta_prediction(
            model,
            images,
            noise_std=NOISE_STD,
        )

        mean_probability = (
            mean_probability
            .cpu()
            .numpy()
        )

        uncertainty = (
            uncertainty
            .cpu()
            .numpy()
        )

        masks_np = (
            masks.numpy()
        )

        for index, filename in enumerate(
            filenames
        ):

            cache_path = output_paths[
                index
            ]

            if (
                cache_path.exists()
                and not OVERWRITE
            ):

                skipped += 1
                continue

            probability = (
                mean_probability[
                    index,
                    0,
                ]
            )

            uncertainty_map = (
                uncertainty[
                    index,
                    0,
                ]
            )

            ground_truth = (
                masks_np[index]
                > 0
            ).astype(np.uint8)

            prediction = (
                probability
                >= SEGMENTATION_THRESHOLD
            ).astype(np.uint8)

            error_mask = (
                prediction
                != ground_truth
            ).astype(np.uint8)

            np.savez_compressed(
                cache_path,

                mean_probability=(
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
                    get_patient_id(
                        filename
                    )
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

            elapsed = (
                time.time()
                - start
            ) / 60

            rate = (
                processed
                / max(
                    elapsed,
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
                f"{elapsed:.1f} min | "
                f"ETA {eta:.1f} min",
                flush=True,
            )

    runtime = (
        time.time()
        - start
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
            "Enhanced TTA",

        "resolution":
            240,

        "tta_predictions_per_slice":
            6,

        "transforms": [
            "original",
            "hflip",
            "bright_1.05",
            "dark_0.95",
            "noise_1",
            "noise_2",
        ],

        "noise_std":
            NOISE_STD,

        "test_patients":
            len(test_patients),

        "expected_test_slices":
            len(dataset),

        "cache_files":
            final_cache_count,

        "newly_saved":
            saved,

        "skipped_existing":
            skipped,

        "runtime_minutes":
            runtime / 60,
    }

    summary_path = (
        RESULT_DIR
        / "calibration_tta_240_cache_generation.json"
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
        "ENHANCED TTA CACHE GENERATION COMPLETE"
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
        "Runtime:",
        f"{runtime / 60:.2f} min",
    )

    print(
        "Cache directory:"
    )

    print(CACHE_DIR)

    print("=" * 72)

    if final_cache_count != len(
        dataset
    ):

        raise RuntimeError(
            "TTA cache generation incomplete."
        )


if __name__ == "__main__":
    main()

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
    / "mc_dropout"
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


NUM_MC_SAMPLES = 30

# RTX 3090 has substantially more memory than the RTX 3060.
# Start safely with 4.
BATCH_SIZE = 4

NUM_WORKERS = 4

SEGMENTATION_THRESHOLD = 0.5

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
                f"{image.shape} for "
                f"{image_path.name}"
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
# MODEL LOADING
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
# ENABLE MC DROPOUT
# ============================================================

def enable_mc_dropout(model):

    model.eval()

    count = 0

    for module in model.modules():

        if isinstance(
            module,
            (
                nn.Dropout,
                nn.Dropout2d,
                nn.Dropout3d,
            ),
        ):
            module.train()
            count += 1

    return count


# ============================================================
# MC DROPOUT
# ============================================================

@torch.inference_mode()
def mc_dropout_prediction(
    model,
    images,
    num_samples,
):

    # Streaming calculation avoids storing all 30 predictions.
    sum_probability = None
    sum_probability_squared = None

    for _ in range(num_samples):

        logits = model(images)

        probability = torch.sigmoid(
            logits
        )

        if sum_probability is None:

            sum_probability = (
                probability.clone()
            )

            sum_probability_squared = (
                probability.square()
            )

        else:

            sum_probability += probability

            sum_probability_squared += (
                probability.square()
            )

    mean_probability = (
        sum_probability
        / num_samples
    )

    variance = (
        sum_probability_squared
        / num_samples
        - mean_probability.square()
    )

    variance = torch.clamp(
        variance,
        min=0.0,
    )

    return (
        mean_probability,
        variance,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 72)
    print(
        "CAMUF 240 - CALIBRATION MC DROPOUT CACHE GENERATION"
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
    print("Device:", device)

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0),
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
            x.name
        )
        for x in dataset.files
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
        "MC samples:",
        NUM_MC_SAMPLES,
    )

    print(
        "Batch size:",
        BATCH_SIZE,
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

    dropout_count = (
        enable_mc_dropout(
            model
        )
    )

    print(
        "Dropout layers activated:",
        dropout_count,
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

    total_error_pixels = 0
    total_pixels = 0

    start = time.time()

    for (
        images,
        masks,
        filenames,
    ) in loader:

        output_paths = [
            CACHE_DIR
            / Path(filename)
            .with_suffix(".npz")
            .name
            for filename in filenames
        ]

        # If an interrupted job is restarted,
        # skip batches where every result already exists.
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
        ) = mc_dropout_prediction(
            model,
            images,
            NUM_MC_SAMPLES,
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

        masks_np = masks.numpy()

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
                masks_np[
                    index
                ]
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

            total_error_pixels += int(
                error_mask.sum()
            )

            total_pixels += int(
                error_mask.size
            )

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
            )

            saved += 1

        processed += len(
            filenames
        )

        if (
            processed % 250 == 0
            or processed == len(
                dataset
            )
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
            "MC Dropout",

        "resolution":
            240,

        "mc_samples":
            NUM_MC_SAMPLES,

        "batch_size":
            BATCH_SIZE,

        "calibration_patients":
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

        "note":
            (
                "Exact AUROC/AUPRC intentionally "
                "computed separately from caches "
                "to avoid holding the complete "
                "pixel cohort in memory."
            ),
    }

    summary_path = (
        RESULT_DIR
        / "calibration_mc_dropout_240_cache_generation.json"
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
    print("MC DROPOUT CACHE GENERATION COMPLETE")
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
            "Cache generation incomplete."
        )


if __name__ == "__main__":
    main()

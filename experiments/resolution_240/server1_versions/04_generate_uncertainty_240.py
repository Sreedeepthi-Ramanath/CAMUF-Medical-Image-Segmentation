from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import roc_auc_score, average_precision_score


# ============================================================
# CONFIGURATION
# ============================================================

EXPERIMENT_DIR = Path(__file__).resolve().parent

IMAGE_DIR = EXPERIMENT_DIR / "data" / "images"
MASK_DIR = EXPERIMENT_DIR / "data" / "masks"

TEST_PATIENTS_PATH = (
    EXPERIMENT_DIR
    / "splits"
    / "test_patients.npy"
)

CHECKPOINT_PATH = (
    EXPERIMENT_DIR
    / "checkpoints"
    / "unet_240_best.pth"
)

CACHE_DIR = (
    EXPERIMENT_DIR
    / "caches"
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


# Number of stochastic MC Dropout passes.
# Your main experiment eventually used 30.
NUM_MC_SAMPLES = 30

# Keep small because every batch is forwarded 30 times.
BATCH_SIZE = 2

NUM_WORKERS = 2

SEGMENTATION_THRESHOLD = 0.5

# False = do not overwrite existing caches.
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
        ).astype(np.float32)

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

        mask = np.expand_dims(
            mask,
            axis=0,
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
# LOAD MODEL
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
# MC DROPOUT MODE
# ============================================================

def enable_mc_dropout(model):
    """
    Keep the network in evaluation mode so BatchNorm uses
    learned running statistics, but reactivate Dropout layers.
    """

    model.eval()

    dropout_count = 0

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
            dropout_count += 1

    return dropout_count


# ============================================================
# MC DROPOUT PREDICTION
# ============================================================

@torch.no_grad()
def mc_dropout_prediction(
    model,
    images,
    num_samples,
):

    predictions = []

    for _ in range(
        num_samples
    ):

        logits = model(
            images
        )

        probabilities = (
            torch.sigmoid(
                logits
            )
        )

        predictions.append(
            probabilities
        )

    prediction_stack = torch.stack(
        predictions,
        dim=0,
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
# METRICS
# ============================================================

def safe_auroc(
    labels,
    scores,
):

    labels = np.asarray(
        labels
    ).reshape(-1)

    scores = np.asarray(
        scores
    ).reshape(-1)

    if np.unique(
        labels
    ).size < 2:
        return np.nan

    return float(
        roc_auc_score(
            labels,
            scores,
        )
    )


def safe_auprc(
    labels,
    scores,
):

    labels = np.asarray(
        labels
    ).reshape(-1)

    scores = np.asarray(
        scores
    ).reshape(-1)

    if np.sum(
        labels
    ) == 0:
        return np.nan

    return float(
        average_precision_score(
            labels,
            scores,
        )
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 72)
    print(
        "240 x 240 MC DROPOUT "
        "UNCERTAINTY GENERATION"
    )
    print("=" * 72)

    # --------------------------------------------------------
    # Safety checks
    # --------------------------------------------------------

    for path in [
        IMAGE_DIR,
        MASK_DIR,
        TEST_PATIENTS_PATH,
        CHECKPOINT_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing resource: {path}"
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

    # --------------------------------------------------------
    # Test set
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

    represented_patients = set(
        get_patient_id(
            file.name
        )
        for file in dataset.files
    )

    print()
    print(
        "Held-out patients:",
        len(test_patients),
    )

    print(
        "Held-out slices:",
        len(dataset),
    )

    print(
        "Patients represented:",
        len(
            represented_patients
        ),
    )

    if represented_patients != test_patients:
        raise RuntimeError(
            "Held-out test cohort mismatch."
        )

    print(
        "✓ Test isolation confirmed."
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = load_model(
        device
    )

    dropout_layers = enable_mc_dropout(
        model
    )

    print()
    print(
        "Activated Dropout layers:",
        dropout_layers,
    )

    print(
        "MC samples per slice:",
        NUM_MC_SAMPLES,
    )

    # --------------------------------------------------------
    # DataLoader
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------

    rows = []

    global_error_labels = []
    global_uncertainties = []

    start_time = time.time()

    processed = 0

    print()
    print(
        "Generating MC Dropout caches..."
    )

    for (
        images,
        masks,
        filenames,
    ) in loader:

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
                    batch_index,
                    0,
                ]
            ).astype(np.uint8)

            prediction = (
                probability
                >= SEGMENTATION_THRESHOLD
            ).astype(np.uint8)

            error_mask = (
                prediction
                != ground_truth
            ).astype(np.uint8)

            cache_path = (
                CACHE_DIR
                / Path(
                    filename
                ).with_suffix(
                    ".npz"
                ).name
            )

            if (
                OVERWRITE
                or not cache_path.exists()
            ):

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

            slice_auroc = safe_auroc(
                error_mask,
                uncertainty_map,
            )

            slice_auprc = safe_auprc(
                error_mask,
                uncertainty_map,
            )

            error_values = (
                uncertainty_map[
                    error_mask == 1
                ]
            )

            correct_values = (
                uncertainty_map[
                    error_mask == 0
                ]
            )

            mean_error_uncertainty = (
                float(
                    error_values.mean()
                )
                if error_values.size
                else np.nan
            )

            mean_correct_uncertainty = (
                float(
                    correct_values.mean()
                )
                if correct_values.size
                else np.nan
            )

            rows.append(
                {
                    "patient":
                        get_patient_id(
                            filename
                        ),

                    "filename":
                        filename,

                    "error_pixels":
                        int(
                            error_mask.sum()
                        ),

                    "total_pixels":
                        int(
                            error_mask.size
                        ),

                    "error_rate":
                        float(
                            error_mask.mean()
                        ),

                    "auroc":
                        slice_auroc,

                    "auprc":
                        slice_auprc,

                    "mean_uncertainty_errors":
                        mean_error_uncertainty,

                    "mean_uncertainty_correct":
                        mean_correct_uncertainty,
                }
            )

            # Global arrays are large at 240x240.
            # We append flattened float32/uint8 arrays here.
            global_error_labels.append(
                error_mask.reshape(
                    -1
                )
            )

            global_uncertainties.append(
                uncertainty_map.astype(
                    np.float32
                ).reshape(
                    -1
                )
            )

        processed += len(
            filenames
        )

        if (
            processed % 500 == 0
            or processed == len(
                dataset
            )
        ):
            elapsed_minutes = (
                time.time()
                - start_time
            ) / 60.0

            print(
                f"Processed "
                f"{processed:,}/"
                f"{len(dataset):,} "
                f"slices "
                f"({elapsed_minutes:.1f} min)"
            )

    # --------------------------------------------------------
    # Slice metrics
    # --------------------------------------------------------

    result_df = pd.DataFrame(
        rows
    )

    slice_csv = (
        RESULT_DIR
        / "mc_dropout_240_slice_metrics.csv"
    )

    result_df.to_csv(
        slice_csv,
        index=False,
    )

    # --------------------------------------------------------
    # Global metrics
    # --------------------------------------------------------

    print()
    print(
        "Computing global AUROC/AUPRC..."
    )

    error_labels = np.concatenate(
        global_error_labels
    )

    uncertainty_scores = np.concatenate(
        global_uncertainties
    )

    global_auroc = safe_auroc(
        error_labels,
        uncertainty_scores,
    )

    global_auprc = safe_auprc(
        error_labels,
        uncertainty_scores,
    )

    error_pixels = (
        error_labels == 1
    )

    correct_pixels = (
        error_labels == 0
    )

    mean_uncertainty_errors = float(
        uncertainty_scores[
            error_pixels
        ].mean()
    )

    mean_uncertainty_correct = float(
        uncertainty_scores[
            correct_pixels
        ].mean()
    )

    error_correct_ratio = float(
        mean_uncertainty_errors
        / (
            mean_uncertainty_correct
            + 1e-12
        )
    )

    elapsed_seconds = (
        time.time()
        - start_time
    )

    summary = {
        "experiment":
            "240x240 MC Dropout",

        "resolution":
            [240, 240],

        "mc_samples":
            NUM_MC_SAMPLES,

        "test_patients":
            len(test_patients),

        "test_slices":
            len(dataset),

        "total_pixels":
            int(
                error_labels.size
            ),

        "error_pixels":
            int(
                error_labels.sum()
            ),

        "error_rate":
            float(
                error_labels.mean()
            ),

        "global_auroc":
            global_auroc,

        "global_auprc":
            global_auprc,

        "mean_uncertainty_errors":
            mean_uncertainty_errors,

        "mean_uncertainty_correct":
            mean_uncertainty_correct,

        "error_correct_ratio":
            error_correct_ratio,

        "runtime_seconds":
            elapsed_seconds,

        "runtime_minutes":
            elapsed_seconds
            / 60.0,
    }

    summary_path = (
        RESULT_DIR
        / "mc_dropout_240_test_summary.json"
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
        "MC DROPOUT 240 RESULTS"
    )
    print("=" * 72)

    print(
        f"Test slices             : "
        f"{len(dataset):,}"
    )

    print(
        f"Total pixels            : "
        f"{error_labels.size:,}"
    )

    print(
        f"Error pixels            : "
        f"{int(error_labels.sum()):,}"
    )

    print(
        f"Error rate              : "
        f"{error_labels.mean():.6f}"
    )

    print()

    print(
        f"Global error AUROC      : "
        f"{global_auroc:.6f}"
    )

    print(
        f"Global error AUPRC      : "
        f"{global_auprc:.6f}"
    )

    print()

    print(
        f"Uncertainty on errors   : "
        f"{mean_uncertainty_errors:.8f}"
    )

    print(
        f"Uncertainty on correct  : "
        f"{mean_uncertainty_correct:.8f}"
    )

    print(
        f"Error/correct ratio     : "
        f"{error_correct_ratio:.2f}"
    )

    print()

    print(
        f"Runtime                 : "
        f"{elapsed_seconds / 60:.2f} min"
    )

    print()
    print("Saved:")
    print(CACHE_DIR)
    print(slice_csv)
    print(summary_path)

    print("=" * 72)


if __name__ == "__main__":
    main()

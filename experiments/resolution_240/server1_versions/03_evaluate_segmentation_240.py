from __future__ import annotations

import json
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

RESULT_DIR = (
    EXPERIMENT_DIR
    / "results"
    / "metrics"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

SLICE_RESULTS_PATH = (
    RESULT_DIR
    / "segmentation_240_slice_metrics.csv"
)

PATIENT_RESULTS_PATH = (
    RESULT_DIR
    / "segmentation_240_patient_metrics.csv"
)

SUMMARY_PATH = (
    RESULT_DIR
    / "segmentation_240_test_summary.json"
)

BATCH_SIZE = 4
NUM_WORKERS = 4
THRESHOLD = 0.5


# ============================================================
# FILE HELPERS
# ============================================================

def get_patient_id(filename: str) -> str:
    """
    BraTS-GLI-00002-000_slice_082.npy
    ->
    BraTS-GLI-00002-000
    """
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
# EXACT SAME U-NET USED DURING TRAINING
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
# METRICS
# ============================================================

def calculate_counts(
    prediction: np.ndarray,
    target: np.ndarray,
):

    prediction = prediction.astype(
        np.uint8
    )

    target = target.astype(
        np.uint8
    )

    tp = np.sum(
        (prediction == 1)
        & (target == 1)
    )

    fp = np.sum(
        (prediction == 1)
        & (target == 0)
    )

    fn = np.sum(
        (prediction == 0)
        & (target == 1)
    )

    tn = np.sum(
        (prediction == 0)
        & (target == 0)
    )

    return (
        int(tp),
        int(fp),
        int(fn),
        int(tn),
    )


def metrics_from_counts(
    tp: int,
    fp: int,
    fn: int,
    tn: int,
):

    eps = 1e-8

    dice = (
        2 * tp
    ) / (
        2 * tp
        + fp
        + fn
        + eps
    )

    iou = (
        tp
    ) / (
        tp
        + fp
        + fn
        + eps
    )

    precision = (
        tp
    ) / (
        tp
        + fp
        + eps
    )

    recall = (
        tp
    ) / (
        tp
        + fn
        + eps
    )

    specificity = (
        tn
    ) / (
        tn
        + fp
        + eps
    )

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
    }


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(
    device: torch.device,
):

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found:\n"
            f"{CHECKPOINT_PATH}"
        )

    print()
    print("Loading checkpoint:")
    print(CHECKPOINT_PATH)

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

        print(
            "Checkpoint epoch:",
            checkpoint.get(
                "epoch",
                "unknown",
            ),
        )

        print(
            "Checkpoint validation Dice:",
            checkpoint.get(
                "validation_dice",
                "unknown",
            ),
        )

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

    print(
        "✓ Checkpoint loaded successfully."
    )

    return model


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 72)
    print(
        "240 x 240 HELD-OUT TEST "
        "SEGMENTATION EVALUATION"
    )
    print("=" * 72)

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

    # --------------------------------------------------------
    # Test patients
    # --------------------------------------------------------

    test_patients = set(
        str(x)
        for x in np.load(
            TEST_PATIENTS_PATH,
            allow_pickle=True,
        )
    )

    print()
    print(
        "Held-out test patients:",
        len(test_patients),
    )

    dataset = BraTS240Dataset(
        test_patients
    )

    loaded_patients = set(
        get_patient_id(
            f.name
        )
        for f in dataset.files
    )

    print(
        "Held-out test slices:",
        len(dataset),
    )

    print(
        "Unique test patients represented:",
        len(loaded_patients),
    )

    assert loaded_patients.issubset(
        test_patients
    )

    if len(
        loaded_patients
    ) != len(
        test_patients
    ):
        raise RuntimeError(
            "Not all expected test patients "
            "were represented."
        )

    print(
        "✓ Held-out patient isolation confirmed."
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
    # Model
    # --------------------------------------------------------

    model = load_model(
        device
    )

    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------

    rows = []

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0

    start_time = time.time()

    processed = 0

    print()
    print(
        "Running held-out inference..."
    )

    with torch.no_grad():

        for (
            images,
            masks,
            filenames,
        ) in loader:

            images = images.to(
                device,
                non_blocking=True,
            )

            logits = model(
                images
            )

            probabilities = (
                torch.sigmoid(
                    logits
                )
            )

            predictions = (
                probabilities
                >= THRESHOLD
            ).cpu().numpy()

            masks_np = (
                masks.numpy()
            )

            for index, filename in enumerate(
                filenames
            ):

                prediction = predictions[
                    index,
                    0,
                ]

                target = masks_np[
                    index,
                    0,
                ]

                (
                    tp,
                    fp,
                    fn,
                    tn,
                ) = calculate_counts(
                    prediction,
                    target,
                )

                metrics = metrics_from_counts(
                    tp,
                    fp,
                    fn,
                    tn,
                )

                total_tp += tp
                total_fp += fp
                total_fn += fn
                total_tn += tn

                rows.append(
                    {
                        "patient":
                            get_patient_id(
                                filename
                            ),
                        "filename":
                            filename,
                        **metrics,
                        "tp": tp,
                        "fp": fp,
                        "fn": fn,
                        "tn": tn,
                    }
                )

            processed += len(
                filenames
            )

            if (
                processed % 1000 == 0
                or processed
                == len(dataset)
            ):
                print(
                    f"Processed "
                    f"{processed:,}/"
                    f"{len(dataset):,} "
                    f"slices"
                )

    elapsed_seconds = (
        time.time()
        - start_time
    )

    # --------------------------------------------------------
    # Slice table
    # --------------------------------------------------------

    slice_df = pd.DataFrame(
        rows
    )

    slice_df.to_csv(
        SLICE_RESULTS_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # Patient metrics
    #
    # IMPORTANT:
    # aggregate TP/FP/FN/TN per patient rather
    # than simply averaging individual slices.
    # --------------------------------------------------------

    patient_rows = []

    for patient, group in slice_df.groupby(
        "patient"
    ):

        tp = int(
            group["tp"].sum()
        )

        fp = int(
            group["fp"].sum()
        )

        fn = int(
            group["fn"].sum()
        )

        tn = int(
            group["tn"].sum()
        )

        patient_metrics = (
            metrics_from_counts(
                tp,
                fp,
                fn,
                tn,
            )
        )

        patient_rows.append(
            {
                "patient": patient,
                "num_slices":
                    int(len(group)),
                **patient_metrics,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
            }
        )

    patient_df = pd.DataFrame(
        patient_rows
    )

    patient_df.to_csv(
        PATIENT_RESULTS_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # Global metrics
    # --------------------------------------------------------

    global_metrics = (
        metrics_from_counts(
            total_tp,
            total_fp,
            total_fn,
            total_tn,
        )
    )

    summary = {
        "experiment":
            "240x240 native-resolution "
            "multimodal 2D U-Net",

        "resolution":
            [240, 240],

        "modalities": [
            "FLAIR",
            "T1",
            "T1ce",
            "T2",
        ],

        "threshold":
            THRESHOLD,

        "test_patients":
            len(test_patients),

        "test_slices":
            len(slice_df),

        "mean_slice_dice":
            float(
                slice_df[
                    "dice"
                ].mean()
            ),

        "median_slice_dice":
            float(
                slice_df[
                    "dice"
                ].median()
            ),

        "mean_patient_dice":
            float(
                patient_df[
                    "dice"
                ].mean()
            ),

        "std_patient_dice":
            float(
                patient_df[
                    "dice"
                ].std()
            ),

        "global_dice":
            global_metrics[
                "dice"
            ],

        "global_iou":
            global_metrics[
                "iou"
            ],

        "global_precision":
            global_metrics[
                "precision"
            ],

        "global_recall":
            global_metrics[
                "recall"
            ],

        "global_specificity":
            global_metrics[
                "specificity"
            ],

        "total_tp":
            total_tp,

        "total_fp":
            total_fp,

        "total_fn":
            total_fn,

        "total_tn":
            total_tn,

        "inference_seconds":
            elapsed_seconds,

        "inference_minutes":
            elapsed_seconds / 60.0,
    }

    with SUMMARY_PATH.open(
        "w"
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
        )

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    print()
    print("=" * 72)
    print(
        "240 x 240 HELD-OUT TEST RESULTS"
    )
    print("=" * 72)

    print()
    print("SLICE LEVEL")
    print(
        f"Mean Dice   : "
        f"{summary['mean_slice_dice']:.6f}"
    )
    print(
        f"Median Dice : "
        f"{summary['median_slice_dice']:.6f}"
    )

    print()
    print("PATIENT LEVEL")
    print(
        f"Mean Dice   : "
        f"{summary['mean_patient_dice']:.6f}"
    )
    print(
        f"Std Dice    : "
        f"{summary['std_patient_dice']:.6f}"
    )

    print()
    print("GLOBAL PIXEL LEVEL")

    print(
        f"Dice        : "
        f"{summary['global_dice']:.6f}"
    )

    print(
        f"IoU         : "
        f"{summary['global_iou']:.6f}"
    )

    print(
        f"Precision   : "
        f"{summary['global_precision']:.6f}"
    )

    print(
        f"Recall      : "
        f"{summary['global_recall']:.6f}"
    )

    print(
        f"Specificity : "
        f"{summary['global_specificity']:.6f}"
    )

    print()
    print(
        f"Inference time: "
        f"{summary['inference_minutes']:.2f} min"
    )

    print()
    print("Saved:")
    print(SLICE_RESULTS_PATH)
    print(PATIENT_RESULTS_PATH)
    print(SUMMARY_PATH)

    print("=" * 72)


if __name__ == "__main__":
    main()

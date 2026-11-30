import os
from pathlib import Path

import nibabel as nib
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

# Original BraTS 2023 training data.
RAW_DATA_DIR = Path(
    os.environ.get(
        "CAMUF_BRATS_TRAIN_DIR",
        "/home/pa_ss26_fayaz_group3/brats_data/"
        "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
    )
)

# IMPORTANT:
# Everything created by this experiment stays inside this folder.
EXPERIMENT_DIR = Path(
    os.environ.get(
        "CAMUF_PROJECT_ROOT",
        "/home/pa_ss26_fayaz_group3/"
        "Uncertainity_aware_Medical_imaage_segmentation"
    )
) / "resolution_240_experiment"

IMAGE_OUTPUT_DIR = EXPERIMENT_DIR / "data" / "images"
MASK_OUTPUT_DIR = EXPERIMENT_DIR / "data" / "masks"


# For the first test, process ONLY 3 patients.
MAX_PATIENTS = None

# Keep only slices containing tumor, matching the main 128 pipeline.
KEEP_ONLY_TUMOR_SLICES = True

# Safety: do not overwrite anything that already exists.
OVERWRITE = False


# BraTS 2023 modality naming:
#
# t2f = FLAIR
# t1n = native T1
# t1c = contrast-enhanced T1
# t2w = T2
#
# Channel order for saved image:
# [FLAIR, T1, T1ce, T2]

MODALITIES = {
    "flair": "t2f",
    "t1": "t1n",
    "t1ce": "t1c",
    "t2": "t2w",
}


# ============================================================
# SAFETY CHECKS
# ============================================================

def safety_checks():
    if not RAW_DATA_DIR.exists():
        raise FileNotFoundError(
            f"Raw BraTS directory does not exist:\n{RAW_DATA_DIR}"
        )

    experiment_text = str(EXPERIMENT_DIR.resolve())

    if "resolution_240_experiment" not in experiment_text:
        raise RuntimeError(
            "SAFETY CHECK FAILED: output directory is not inside "
            "resolution_240_experiment."
        )

    IMAGE_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    MASK_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 70)
    print("240 x 240 RESOLUTION EXPERIMENT")
    print("=" * 70)
    print("Raw data:")
    print(RAW_DATA_DIR)
    print()
    print("Image output:")
    print(IMAGE_OUTPUT_DIR)
    print()
    print("Mask output:")
    print(MASK_OUTPUT_DIR)
    print()
    print(f"MAX_PATIENTS: {MAX_PATIENTS}")
    print(f"OVERWRITE: {OVERWRITE}")
    print()
    print(
        "IMPORTANT: Existing 128x128 processed data "
        "will NOT be modified."
    )
    print("=" * 70)


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_mri(volume: np.ndarray) -> np.ndarray:
    """
    Z-score normalize using only non-zero brain voxels.

    This follows the same principle as the main 128x128 pipeline.
    """

    volume = volume.astype(np.float32)

    brain_mask = volume != 0

    if not np.any(brain_mask):
        return volume

    brain_values = volume[brain_mask]

    mean = brain_values.mean()
    std = brain_values.std()

    if std < 1e-8:
        std = 1.0

    normalized = np.zeros_like(
        volume,
        dtype=np.float32,
    )

    normalized[brain_mask] = (
        volume[brain_mask] - mean
    ) / std

    normalized = np.clip(
        normalized,
        -5.0,
        5.0,
    )

    return normalized


# ============================================================
# FILE HELPERS
# ============================================================

def find_file(
    patient_dir: Path,
    patient_name: str,
    suffix: str,
) -> Path:
    path = (
        patient_dir
        / f"{patient_name}-{suffix}.nii.gz"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Missing file:\n{path}"
        )

    return path


def load_volume(path: Path) -> np.ndarray:
    image = nib.load(str(path))

    return image.get_fdata(
        dtype=np.float32
    )


# ============================================================
# PATIENT PREPROCESSING
# ============================================================

def preprocess_patient(
    patient_dir: Path,
) -> dict:
    patient_name = patient_dir.name

    print()
    print("-" * 70)
    print(f"Patient: {patient_name}")
    print("-" * 70)

    # --------------------------------------------------------
    # Load all 4 MRI modalities
    # --------------------------------------------------------

    modality_volumes = []

    for modality_name, braTS_suffix in MODALITIES.items():

        modality_path = find_file(
            patient_dir,
            patient_name,
            braTS_suffix,
        )

        volume = load_volume(
            modality_path
        )

        print(
            f"{modality_name:6s}: "
            f"{volume.shape}"
        )

        volume = normalize_mri(
            volume
        )

        modality_volumes.append(
            volume
        )

    # --------------------------------------------------------
    # Load segmentation
    # --------------------------------------------------------

    segmentation_path = find_file(
        patient_dir,
        patient_name,
        "seg",
    )

    segmentation = load_volume(
        segmentation_path
    )

    print(
        f"{'seg':6s}: "
        f"{segmentation.shape}"
    )

    # Merge all tumor labels into binary tumor / background.
    binary_segmentation = (
        segmentation > 0
    ).astype(np.uint8)

    # --------------------------------------------------------
    # Verify dimensions
    # --------------------------------------------------------

    reference_shape = (
        modality_volumes[0].shape
    )

    for volume in modality_volumes:
        if volume.shape != reference_shape:
            raise ValueError(
                f"Modality shape mismatch for {patient_name}"
            )

    if binary_segmentation.shape != reference_shape:
        raise ValueError(
            f"Segmentation shape mismatch for {patient_name}"
        )

    height, width, depth = reference_shape

    print()
    print(
        f"Native volume dimensions: "
        f"{height} x {width} x {depth}"
    )

    # This experiment should preserve the original in-plane size.
    if (height, width) != (240, 240):
        print(
            "WARNING: This patient is not 240 x 240 "
            f"in-plane. Found {height} x {width}."
        )

    # --------------------------------------------------------
    # Save axial slices
    # --------------------------------------------------------

    saved_slices = 0
    skipped_slices = 0

    for slice_index in range(depth):

        mask_slice = binary_segmentation[
            :,
            :,
            slice_index,
        ]

        if (
            KEEP_ONLY_TUMOR_SLICES
            and mask_slice.sum() == 0
        ):
            skipped_slices += 1
            continue

        # Build channels:
        # 0 = FLAIR
        # 1 = T1
        # 2 = T1ce
        # 3 = T2

        image_slice = np.stack(
            [
                volume[
                    :,
                    :,
                    slice_index,
                ]
                for volume in modality_volumes
            ],
            axis=0,
        ).astype(np.float32)

        mask_slice = mask_slice.astype(
            np.uint8
        )

        # ----------------------------------------------------
        # CRITICAL ASSERTIONS:
        # NO resizing has occurred.
        # ----------------------------------------------------

        assert image_slice.shape == (
            4,
            height,
            width,
        )

        assert mask_slice.shape == (
            height,
            width,
        )

        filename_base = (
            f"{patient_name}_"
            f"slice_{slice_index:03d}"
        )

        image_output_path = (
            IMAGE_OUTPUT_DIR
            / f"{filename_base}.npy"
        )

        mask_output_path = (
            MASK_OUTPUT_DIR
            / f"{filename_base}.npy"
        )

        if (
            not OVERWRITE
            and (
                image_output_path.exists()
                or mask_output_path.exists()
            )
        ):
            print(
                f"Skipping existing: "
                f"{filename_base}"
            )
            continue

        np.save(
            image_output_path,
            image_slice,
        )

        np.save(
            mask_output_path,
            mask_slice,
        )

        saved_slices += 1

    print()
    print(
        f"Saved tumor slices : {saved_slices}"
    )

    print(
        f"Skipped empty slices: {skipped_slices}"
    )

    return {
        "patient": patient_name,
        "saved": saved_slices,
        "skipped": skipped_slices,
        "shape": reference_shape,
    }


# ============================================================
# MAIN
# ============================================================

def main():
    safety_checks()

    patient_dirs = sorted(
        [
            path
            for path in RAW_DATA_DIR.iterdir()
            if path.is_dir()
            and path.name.startswith(
                "BraTS-GLI-"
            )
        ]
    )

    print()
    print(
        f"Total BraTS patient folders found: "
        f"{len(patient_dirs)}"
    )

    if MAX_PATIENTS is not None:
        patient_dirs = patient_dirs[
            :MAX_PATIENTS
        ]

    print(
        f"Patients selected for this test: "
        f"{len(patient_dirs)}"
    )

    results = []

    for patient_dir in patient_dirs:
        result = preprocess_patient(
            patient_dir
        )

        results.append(
            result
        )

    print()
    print("=" * 70)
    print("PREPROCESSING TEST COMPLETE")
    print("=" * 70)

    total_saved = sum(
        item["saved"]
        for item in results
    )

    print(
        f"Patients processed: {len(results)}"
    )

    print(
        f"Total slices saved: {total_saved}"
    )

    print()
    print(
        "Expected saved image shape:"
    )

    print(
        "    (4, 240, 240)"
    )

    print(
        "Expected saved mask shape:"
    )

    print(
        "    (240, 240)"
    )

    print()
    print(
        "Output is isolated inside:"
    )

    print(
        EXPERIMENT_DIR
    )

    print("=" * 70)


if __name__ == "__main__":
    main()

import os
import glob
import numpy as np
import nibabel as nib
import cv2
from tqdm import tqdm


PROJECT_ROOT = os.environ.get(
    "CAMUF_PROJECT_ROOT",
    "/home/pa_ss26_fayaz_group3/"
    "Uncertainity_aware_Medical_imaage_segmentation"
)

RAW_DATA_DIR = os.environ.get(
    "CAMUF_BRATS_TRAIN_DIR",
    "/home/pa_ss26_fayaz_group3/brats_data/"
    "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "data/processed_multimodal"
)

IMAGE_SIZE = 128
MAX_PATIENTS = None

# FLAIR, T1, T1ce, T2
MODALITIES = ["t2f", "t1n", "t1c", "t2w"]


def normalize_mri(volume):
    """
    Z-score normalization using non-zero brain voxels.

    Background voxels remain zero.
    """
    volume = volume.astype(np.float32)

    brain_mask = volume != 0
    non_zero = volume[brain_mask]

    if non_zero.size == 0:
        return volume

    mean = non_zero.mean()
    std = non_zero.std()

    normalized = np.zeros_like(volume, dtype=np.float32)

    normalized[brain_mask] = (
        volume[brain_mask] - mean
    ) / (std + 1e-8)

    normalized = np.clip(normalized, -5, 5)

    return normalized


def preprocess_patient(
    patient_path,
    image_output_dir,
    mask_output_dir
):
    patient_name = os.path.basename(patient_path)

    modality_volumes = []

    for modality in MODALITIES:
        modality_path = os.path.join(
            patient_path,
            f"{patient_name}-{modality}.nii.gz"
        )

        if not os.path.exists(modality_path):
            raise FileNotFoundError(
                f"Missing modality: {modality_path}"
            )

        volume = nib.load(modality_path).get_fdata()
        volume = normalize_mri(volume)

        modality_volumes.append(volume)

    segmentation_path = os.path.join(
        patient_path,
        f"{patient_name}-seg.nii.gz"
    )

    if not os.path.exists(segmentation_path):
        raise FileNotFoundError(
            f"Missing segmentation: {segmentation_path}"
        )

    mask = nib.load(segmentation_path).get_fdata()
    binary_mask = (mask > 0).astype(np.float32)

    saved_count = 0

    for slice_idx in range(binary_mask.shape[2]):
        mask_slice = binary_mask[:, :, slice_idx]

        # Keep only tumor-containing slices for the baseline experiment.
        if mask_slice.sum() == 0:
            continue

        channels = []

        for volume in modality_volumes:
            image_slice = volume[:, :, slice_idx]

            image_slice = cv2.resize(
                image_slice,
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=cv2.INTER_LINEAR
            )

            channels.append(
                image_slice.astype(np.float32)
            )

        # Shape: (4, 128, 128)
        image_4ch = np.stack(
            channels,
            axis=0
        )

        mask_slice = cv2.resize(
            mask_slice,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_NEAREST
        )

        # Shape: (1, 128, 128)
        mask_slice = mask_slice[
            np.newaxis, :, :
        ].astype(np.float32)

        filename = (
            f"{patient_name}_slice_{slice_idx:03d}.npy"
        )

        np.save(
            os.path.join(
                image_output_dir,
                filename
            ),
            image_4ch
        )

        np.save(
            os.path.join(
                mask_output_dir,
                filename
            ),
            mask_slice
        )

        saved_count += 1

    return saved_count


def main():
    image_output_dir = os.path.join(
        OUTPUT_DIR,
        "images"
    )

    mask_output_dir = os.path.join(
        OUTPUT_DIR,
        "masks"
    )

    os.makedirs(
        image_output_dir,
        exist_ok=True
    )

    os.makedirs(
        mask_output_dir,
        exist_ok=True
    )

    patient_folders = sorted(
        glob.glob(
            os.path.join(
                RAW_DATA_DIR,
                "BraTS-GLI-*"
            )
        )
    )

    print(
        "Total patients found:",
        len(patient_folders)
    )

    if MAX_PATIENTS is not None:
        patient_folders = patient_folders[
            :MAX_PATIENTS
        ]

    total_slices = 0
    failed_patients = []

    for patient_path in tqdm(patient_folders):
        try:
            saved_count = preprocess_patient(
                patient_path,
                image_output_dir,
                mask_output_dir
            )

            total_slices += saved_count

        except Exception as error:
            patient_name = os.path.basename(
                patient_path
            )

            failed_patients.append(patient_name)

            print(
                f"\nFailed patient "
                f"{patient_name}: {error}"
            )

    print("\nPreprocessing completed.")
    print(
        "Total saved tumor slices:",
        total_slices
    )
    print(
        "Failed patients:",
        len(failed_patients)
    )
    print(
        "Images saved in:",
        image_output_dir
    )
    print(
        "Masks saved in:",
        mask_output_dir
    )


if __name__ == "__main__":
    main()
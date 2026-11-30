import os
import glob
import numpy as np
import nibabel as nib
import cv2
from tqdm import tqdm


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = os.environ.get(
    "CAMUF_PROJECT_ROOT",
    "/home/pa_ss26_fayaz_group3/"
    "Uncertainity_aware_Medical_imaage_segmentation"
)

RAW_DATA_DIR = os.path.join(
    PROJECT_ROOT,
    "external_validation/brats_peds/pilot30/BraTS-PEDs-External30"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "external_validation/brats_peds/pilot30/processed_128"
)

IMAGE_SIZE = 128

# IMPORTANT:
# Exact same channel order as Adult BraTS training.
# FLAIR, T1, T1ce, T2
MODALITIES = ["t2f", "t1n", "t1c", "t2w"]


# ============================================================
# NORMALIZATION
# Exact same implementation used for Adult BraTS
# ============================================================

def normalize_mri(volume):
    """
    Z-score normalization using non-zero brain voxels.

    Background voxels remain zero.

    This is intentionally identical to the preprocessing used
    for the Adult BraTS 2023 training data.
    """

    volume = volume.astype(np.float32)

    brain_mask = volume != 0
    non_zero = volume[brain_mask]

    if non_zero.size == 0:
        return volume

    mean = non_zero.mean()
    std = non_zero.std()

    normalized = np.zeros_like(
        volume,
        dtype=np.float32
    )

    normalized[brain_mask] = (
        volume[brain_mask] - mean
    ) / (std + 1e-8)

    normalized = np.clip(
        normalized,
        -5,
        5
    )

    return normalized


# ============================================================
# PATIENT PREPROCESSING
# ============================================================

def preprocess_patient(
    patient_path,
    image_output_dir,
    mask_output_dir
):

    patient_name = os.path.basename(patient_path)

    modality_volumes = []

    # --------------------------------------------------------
    # Load + normalize four modalities
    # --------------------------------------------------------

    for modality in MODALITIES:

        modality_path = os.path.join(
            patient_path,
            f"{patient_name}-{modality}.nii.gz"
        )

        if not os.path.exists(modality_path):
            raise FileNotFoundError(
                f"Missing modality: {modality_path}"
            )

        volume = nib.load(
            modality_path
        ).get_fdata()

        volume = normalize_mri(
            volume
        )

        modality_volumes.append(
            volume
        )

    # --------------------------------------------------------
    # Load segmentation
    # --------------------------------------------------------

    segmentation_path = os.path.join(
        patient_path,
        f"{patient_name}-seg.nii.gz"
    )

    if not os.path.exists(segmentation_path):
        raise FileNotFoundError(
            f"Missing segmentation: {segmentation_path}"
        )

    mask = nib.load(
        segmentation_path
    ).get_fdata()

    # Exact same binary whole-tumor definition
    # as Adult BraTS experiment.
    binary_mask = (
        mask > 0
    ).astype(np.float32)

    saved_count = 0

    # --------------------------------------------------------
    # Slice-wise processing
    # --------------------------------------------------------

    for slice_idx in range(
        binary_mask.shape[2]
    ):

        mask_slice = binary_mask[
            :, :, slice_idx
        ]

        # Exact same evaluation convention used in the
        # Adult BraTS preprocessing:
        # retain only tumor-containing slices.
        if mask_slice.sum() == 0:
            continue

        channels = []

        for volume in modality_volumes:

            image_slice = volume[
                :, :, slice_idx
            ]

            image_slice = cv2.resize(
                image_slice,
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=cv2.INTER_LINEAR
            )

            channels.append(
                image_slice.astype(
                    np.float32
                )
            )

        # Shape:
        # (4, 128, 128)
        image_4ch = np.stack(
            channels,
            axis=0
        )

        # Nearest-neighbour interpolation for segmentation
        mask_slice = cv2.resize(
            mask_slice,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_NEAREST
        )

        # Shape:
        # (1, 128, 128)
        mask_slice = mask_slice[
            np.newaxis, :, :
        ].astype(np.float32)

        filename = (
            f"{patient_name}_slice_"
            f"{slice_idx:03d}.npy"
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


# ============================================================
# MAIN
# ============================================================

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
                "BraTS-PED-*"
            )
        )
    )

    print("=" * 70)
    print("BraTS-PEDs External Validation Preprocessing")
    print("=" * 70)

    print(
        "Input:",
        RAW_DATA_DIR
    )

    print(
        "Output:",
        OUTPUT_DIR
    )

    print(
        "Image size:",
        IMAGE_SIZE
    )

    print(
        "Modalities:",
        MODALITIES
    )

    print(
        "Total patients found:",
        len(patient_folders)
    )

    if len(patient_folders) == 0:
        raise RuntimeError(
            "No BraTS-PED patient folders found."
        )

    total_slices = 0
    failed_patients = []

    patient_slice_counts = {}

    for patient_path in tqdm(
        patient_folders
    ):

        patient_name = os.path.basename(
            patient_path
        )

        try:

            saved_count = preprocess_patient(
                patient_path,
                image_output_dir,
                mask_output_dir
            )

            patient_slice_counts[
                patient_name
            ] = saved_count

            total_slices += saved_count

        except Exception as error:

            failed_patients.append(
                patient_name
            )

            print(
                f"\nFailed patient "
                f"{patient_name}: {error}"
            )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("PREPROCESSING COMPLETE")
    print("=" * 70)

    print(
        "Patients processed:",
        len(patient_slice_counts)
    )

    print(
        "Patients failed:",
        len(failed_patients)
    )

    print(
        "Total tumor-containing slices:",
        total_slices
    )

    if patient_slice_counts:

        counts = np.array(
            list(
                patient_slice_counts.values()
            )
        )

        print(
            "Mean slices/patient:",
            float(counts.mean())
        )

        print(
            "Min slices/patient:",
            int(counts.min())
        )

        print(
            "Max slices/patient:",
            int(counts.max())
        )

    print(
        "Images saved:",
        len(
            glob.glob(
                os.path.join(
                    image_output_dir,
                    "*.npy"
                )
            )
        )
    )

    print(
        "Masks saved:",
        len(
            glob.glob(
                os.path.join(
                    mask_output_dir,
                    "*.npy"
                )
            )
        )
    )

    if failed_patients:

        print("\nFailed patients:")

        for patient in failed_patients:
            print(
                "  ",
                patient
            )

    print("=" * 70)


if __name__ == "__main__":
    main()

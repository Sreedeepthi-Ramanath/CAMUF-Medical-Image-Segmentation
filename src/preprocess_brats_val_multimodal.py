import os
import glob
import numpy as np
import nibabel as nib
import cv2
from tqdm import tqdm

PROJECT_ROOT = os.environ.get("CAMUF_PROJECT_ROOT", "/home/pa_ss26_fayaz_group3/Uncertainity_aware_Medical_imaage_segmentation")
RAW_DATA_DIR = os.environ.get("CAMUF_BRATS_VAL_DIR", "/home/pa_ss26_fayaz_group3/brats_val_data/ASNR-MICCAI-BraTS2023-GLI-Challenge-ValidationData")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data/validation_multimodal")

IMAGE_SIZE = 128
MAX_PATIENTS = None

MODALITIES = ["t2f", "t1n", "t1c", "t2w"]  # FLAIR, T1, T1ce, T2


def normalize_mri(volume):
    volume = volume.astype(np.float32)
    non_zero = volume[volume > 0]

    if len(non_zero) == 0:
        return volume

    mean = non_zero.mean()
    std = non_zero.std()

    volume = (volume - mean) / (std + 1e-8)
    volume = np.clip(volume, -5, 5)

    return volume


def preprocess_patient(patient_path, image_output_dir, mask_output_dir):
    patient_name = os.path.basename(patient_path)

    modality_volumes = []

    for mod in MODALITIES:
        path = os.path.join(patient_path, f"{patient_name}-{mod}.nii.gz")
        volume = nib.load(path).get_fdata()
        volume = normalize_mri(volume)
        modality_volumes.append(volume)

    seg_path = os.path.join(patient_path, f"{patient_name}-seg.nii.gz")
    mask = nib.load(seg_path).get_fdata()
    binary_mask = (mask > 0).astype(np.float32)

    saved_count = 0

    for slice_idx in range(binary_mask.shape[2]):
        mask_slice = binary_mask[:, :, slice_idx]

        if mask_slice.sum() == 0:
            continue

        channels = []

        for volume in modality_volumes:
            image_slice = volume[:, :, slice_idx]
            image_slice = cv2.resize(image_slice, (IMAGE_SIZE, IMAGE_SIZE))
            channels.append(image_slice.astype(np.float32))

        image_4ch = np.stack(channels, axis=0)

        mask_slice = cv2.resize(
            mask_slice,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_NEAREST
        )

        image_filename = f"{patient_name}_slice_{slice_idx:03d}.npy"
        mask_filename = f"{patient_name}_slice_{slice_idx:03d}.npy"

        np.save(os.path.join(image_output_dir, image_filename), image_4ch)
        np.save(os.path.join(mask_output_dir, mask_filename), mask_slice[np.newaxis, :, :].astype(np.float32))

        saved_count += 1

    return saved_count


def main():
    image_output_dir = os.path.join(OUTPUT_DIR, "images")
    mask_output_dir = os.path.join(OUTPUT_DIR, "masks")

    os.makedirs(image_output_dir, exist_ok=True)
    os.makedirs(mask_output_dir, exist_ok=True)

    patient_folders = sorted(glob.glob(os.path.join(RAW_DATA_DIR, "BraTS-GLI-*")))

    print("Total patients found:", len(patient_folders))

    if MAX_PATIENTS is not None:
        patient_folders = patient_folders[:MAX_PATIENTS]

    total_slices = 0

    for patient_path in tqdm(patient_folders):
        total_slices += preprocess_patient(patient_path, image_output_dir, mask_output_dir)

    print("Preprocessing completed.")
    print("Total saved tumor slices:", total_slices)
    print("Images saved in:", image_output_dir)
    print("Masks saved in:", mask_output_dir)


if __name__ == "__main__":
    main()
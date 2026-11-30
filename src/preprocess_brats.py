import os
import glob
import numpy as np
import nibabel as nib
import cv2
from tqdm import tqdm

PROJECT_ROOT = os.environ.get("CAMUF_PROJECT_ROOT", "/home/pa_ss26_fayaz_group3/Uncertainity_aware_Medical_imaage_segmentation")
RAW_DATA_DIR = os.environ.get("CAMUF_BRATS_TRAIN_DIR", "/home/pa_ss26_fayaz_group3/brats_data/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data/processed")

IMAGE_SIZE = 128
MAX_PATIENTS = None   


def normalize_mri(volume):
    """
    Z-score normalization using only non-zero brain pixels.
    """
    volume = volume.astype(np.float32)
    non_zero_pixels = volume[volume > 0]

    if len(non_zero_pixels) == 0:
        return volume

    mean = non_zero_pixels.mean()
    std = non_zero_pixels.std()

    volume = (volume - mean) / (std + 1e-8)
    volume = np.clip(volume, -5, 5)

    return volume


def preprocess_patient(patient_path, patient_id, image_output_dir, mask_output_dir):
    patient_name = os.path.basename(patient_path)

    flair_path = os.path.join(patient_path, f"{patient_name}-t2f.nii.gz")
    seg_path = os.path.join(patient_path, f"{patient_name}-seg.nii.gz")

    flair = nib.load(flair_path).get_fdata()
    mask = nib.load(seg_path).get_fdata()

    flair = normalize_mri(flair)

    # Convert multi-class mask to binary mask
    binary_mask = (mask > 0).astype(np.float32)

    saved_count = 0

    for slice_idx in range(flair.shape[2]):
        image_slice = flair[:, :, slice_idx]
        mask_slice = binary_mask[:, :, slice_idx]

        # Keep only slices that contain tumor
        if mask_slice.sum() == 0:
            continue

        image_slice = cv2.resize(image_slice, (IMAGE_SIZE, IMAGE_SIZE))
        mask_slice = cv2.resize(mask_slice, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_NEAREST)

        image_filename = f"{patient_name}_slice_{slice_idx:03d}.npy"
        mask_filename = f"{patient_name}_slice_{slice_idx:03d}.npy"

        np.save(os.path.join(image_output_dir, image_filename), image_slice.astype(np.float32))
        np.save(os.path.join(mask_output_dir, mask_filename), mask_slice.astype(np.float32))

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
        patient_id = os.path.basename(patient_path)
        saved_count = preprocess_patient(patient_path, patient_id, image_output_dir, mask_output_dir)
        total_slices += saved_count

    print("Preprocessing completed.")
    print("Total saved tumor slices:", total_slices)
    print("Images saved in:", image_output_dir)
    print("Masks saved in:", mask_output_dir)


if __name__ == "__main__":
    main()

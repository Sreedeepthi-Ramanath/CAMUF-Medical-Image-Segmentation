import numpy as np
import torch
from torch.utils.data import Dataset


class BraTSDataset(Dataset):
    def __init__(self, image_files, mask_files):
        if len(image_files) != len(mask_files):
            raise ValueError(
                "The number of image files and mask files must match."
            )

        self.image_files = image_files
        self.mask_files = mask_files

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        image = np.load(
            self.image_files[idx]
        ).astype(np.float32)

        mask = np.load(
            self.mask_files[idx]
        ).astype(np.float32)

        # Old FLAIR-only data:
        # (128, 128) -> (1, 128, 128)
        if image.ndim == 2:
            image = np.expand_dims(image, axis=0)

        # Old masks:
        # (128, 128) -> (1, 128, 128)
        if mask.ndim == 2:
            mask = np.expand_dims(mask, axis=0)

        if image.ndim != 3:
            raise ValueError(
                f"Expected image shape (C, H, W), "
                f"but received {image.shape} "
                f"from {self.image_files[idx]}"
            )

        if mask.ndim != 3 or mask.shape[0] != 1:
            raise ValueError(
                f"Expected mask shape (1, H, W), "
                f"but received {mask.shape} "
                f"from {self.mask_files[idx]}"
            )

        return (
            torch.from_numpy(image),
            torch.from_numpy(mask)
        )
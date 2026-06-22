import numpy as np
from torch.utils.data import Dataset

class BraTSDataset(Dataset):

    def __init__(self, image_files, mask_files):
        self.image_files = image_files
        self.mask_files = mask_files

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):

        image = np.load(self.image_files[idx]).astype(np.float32)
        mask = np.load(self.mask_files[idx]).astype(np.float32)

        image = np.expand_dims(image, axis=0)
        mask = np.expand_dims(mask, axis=0)

        return image, mask
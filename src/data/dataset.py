"""BDD100K Semantic Segmentation Dataset.

Images : <stem>.jpg
Masks  : <stem>_train_id.png  (uint8, class IDs 0-18, void = 255)
"""
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class BDD100KSegDataset(Dataset):
    """BDD100K semantic segmentation dataset.

    Args:
        image_dir:  Path to image folder  (e.g. bdd100k_seg/.../seg/images/train)
        mask_dir:   Path to mask folder   (e.g. bdd100k_seg/.../seg/labels/train)
        split_file: Path to .txt file listing image stems, one per line
        transform:  Albumentations Compose transform (applied jointly to image + mask)
    """

    MASK_SUFFIX = "_train_id.png"

    def __init__(self, image_dir, mask_dir, split_file, transform=None, decode_reduction: int = 1):
        self.image_dir = Path(image_dir)
        self.mask_dir  = Path(mask_dir)
        self.transform = transform
        self.decode_reduction = decode_reduction

        if self.decode_reduction not in (1, 2, 4, 8):
            raise ValueError("decode_reduction must be one of 1, 2, 4, or 8")

        with open(split_file, "r", encoding="utf-8") as f:
            self.stems = [line.strip() for line in f if line.strip()]

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, idx):
        stem = self.stems[idx]

        # Load image with OpenCV and convert BGR -> RGB.
        # This avoids PIL->NumPy conversion spikes seen on some Windows setups.
        img_path = self.image_dir / f"{stem}.jpg"
        image_read_flags = {
            1: cv2.IMREAD_COLOR,
            2: cv2.IMREAD_REDUCED_COLOR_2,
            4: cv2.IMREAD_REDUCED_COLOR_4,
            8: cv2.IMREAD_REDUCED_COLOR_8,
        }
        image = cv2.imread(str(img_path), image_read_flags[self.decode_reduction])
        if image is None:
            raise FileNotFoundError(f"Failed to read image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Load mask (uint8 class IDs, void = 255)
        mask_path = self.mask_dir / f"{stem}{self.MASK_SUFFIX}"
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise FileNotFoundError(f"Failed to read mask: {mask_path}")

        # When images are JPEG-decoded at reduced resolution, keep mask alignment
        # by resizing the label map to the same spatial size with nearest-neighbor.
        if self.decode_reduction != 1 and mask.shape[:2] != image.shape[:2]:
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

        if self.transform:
            out   = self.transform(image=image, mask=mask)
            image = out["image"]   # ToTensorV2 → [3, H, W] float32 normalised
            mask  = out["mask"]    # ToTensorV2 → [H, W] uint8 tensor

        # Ensure mask is int64 (required by CrossEntropyLoss)
        if isinstance(mask, torch.Tensor):
            mask = mask.long()
        else:
            mask = torch.from_numpy(mask).long()

        return {"image": image, "mask": mask, "stem": stem}

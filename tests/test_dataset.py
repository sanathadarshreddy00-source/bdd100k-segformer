"""Tests for BDD100KSegDataset — no GPU required, uses synthetic data."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset import BDD100KSegDataset
from src.data.transforms import get_val_transforms


def _make_synthetic_dataset(tmp_path: Path, n: int = 5, img_size=(720, 1280)):
    """Create n synthetic image/mask pairs in tmp_path."""
    img_dir  = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    img_dir.mkdir(); mask_dir.mkdir()

    stems = [f"sample_{i:04d}" for i in range(n)]

    for stem in stems:
        # Random RGB JPEG
        img = Image.fromarray(np.random.randint(0, 255, (*img_size, 3), dtype=np.uint8))
        img.save(img_dir / f"{stem}.jpg")

        # Random mask: class IDs 0-18 and some void (255)
        mask_arr          = np.random.randint(0, 19, img_size, dtype=np.uint8)
        mask_arr[0:10, :] = 255  # inject void pixels
        Image.fromarray(mask_arr).save(mask_dir / f"{stem}_train_id.png")

    # Write split file
    split_file = tmp_path / "val.txt"
    split_file.write_text("\n".join(stems))

    return img_dir, mask_dir, split_file, stems


def test_dataset_length(tmp_path):
    img_dir, mask_dir, split_file, stems = _make_synthetic_dataset(tmp_path, n=5)
    ds = BDD100KSegDataset(img_dir, mask_dir, split_file)
    assert len(ds) == 5


def test_dataset_output_shapes(tmp_path):
    img_dir, mask_dir, split_file, _ = _make_synthetic_dataset(tmp_path, n=3)
    transform = get_val_transforms([512, 512])
    ds        = BDD100KSegDataset(img_dir, mask_dir, split_file, transform=transform)
    sample    = ds[0]

    assert sample["image"].shape == (3, 512, 512), f"Unexpected image shape: {sample['image'].shape}"
    assert sample["mask"].shape  == (512, 512),    f"Unexpected mask shape: {sample['mask'].shape}"


def test_dataset_mask_dtype(tmp_path):
    import torch
    img_dir, mask_dir, split_file, _ = _make_synthetic_dataset(tmp_path, n=2)
    transform = get_val_transforms([256, 256])
    ds        = BDD100KSegDataset(img_dir, mask_dir, split_file, transform=transform)
    sample    = ds[0]

    assert sample["mask"].dtype == torch.int64, f"Mask dtype should be int64, got {sample['mask'].dtype}"


def test_dataset_mask_values(tmp_path):
    import torch
    img_dir, mask_dir, split_file, _ = _make_synthetic_dataset(tmp_path, n=2)
    transform = get_val_transforms([256, 256])
    ds        = BDD100KSegDataset(img_dir, mask_dir, split_file, transform=transform)

    for i in range(len(ds)):
        mask   = ds[i]["mask"]
        unique = torch.unique(mask).tolist()
        valid  = set(range(19)) | {255}
        bad    = set(unique) - valid
        assert not bad, f"Unexpected class IDs in mask {i}: {bad}"


def test_dataset_stem_key(tmp_path):
    img_dir, mask_dir, split_file, stems = _make_synthetic_dataset(tmp_path, n=3)
    ds = BDD100KSegDataset(img_dir, mask_dir, split_file)
    assert ds[0]["stem"] == stems[0]

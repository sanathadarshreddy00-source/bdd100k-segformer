"""
Script 01: Verify dataset integrity.

Checks:
  - All expected data directories exist
  - Image and mask counts match per split
  - Every image has a corresponding mask (stem + _train_id.png)
  - Spot-check 5 random masks: pixel values should be 0-18 or 255 only
"""
import sys
import random
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import paths


def check_directory(label: str, path: Path) -> bool:
    exists = path.exists() and path.is_dir()
    status = "OK" if exists else "MISSING"
    print(f"  [{status}] {label}: {path}")
    return exists


def count_files(path: Path, ext: str) -> list:
    return sorted(path.glob(f"*{ext}"))


def check_alignment(split: str, img_dir: Path, mask_dir: Path, mask_suffix: str):
    """Verify every image has a corresponding mask."""
    images = count_files(img_dir, ".jpg")
    masks  = count_files(mask_dir, mask_suffix)

    img_stems  = {f.stem for f in images}
    mask_stems = {f.name.replace(mask_suffix, "") for f in masks}

    missing_masks  = img_stems  - mask_stems
    orphan_masks   = mask_stems - img_stems

    print(f"\n  {split.upper()} split:")
    print(f"    Images : {len(images)}")
    print(f"    Masks  : {len(masks)}")

    if missing_masks:
        print(f"    WARN — {len(missing_masks)} images have no mask:")
        for s in sorted(missing_masks)[:5]:
            print(f"      {s}")
    else:
        print(f"    All images have a corresponding mask.")

    if orphan_masks:
        print(f"    WARN — {len(orphan_masks)} masks have no image.")
    else:
        print(f"    No orphan masks.")

    return len(missing_masks) == 0 and len(orphan_masks) == 0


def spot_check_masks(mask_dir: Path, mask_suffix: str, n: int = 5):
    """Sample n random masks and verify pixel value range."""
    masks = sorted(mask_dir.glob(f"*{mask_suffix}"))
    if not masks:
        print("  No masks found for spot-check.")
        return

    sample = random.sample(masks, min(n, len(masks)))
    print(f"\n  Spot-checking {len(sample)} random masks:")

    all_ok = True
    for mask_path in sample:
        arr        = np.array(Image.open(mask_path))
        unique_ids = np.unique(arr)
        valid_ids  = set(range(19)) | {255}
        bad_ids    = set(unique_ids.tolist()) - valid_ids

        status = "OK" if not bad_ids else f"BAD IDs {bad_ids}"
        print(f"    {mask_path.name}  |  unique values: {unique_ids.tolist()[:10]}  |  {status}")
        if bad_ids:
            all_ok = False

    if all_ok:
        print("    All spot-checked masks have valid class IDs (0-18 + 255).")


def main():
    print("=" * 65)
    print("STEP 01: VERIFY DATASET")
    print("=" * 65)

    MASK_SUFFIX = "_train_id.png"

    # 1. Directory existence
    print("\n[1] Checking data directories...")
    dirs_ok = all([
        check_directory("images/train", paths.IMAGES_TRAIN),
        check_directory("images/val",   paths.IMAGES_VAL),
        check_directory("images/test",  paths.IMAGES_TEST),
        check_directory("masks/train",  paths.MASKS_TRAIN),
        check_directory("masks/val",    paths.MASKS_VAL),
    ])

    if not dirs_ok:
        print("\nERROR: One or more data directories are missing. Check paths.yaml.")
        sys.exit(1)

    # 2. Image/mask alignment
    print("\n[2] Checking image ↔ mask alignment...")
    train_ok = check_alignment("train", paths.IMAGES_TRAIN, paths.MASKS_TRAIN, MASK_SUFFIX)
    val_ok   = check_alignment("val",   paths.IMAGES_VAL,   paths.MASKS_VAL,   MASK_SUFFIX)

    # 3. Spot-check mask pixel values
    print("\n[3] Spot-checking mask pixel values (train)...")
    spot_check_masks(paths.MASKS_TRAIN, MASK_SUFFIX)

    # 4. Summary
    print("\n" + "=" * 65)
    if train_ok and val_ok:
        print("DATASET VERIFIED — ready for script 02.")
    else:
        print("DATASET ISSUES FOUND — resolve before proceeding.")
    print("=" * 65)


if __name__ == "__main__":
    main()

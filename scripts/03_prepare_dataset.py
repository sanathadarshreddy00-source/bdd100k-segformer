"""
Script 03: Prepare dataset — generate split .txt files.

Writes:
  splits/train.txt  — one image stem per line (7000 entries)
  splits/val.txt    — one image stem per line (1000 entries)

These files are consumed by BDD100KSegDataset in scripts 04 and 05.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import paths


def write_split_file(image_dir: Path, out_path: Path, split_name: str):
    """Write a sorted list of image stems to a .txt file."""
    images = sorted(image_dir.glob("*.jpg"))
    if not images:
        print(f"  ERROR: No .jpg files found in {image_dir}")
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for img in images:
            f.write(img.stem + "\n")

    print(f"  [{split_name}] {len(images)} stems → {out_path}")
    return len(images)


def main():
    print("=" * 65)
    print("STEP 03: PREPARE DATASET SPLITS")
    print("=" * 65)

    paths.ensure_dirs(paths.SPLITS)

    train_count = write_split_file(
        paths.IMAGES_TRAIN,
        paths.SPLITS / "train.txt",
        "train",
    )
    val_count = write_split_file(
        paths.IMAGES_VAL,
        paths.SPLITS / "val.txt",
        "val",
    )

    # Also write test split (no masks — used only for inference in script 07)
    test_count = write_split_file(
        paths.IMAGES_TEST,
        paths.SPLITS / "test.txt",
        "test",
    )

    print("\n" + "=" * 65)
    print(f"Splits written:")
    print(f"  train: {train_count} images")
    print(f"  val:   {val_count} images")
    print(f"  test:  {test_count} images")
    print(f"\nReady for script 04 (training).")
    print("=" * 65)


if __name__ == "__main__":
    main()

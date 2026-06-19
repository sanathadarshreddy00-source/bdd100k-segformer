"""
Script 02: Explore dataset — class distribution and sample grid.

Outputs (saved to runs/segment/eda/):
  class_distribution.png — bar chart of pixel frequency per class
  sample_grid.png        — 4×4 grid of images with GT overlay

Run time: ~2-3 minutes (samples 500 masks for distribution).
"""
import sys
import random
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image
from tqdm import tqdm
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import paths
from src.utils.visualize import load_palette, overlay_mask_on_image

MASK_SUFFIX   = "_train_id.png"
NUM_CLASSES   = 19
SAMPLE_N      = 500   # masks to sample for distribution
GRID_N        = 16    # images for sample grid (4×4)
BDD_YAML      = paths.PROJECT_ROOT / "configs" / "bdd100k.yaml"


def compute_class_distribution(mask_dir: Path, n_sample: int):
    """Sample n_sample masks and accumulate pixel counts per class."""
    masks  = sorted(mask_dir.glob(f"*{MASK_SUFFIX}"))
    sample = random.sample(masks, min(n_sample, len(masks)))

    pixel_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for mask_path in tqdm(sample, desc="Computing class distribution"):
        arr = np.array(Image.open(mask_path))
        for cls in range(NUM_CLASSES):
            pixel_counts[cls] += (arr == cls).sum()

    total = pixel_counts.sum()
    return pixel_counts, total


def save_class_distribution(pixel_counts, total, class_names, palette, out_path: Path):
    freqs = pixel_counts / total * 100.0

    colors = [tuple(c / 255.0 for c in rgb) for rgb in palette]
    sorted_idx = np.argsort(freqs)[::-1]

    fig, ax = plt.subplots(figsize=(14, 6))
    bars = ax.bar(
        range(NUM_CLASSES),
        freqs[sorted_idx],
        color=[colors[i] for i in sorted_idx],
        edgecolor="black",
        linewidth=0.5,
    )
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_xticklabels([class_names[i] for i in sorted_idx], rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Pixel frequency (%)")
    ax.set_title(f"BDD100K — Class pixel distribution (sampled {SAMPLE_N} training masks)")

    for bar, idx in zip(bars, sorted_idx):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.1,
            f"{freqs[idx]:.1f}%",
            ha="center", va="bottom", fontsize=7,
        )

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path}")


def save_sample_grid(img_dir: Path, mask_dir: Path, palette, out_path: Path, n: int = 16):
    imgs   = sorted(img_dir.glob("*.jpg"))
    sample = random.sample(imgs, min(n, len(imgs)))
    cols   = 4
    rows   = (len(sample) + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3))
    axes = axes.flatten()

    for ax, img_path in zip(axes, sample):
        stem      = img_path.stem
        mask_path = mask_dir / f"{stem}{MASK_SUFFIX}"

        image = np.array(Image.open(img_path).convert("RGB"))
        mask  = np.array(Image.open(mask_path))
        blend = overlay_mask_on_image(image, mask, palette, alpha=0.5)

        ax.imshow(blend)
        ax.set_title(stem[:20], fontsize=7)
        ax.axis("off")

    for ax in axes[len(sample):]:
        ax.axis("off")

    plt.suptitle("BDD100K — Sample images with GT overlay (alpha=0.5)", fontsize=12)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"  Saved: {out_path}")


def main():
    print("=" * 65)
    print("STEP 02: EXPLORE DATASET")
    print("=" * 65)

    with open(BDD_YAML, "r") as f:
        bdd_cfg = yaml.safe_load(f)

    class_names = bdd_cfg["classes"]
    palette     = bdd_cfg["palette"]

    paths.ensure_dirs(paths.EDA)

    # --- Class distribution ---
    print(f"\n[1] Computing class pixel distribution ({SAMPLE_N} masks)...")
    pixel_counts, total = compute_class_distribution(paths.MASKS_TRAIN, SAMPLE_N)

    print("\n  Class frequencies (sorted by rarity):")
    sorted_by_freq = np.argsort(pixel_counts)
    for idx in sorted_by_freq:
        pct = pixel_counts[idx] / total * 100
        print(f"    {class_names[idx]:15s}  {pct:6.2f}%")

    save_class_distribution(
        pixel_counts, total, class_names, palette,
        paths.EDA / "class_distribution.png",
    )

    # --- Sample grid ---
    print(f"\n[2] Generating {GRID_N}-image sample grid...")
    save_sample_grid(
        paths.IMAGES_TRAIN, paths.MASKS_TRAIN, palette,
        paths.EDA / "sample_grid.png",
        n=GRID_N,
    )

    print("\n" + "=" * 65)
    print(f"EDA complete. Outputs in: {paths.EDA}")
    print("=" * 65)


if __name__ == "__main__":
    main()

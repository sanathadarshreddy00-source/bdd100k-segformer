"""
Tool: Generate inverse-frequency class weights for BDD100K.

Weights are computed from pixel counts across the training masks.
Higher weight = rarer class = more attention during training.

Output: runs/segment/class_weights.pt   (torch tensor, shape [19])

Usage:
    python tools/generate_class_weights.py
    python tools/generate_class_weights.py --n_sample 1000
"""
import sys
from pathlib import Path
import argparse

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import paths

NUM_CLASSES   = 19
MASK_SUFFIX   = "_train_id.png"
IGNORE_INDEX  = 255


def compute_class_weights(mask_dir: Path, n_sample: int) -> torch.Tensor:
    """Compute median-frequency balanced class weights.

    Method: weight_c = median(freq) / freq_c
    This is more stable than raw inverse-frequency for segmentation.

    Args:
        mask_dir: directory containing _train_id.png masks
        n_sample: number of masks to sample (use all if None)

    Returns:
        float32 tensor of shape [NUM_CLASSES]
    """
    import random
    masks = sorted(mask_dir.glob(f"*{MASK_SUFFIX}"))

    if n_sample and n_sample < len(masks):
        masks = random.sample(masks, n_sample)

    print(f"  Computing pixel counts over {len(masks)} masks...")

    pixel_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for mask_path in tqdm(masks):
        arr = np.array(Image.open(mask_path))
        for cls in range(NUM_CLASSES):
            pixel_counts[cls] += int((arr == cls).sum())

    total = pixel_counts.sum()
    freq  = pixel_counts / total

    # Median-frequency balancing
    median_freq = np.median(freq[freq > 0])
    weights     = np.where(freq > 0, median_freq / freq, 0.0)

    return torch.tensor(weights, dtype=torch.float32)


def main(args):
    print("=" * 60)
    print("TOOL: GENERATE CLASS WEIGHTS")
    print("=" * 60)

    weights = compute_class_weights(paths.MASKS_TRAIN, args.n_sample)

    # Print
    import yaml
    bdd_yaml = paths.PROJECT_ROOT / "configs" / "bdd100k.yaml"
    with open(bdd_yaml) as f:
        class_names = yaml.safe_load(f)["classes"]

    print(f"\n  {'Class':<16}  {'Weight':>8}")
    print("  " + "-" * 26)
    for name, w in zip(class_names, weights.numpy()):
        print(f"  {name:<16}  {w:>8.4f}")

    # Save
    paths.ensure_dirs(paths.RUNS_PROJECT)
    out_path = paths.RUNS_PROJECT / "class_weights.pt"
    torch.save(weights, out_path)
    print(f"\n  Saved: {out_path}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_sample", type=int, default=None,
                        help="Number of masks to sample (default: all 7000)")
    args = parser.parse_args()
    main(args)

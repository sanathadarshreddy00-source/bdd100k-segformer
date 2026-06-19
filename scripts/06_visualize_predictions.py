"""
Script 06: Visualise predictions — side-by-side grids.

Saves images of the form:
    [Original] | [GT overlay] | [Prediction overlay]

Usage:
    python scripts/06_visualize_predictions.py --weights runs/segment/<run>/weights/best.pt
    python scripts/06_visualize_predictions.py --weights ... --n 20
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import argparse
import random
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import paths
from src.utils.visualize import load_palette, overlay_mask_on_image
from src.data.dataset import BDD100KSegDataset
from src.data.transforms import get_val_transforms
from src.models.segformer import build_segformer, segformer_forward

BDD_YAML = paths.PROJECT_ROOT / "configs" / "bdd100k.yaml"


@torch.no_grad()
def run_inference(model, image_tensor, mask_shape, device):
    image_tensor = image_tensor.unsqueeze(0).to(device)
    logits = segformer_forward(model, image_tensor, tuple(mask_shape))
    pred   = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
    return pred


def tensor_to_rgb(image_tensor):
    """Denormalise ImageNet-normalised tensor to uint8 RGB numpy."""
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    img  = image_tensor.permute(1, 2, 0).numpy()
    img  = (img * std + mean).clip(0, 1)
    return (img * 255).astype(np.uint8)


def save_comparison_grid(samples, palette, out_path: Path):
    """Save a grid of [original | GT overlay | pred overlay] rows."""
    n    = len(samples)
    fig, axes = plt.subplots(n, 3, figsize=(15, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for i, (image_rgb, gt_mask, pred_mask, stem) in enumerate(samples):
        gt_overlay   = overlay_mask_on_image(image_rgb, gt_mask,   palette, alpha=0.55)
        pred_overlay = overlay_mask_on_image(image_rgb, pred_mask, palette, alpha=0.55)

        axes[i, 0].imshow(image_rgb);   axes[i, 0].set_title(f"Original\n{stem[:20]}", fontsize=8)
        axes[i, 1].imshow(gt_overlay);  axes[i, 1].set_title("Ground Truth", fontsize=8)
        axes[i, 2].imshow(pred_overlay);axes[i, 2].set_title("Prediction",   fontsize=8)

        for ax in axes[i]:
            ax.axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"  Saved: {out_path}")


def main(args):
    print("=" * 65)
    print("STEP 06: VISUALISE PREDICTIONS")
    print("=" * 65)

    with open(BDD_YAML, "r") as f:
        bdd_cfg = yaml.safe_load(f)
    palette     = bdd_cfg["palette"]

    weights_path = Path(args.weights)
    run_dir      = weights_path.parent.parent
    run_cfg_path = run_dir / "experiment_config.yaml"
    cfg_path     = run_cfg_path if run_cfg_path.exists() else paths.PROJECT_ROOT / "configs" / "experiment_config.yaml"

    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    device     = f"cuda:{cfg['training']['device']}" if torch.cuda.is_available() else "cpu"
    image_size = cfg["data"]["image_size"]

    # ── Dataset (no shuffle — manual sample) ─────────────────────────────────
    split_file = paths.SPLITS / "val.txt"
    with open(split_file) as f:
        all_stems = [l.strip() for l in f if l.strip()]
    sample_stems = random.sample(all_stems, min(args.n, len(all_stems)))

    transform = get_val_transforms(image_size)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_segformer(cfg["model"]["backbone"], bdd_cfg["num_classes"], pretrained=False).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()
    print(f"  Weights loaded from {weights_path}")

    # ── Run inference and collect ─────────────────────────────────────────────
    vis_dir = run_dir / "visualizations"
    samples = []

    for stem in sample_stems:
        img_path  = paths.IMAGES_VAL / f"{stem}.jpg"
        mask_path = paths.MASKS_VAL  / f"{stem}_train_id.png"

        image_rgb = np.array(Image.open(img_path).convert("RGB"))
        gt_mask   = np.array(Image.open(mask_path))

        transformed   = transform(image=image_rgb, mask=gt_mask)
        image_tensor  = transformed["image"]
        target_tensor = transformed["mask"]

        pred_mask = run_inference(model, image_tensor, target_tensor.shape, device)

        # Denorm for display
        display_rgb = tensor_to_rgb(image_tensor)
        samples.append((display_rgb, target_tensor.numpy().astype(np.uint8), pred_mask, stem))

    # ── Save grid ─────────────────────────────────────────────────────────────
    out_path = vis_dir / "predictions_grid.png"
    save_comparison_grid(samples, palette, out_path)

    print("\n" + "=" * 65)
    print(f"Saved {len(samples)} predictions to {vis_dir}")
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualise SegFormer predictions on val set")
    parser.add_argument("--weights", required=True, help="Path to best.pt")
    parser.add_argument("--n",       type=int, default=8, help="Number of images to visualise")
    args = parser.parse_args()
    main(args)

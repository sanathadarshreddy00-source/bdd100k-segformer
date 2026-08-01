"""
Script 05: Evaluate a trained model on the validation set.

Outputs (saved to runs/segment/<run>/eval/):
  metrics.txt           — mIoU, pixel accuracy, per-class IoU table
  confusion_matrix.png  — normalised confusion matrix heatmap
  iou_per_class.png     — per-class IoU bar chart

Usage:
    python scripts/05_evaluate.py --weights runs/segment/<run>/weights/best.pt
    python scripts/05_evaluate.py --weights runs/segment/<run>/weights/best.pt --tta
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import argparse
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import paths
from src.data.dataset import BDD100KSegDataset
from src.data.transforms import get_val_transforms
from src.models.segformer import build_segformer
from src.engine.evaluator import evaluate

BDD_YAML = paths.PROJECT_ROOT / "configs" / "bdd100k.yaml"


def print_per_class_table(class_names, iou_per_class):
    print(f"\n  {'Class':<16} {'IoU':>8}")
    print("  " + "-" * 26)
    for name, iou in zip(class_names, iou_per_class):
        iou_str = f"{iou*100:.2f}%" if not np.isnan(iou) else "  N/A "
        print(f"  {name:<16} {iou_str:>8}")


def save_iou_bar_chart(class_names, iou_per_class, palette, out_path: Path):
    colors = [tuple(c / 255.0 for c in rgb) for rgb in palette]
    ious   = np.nan_to_num(iou_per_class, nan=0.0) * 100

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(class_names, ious, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_ylabel("IoU (%)")
    ax.set_title("Per-class IoU")
    ax.set_ylim(0, 100)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_confusion_matrix(conf_mat_tensor, class_names, out_path: Path):
    cm = conf_mat_tensor.numpy().astype(np.float64)

    # Normalise row-wise (recall per class)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm  = np.divide(cm, row_sums, where=row_sums > 0, out=np.zeros_like(cm))

    num_classes = len(class_names)
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground Truth")
    ax.set_title("Normalised Confusion Matrix")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def main(args):
    print("=" * 65)
    print("STEP 05: EVALUATE MODEL")
    print("=" * 65)

    with open(BDD_YAML, "r") as f:
        bdd_cfg = yaml.safe_load(f)
    class_names = bdd_cfg["classes"]
    palette     = bdd_cfg["palette"]
    num_classes = bdd_cfg["num_classes"]

    # ── Load experiment config ─────────────────────────────────────────────────
    # Try to load from run directory first, fall back to project config
    weights_path = Path(args.weights)
    run_dir      = weights_path.parent.parent
    run_cfg_path = run_dir / "experiment_config.yaml"
    cfg_path     = run_cfg_path if run_cfg_path.exists() else paths.PROJECT_ROOT / "configs" / "experiment_config.yaml"

    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    device = f"cuda:{cfg['training']['device']}" if torch.cuda.is_available() else "cpu"
    image_size = cfg["data"]["image_size"]

    print(f"\n  Weights    : {weights_path}")
    print(f"  Device     : {device}")
    print(f"  TTA        : {args.tta}")

    # ── Dataset ────────────────────────────────────────────────────────────────
    val_ds = BDD100KSegDataset(
        image_dir  = paths.IMAGES_VAL,
        mask_dir   = paths.MASKS_VAL,
        split_file = paths.SPLITS / "val.txt",
        transform  = get_val_transforms(image_size),
    )
    n_workers  = cfg["data"].get("workers", 0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=n_workers)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_segformer(
        backbone    = cfg["model"]["backbone"],
        num_classes = num_classes,
        pretrained  = False,
    ).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    print(f"  Weights loaded.")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    results = evaluate(model, val_loader, device, num_classes, use_tta=args.tta)

    miou          = results["miou"]
    pixel_acc     = results["pixel_acc"]
    iou_per_class = results["iou_per_class"]
    conf_mat      = results["conf_mat"]

    # ── Print results ─────────────────────────────────────────────────────────
    print_per_class_table(class_names, iou_per_class)
    print(f"\n  {'mIoU':<16} {miou*100:.2f}%")
    print(f"  {'Pixel Accuracy':<16} {pixel_acc*100:.2f}%")

    # ── Save outputs ──────────────────────────────────────────────────────────
    eval_dir = run_dir / "eval"
    tta_tag  = "_tta" if args.tta else ""

    # metrics txt
    metrics_path = eval_dir / f"metrics{tta_tag}.txt"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w") as f:
        f.write(f"mIoU:           {miou*100:.4f}%\n")
        f.write(f"Pixel Accuracy: {pixel_acc*100:.4f}%\n\n")
        f.write(f"{'Class':<16}  {'IoU':>8}\n")
        f.write("-" * 26 + "\n")
        for name, iou in zip(class_names, iou_per_class):
            iou_str = f"{iou*100:.4f}%" if not np.isnan(iou) else "N/A"
            f.write(f"{name:<16}  {iou_str:>8}\n")
    print(f"\n  Saved: {metrics_path}")

    # per-class IoU bar chart
    save_iou_bar_chart(class_names, iou_per_class, palette, eval_dir / f"iou_per_class{tta_tag}.png")
    print(f"  Saved: {eval_dir / f'iou_per_class{tta_tag}.png'}")

    # confusion matrix heatmap
    save_confusion_matrix(conf_mat, class_names, eval_dir / f"confusion_matrix{tta_tag}.png")
    print(f"  Saved: {eval_dir / f'confusion_matrix{tta_tag}.png'}")

    print("\n" + "=" * 65)
    print(f"Evaluation complete.  mIoU = {miou*100:.2f}%")
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate SegFormer on BDD100K val set")
    parser.add_argument("--weights", required=True, help="Path to best.pt")
    parser.add_argument("--tta",     action="store_true", help="Enable test-time augmentation")
    args = parser.parse_args()
    main(args)

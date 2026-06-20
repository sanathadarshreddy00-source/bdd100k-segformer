"""
Script 04: Train SegFormer on BDD100K semantic segmentation.

Usage:
    python scripts/04_train.py
    python scripts/04_train.py --epochs 5          # quick pipeline validation
    python scripts/04_train.py --backbone nvidia/segformer-b2-finetuned-cityscapes-1024-1024

All hyperparameters are read from configs/experiment_config.yaml.
CLI flags override config values where supported.
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import argparse
import shutil
from pathlib import Path
from datetime import datetime

import torch
import yaml
from torch.amp import GradScaler
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.reproducibility import set_seed
from src.utils import paths
from src.utils.logger import SegLogger
from src.data.dataset import BDD100KSegDataset
from src.data.transforms import get_train_transforms, get_val_transforms
from src.models.registry import build_model
from src.engine.trainer import (
    build_loss, build_optimizer, build_scheduler,
    train_one_epoch, validate,
)


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base, returning a new dict."""
    result = base.copy()
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def load_class_weights(run_dir: Path, device: str):
    """Load pre-computed class weights if available."""
    weights_path = paths.PROJECT_ROOT / "runs" / "segment" / "class_weights.pt"
    if weights_path.exists():
        w = torch.load(weights_path, map_location="cpu", weights_only=True)
        print(f"  Loaded class weights from {weights_path}")
        return w
    print("  class_weights.pt not found — run tools/generate_class_weights.py first.")
    print("  Proceeding without class weights.")
    return None


def main(args):
    print("=" * 70)
    print("STEP 04: TRAIN SEGFORMER ON BDD100K")
    print("=" * 70)

    # ── Load config ──────────────────────────────────────────────────────────
    cfg_path = paths.PROJECT_ROOT / "configs" / "experiment_config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Profile override (applied before CLI so CLI wins)
    if args.profile:
        profile_path = Path(args.profile)
        with open(profile_path, "r", encoding="utf-8") as f:
            profile = yaml.safe_load(f)
        cfg = _deep_merge(cfg, profile)
        print(f"  Profile  : {profile_path.name}")

    # CLI overrides (highest priority)
    if args.model:
        cfg["model"]["architecture"] = args.model
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size:
        cfg["training"]["batch_size"] = args.batch_size
    if args.backbone:
        cfg["model"]["backbone"] = args.backbone
    if args.loss:
        cfg["loss"]["name"] = args.loss
    if args.no_wandb:
        cfg["logging"]["use_wandb"] = False

    # ── Reproducibility ───────────────────────────────────────────────────────
    set_seed(cfg["seed"])

    # ── Device ────────────────────────────────────────────────────────────────
    device = f"cuda:{cfg['training']['device']}" if torch.cuda.is_available() else "cpu"
    print(f"\n  Device   : {device}")
    if torch.cuda.is_available():
        print(f"  GPU      : {torch.cuda.get_device_name(0)}")
        print(f"  VRAM     : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ── Run directory ─────────────────────────────────────────────────────────
    timestamp    = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name     = f"{cfg['experiment']['name']}_{timestamp}"
    run_dir      = paths.RUNS_PROJECT / run_name
    weights_dir  = run_dir / "weights"
    paths.ensure_dirs(run_dir, weights_dir, paths.LOGS)

    # Save the effective (merged) config snapshot so the run is reproducible
    with open(run_dir / "experiment_config.yaml", "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)
    shutil.copy(paths.PROJECT_ROOT / "configs" / "paths.yaml", run_dir / "paths.yaml")
    print(f"\n  Run dir  : {run_dir}")

    # ── Logger ────────────────────────────────────────────────────────────────
    logger = SegLogger(cfg, run_dir)

    # ── Datasets ──────────────────────────────────────────────────────────────
    image_size        = cfg["data"]["image_size"]
    aug_cfg           = cfg["augmentation"]
    decode_reduction  = cfg["data"].get("decode_reduction", 1)

    train_ds = BDD100KSegDataset(
        image_dir  = paths.IMAGES_TRAIN,
        mask_dir   = paths.MASKS_TRAIN,
        split_file = paths.SPLITS / "train.txt",
        transform  = get_train_transforms(image_size, color_jitter=aug_cfg["color_jitter"]),
        decode_reduction = decode_reduction,
    )
    val_ds = BDD100KSegDataset(
        image_dir  = paths.IMAGES_VAL,
        mask_dir   = paths.MASKS_VAL,
        split_file = paths.SPLITS / "val.txt",
        transform  = get_val_transforms(image_size),
        decode_reduction = decode_reduction,
    )

    n_workers   = cfg["data"]["workers"]
    pin         = torch.cuda.is_available()
    persist     = n_workers > 0

    train_loader = DataLoader(
        train_ds,
        batch_size         = cfg["training"]["batch_size"],
        shuffle            = True,
        num_workers        = n_workers,
        pin_memory         = pin,
        persistent_workers = persist,
        drop_last          = True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size         = cfg["training"]["batch_size"],
        shuffle            = False,
        num_workers        = n_workers,
        pin_memory         = pin,
        persistent_workers = persist,
    )

    print(f"\n  Train samples : {len(train_ds)}")
    print(f"  Val samples   : {len(val_ds)}")
    print(f"  Batch size    : {cfg['training']['batch_size']}")
    print(f"  Decode x      : {decode_reduction}")

    # ── Model ─────────────────────────────────────────────────────────────────
    architecture = cfg["model"].get("architecture", "segformer")
    print(f"\n  Architecture : {architecture}")
    if architecture == "segformer":
        print(f"  Backbone     : {cfg['model']['backbone']}")
    elif architecture == "unet":
        print(f"  Encoder      : {cfg['model'].get('encoder', 'resnet18')}")
    model = build_model(architecture, cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Parameters   : {n_params:.1f}M")

    # ── Loss ──────────────────────────────────────────────────────────────────
    class_weights = load_class_weights(run_dir, device) if cfg["loss"]["use_class_weights"] else None
    loss_fn       = build_loss(cfg["loss"], class_weights=class_weights, device=device)
    print(f"\n  Loss function : {cfg['loss']['name']}  (class weights: {cfg['loss']['use_class_weights']})")

    # ── Optimiser & scheduler ─────────────────────────────────────────────────
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, cfg["training"]["epochs"], len(train_loader))

    scaler = GradScaler('cuda') if cfg.get("amp", True) and torch.cuda.is_available() else None

    # ── Training loop ─────────────────────────────────────────────────────────
    num_classes  = cfg["model"]["num_classes"]
    num_epochs   = cfg["training"]["epochs"]
    grad_clip    = cfg.get("grad_clip", 1.0)
    best_metric  = 0.0
    best_epoch   = 0

    print(f"\n  Epochs        : {num_epochs}")
    print(f"  AMP           : {scaler is not None}")
    print(f"  Scheduler     : {cfg['scheduler']['name']}")
    print("\n" + "-" * 70)
    print(f"{'Ep':>4}  {'Train Loss':>10}  {'Train mIoU':>10}  {'Val Loss':>10}  {'Val mIoU':>10}  {'Best':>5}")
    print("-" * 70)

    for epoch in range(1, num_epochs + 1):
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, scheduler, loss_fn,
            scaler, device, num_classes, grad_clip, epoch,
        )
        val_metrics = validate(model, val_loader, loss_fn, device, num_classes)

        val_miou = val_metrics["miou"]
        is_best  = val_miou > best_metric
        if is_best:
            best_metric = val_miou
            best_epoch  = epoch
            torch.save(model.state_dict(), weights_dir / "best.pt")

        torch.save(model.state_dict(), weights_dir / "last.pt")

        # Log
        global_step = epoch * len(train_loader)
        logger.log_scalars({
            "train/loss":      train_metrics["loss"],
            "train/miou":      train_metrics["miou"],
            "train/pixel_acc": train_metrics["pixel_acc"],
            "val/loss":        val_metrics["loss"],
            "val/miou":        val_miou,
            "val/pixel_acc":   val_metrics["pixel_acc"],
            "lr/backbone":     optimizer.param_groups[0]["lr"],
            "lr/decoder":      optimizer.param_groups[-1]["lr"],
        }, step=global_step)

        best_marker = "<-- best" if is_best else ""
        print(
            f"{epoch:>4}  "
            f"{train_metrics['loss']:>10.4f}  "
            f"{train_metrics['miou']*100:>9.2f}%  "
            f"{val_metrics['loss']:>10.4f}  "
            f"{val_miou*100:>9.2f}%  "
            f"{best_marker}"
        )

    # ── Done ──────────────────────────────────────────────────────────────────
    print("-" * 70)
    print(f"\nTraining complete.")
    print(f"  Best val mIoU : {best_metric*100:.2f}%  (epoch {best_epoch})")
    print(f"  Weights saved : {weights_dir}")

    logger.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SegFormer on BDD100K")
    parser.add_argument("--model",      type=str,   help="Model architecture: segformer | unet (overrides profile)")
    parser.add_argument("--profile",    type=str,   help="Path to profile YAML that overrides experiment_config.yaml")
    parser.add_argument("--epochs",     type=int,   help="Override number of epochs")
    parser.add_argument("--batch_size", type=int,   help="Override batch size")
    parser.add_argument("--backbone",   type=str,   help="Override backbone model ID (segformer only)")
    parser.add_argument("--loss",       type=str,   help="Override loss (cross_entropy | dicefocal)")
    parser.add_argument("--no_wandb",   action="store_true", help="Disable W&B for this run")
    args = parser.parse_args()
    main(args)

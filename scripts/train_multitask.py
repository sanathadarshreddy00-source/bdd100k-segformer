"""Thin CLI to train the 4-task BDD100K perception model."""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from bdd100k_perception.config import load_paths, load_stage1_config, load_taxonomy
from bdd100k_perception.data.dataset import BDD100KMultiTaskDataset, multitask_collate_fn
from bdd100k_perception.data.sampler import TaskBalancedBatchSampler
from bdd100k_perception.data.transforms import MultiTaskTransform
from bdd100k_perception.engine.reproducibility import set_seed
from bdd100k_perception.engine.trainer import fit
from bdd100k_perception.losses.multitask import MultiTaskLoss
from bdd100k_perception.models.factory import build_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 4-task BDD100K driving perception model.")
    parser.add_argument("--config", type=Path, default=None, help="Optional stage1 TOML config.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seg-per-batch", type=int, default=None)
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-val", type=int, default=None)
    parser.add_argument("--max-steps-per-epoch", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--mirror-dir", type=Path, default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-native-val", action="store_true")
    args = parser.parse_args()

    paths = load_paths(project_root=_ROOT)
    taxonomy = load_taxonomy(project_root=_ROOT)
    cfg = load_stage1_config(config_path=args.config, project_root=_ROOT)

    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["sampling"]["batch_size"] = args.batch_size
    if args.seg_per_batch is not None:
        cfg["sampling"]["seg_per_batch"] = args.seg_per_batch
    if args.backbone is not None:
        cfg["model"]["backbone"] = args.backbone
    if args.lr is not None:
        cfg["training"]["lr"] = args.lr
    if args.seed is not None:
        cfg["training"]["seed"] = args.seed
    if args.no_pretrained:
        cfg["model"]["pretrained"] = False
    if args.no_amp:
        cfg["training"]["amp"] = False

    seed = int(cfg["training"]["seed"])
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_hw = tuple(cfg["data"]["image_size"])
    batch_size = int(cfg["sampling"]["batch_size"])
    seg_per_batch = int(cfg["sampling"]["seg_per_batch"])

    train_tf = MultiTaskTransform(target_hw=image_hw, is_train=True, seed=seed)
    val_tf = MultiTaskTransform(target_hw=image_hw, is_train=False)

    train_ds = BDD100KMultiTaskDataset(
        paths=paths,
        taxonomy=taxonomy,
        split="train",
        split_column="multitask_split",
        transform=train_tf,
        lane_thickness=int(cfg["data"]["lane_thickness"]),
        bezier_steps=int(cfg["data"]["bezier_steps"]),
        limit=args.limit_train,
    )
    val_ds = BDD100KMultiTaskDataset(
        paths=paths,
        taxonomy=taxonomy,
        split="val",
        split_column="multitask_split",
        transform=val_tf,
        lane_thickness=int(cfg["data"]["lane_thickness"]),
        bezier_steps=int(cfg["data"]["bezier_steps"]),
        return_native_masks=not args.no_native_val,
        limit=args.limit_val,
        order="interleaved",
    )

    sampler = TaskBalancedBatchSampler(
        train_ds.has_seg_flags,
        train_ds.has_100k_flags,
        batch_size=batch_size,
        seg_per_batch=seg_per_batch,
        seed=seed,
    )
    pin = device.type == "cuda"
    persist = args.workers > 0

    train_loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        num_workers=args.workers,
        pin_memory=pin,
        persistent_workers=persist,
        collate_fn=multitask_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(batch_size, 4),
        shuffle=False,
        num_workers=args.workers,
        pin_memory=pin,
        persistent_workers=persist,
        collate_fn=multitask_collate_fn,
    )

    model = build_model(cfg, taxonomy).to(device)
    criterion = MultiTaskLoss(cfg, taxonomy).to(device)

    if args.run_dir is not None:
        run_dir = args.run_dir
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = paths.runs_dir / f"stage1_{cfg['model']['backbone']}_{stamp}"

    print(
        f"Training {cfg['model']['backbone']} on {device} | "
        f"train={len(train_ds)} val={len(val_ds)} | run_dir={run_dir}"
    )

    summary = fit(
        model=model,
        criterion=criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        taxonomy=taxonomy,
        cfg=cfg,
        run_dir=run_dir,
        device=device,
        resume_path=args.resume,
        mirror_dir=args.mirror_dir,
        max_steps_per_epoch=args.max_steps_per_epoch,
        max_val_batches=args.max_val_batches,
        native_val=not args.no_native_val,
    )
    print(f"Done. Best composite score: {summary['best_score'] * 100:.2f}%")


if __name__ == "__main__":
    main()

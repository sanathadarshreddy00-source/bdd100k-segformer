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
from bdd100k_perception.engine.hardware import configure_cuda_backend, detect_hardware_profile
from bdd100k_perception.engine.reproducibility import set_seed
from bdd100k_perception.engine.trainer import fit
from bdd100k_perception.losses.multitask import MultiTaskLoss
from bdd100k_perception.models.factory import build_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 4-task BDD100K driving perception model.")
    parser.add_argument("--config", type=Path, default=None, help="Optional stage1 TOML config.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--val-batch-size", type=int, default=None)
    parser.add_argument("--seg-per-batch", type=int, default=None)
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--prefetch-factor", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-val", type=int, default=None)
    parser.add_argument("--max-steps-per-epoch", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--mirror-dir", type=Path, default=None)
    parser.add_argument("--precision", type=str, choices=("bf16", "fp16", "fp32"), default=None)
    parser.add_argument("--auto-hardware", action="store_true")
    parser.add_argument("--no-auto-hardware", action="store_true")
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--no-channels-last", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--direct-rasterize", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-native-val", action="store_true")
    args = parser.parse_args()

    paths = load_paths(project_root=_ROOT)
    taxonomy = load_taxonomy(project_root=_ROOT)
    cfg = load_stage1_config(config_path=args.config, project_root=_ROOT)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    orig_cfg_bs = int(cfg["sampling"]["batch_size"])
    auto_hw = args.auto_hardware or (
        bool(cfg["training"].get("auto_hardware", False)) and not args.no_auto_hardware
    )
    hw_profile = detect_hardware_profile(device, base_batch_size=orig_cfg_bs)
    configure_cuda_backend(hw_profile)

    if auto_hw:
        if args.batch_size is None:
            cfg["sampling"]["batch_size"] = hw_profile.batch_size
            if args.lr is None and hw_profile.batch_size != orig_cfg_bs:
                cfg["training"]["lr"] = round(
                    float(cfg["training"]["lr"]) * hw_profile.lr_scale, 8
                )
        if args.precision is None:
            cfg["training"]["precision"] = hw_profile.precision
        cfg["hardware_profile"] = hw_profile.to_dict()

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
    if args.precision is not None:
        cfg["training"]["precision"] = args.precision
    if args.seed is not None:
        cfg["training"]["seed"] = args.seed
    if args.no_pretrained:
        cfg["model"]["pretrained"] = False
    if args.no_amp:
        cfg["training"]["amp"] = False
        cfg["training"]["precision"] = "fp32"

    seed = int(cfg["training"]["seed"])
    set_seed(seed)

    dcfg = cfg["data"]
    image_hw = tuple(dcfg["image_size"])
    batch_size = int(cfg["sampling"]["batch_size"])
    seg_per_batch = min(int(cfg["sampling"]["seg_per_batch"]), batch_size)
    cfg["sampling"]["seg_per_batch"] = seg_per_batch

    workers = (
        args.workers
        if args.workers is not None
        else (hw_profile.num_workers if auto_hw else 0)
    )
    val_workers = (
        args.workers
        if args.workers is not None
        else (hw_profile.val_workers if auto_hw else 0)
    )
    val_batch_size = (
        args.val_batch_size
        if args.val_batch_size is not None
        else (hw_profile.val_batch_size if auto_hw else min(batch_size, 4))
    )
    prefetch_factor = (
        args.prefetch_factor
        if args.prefetch_factor is not None
        else (hw_profile.prefetch_factor if auto_hw else 2)
    )
    val_prefetch_factor = (
        args.prefetch_factor
        if args.prefetch_factor is not None
        else (hw_profile.val_prefetch_factor if auto_hw else 2)
    )
    if args.no_channels_last:
        channels_last = False
    elif args.channels_last:
        channels_last = True
    elif auto_hw:
        channels_last = hw_profile.channels_last
    else:
        channels_last = bool(cfg["training"].get("channels_last", False))
    compile_model = bool(args.compile or (auto_hw and hw_profile.compile_model))
    direct_rasterize = bool(args.direct_rasterize or dcfg.get("direct_rasterize", False))

    scale_jitter = dcfg.get("scale_jitter")
    train_tf = MultiTaskTransform(
        target_hw=image_hw,
        is_train=True,
        hflip_prob=float(dcfg.get("hflip_prob", 0.5)),
        color_jitter_prob=float(dcfg.get("color_jitter_prob", 0.6)),
        scale_jitter=(tuple(scale_jitter) if scale_jitter is not None else None),
        night_aug_prob=float(dcfg.get("night_aug_prob", 0.0)),
        seed=seed,
    )
    val_tf = MultiTaskTransform(target_hw=image_hw, is_train=False)

    train_ds = BDD100KMultiTaskDataset(
        paths=paths,
        taxonomy=taxonomy,
        split="train",
        split_column="multitask_split",
        transform=train_tf,
        lane_thickness=int(dcfg["lane_thickness"]),
        bezier_steps=int(dcfg["bezier_steps"]),
        rasterize_hw=(image_hw if direct_rasterize else None),
        limit=args.limit_train,
    )
    val_ds = BDD100KMultiTaskDataset(
        paths=paths,
        taxonomy=taxonomy,
        split="val",
        split_column="multitask_split",
        transform=val_tf,
        lane_thickness=int(dcfg["lane_thickness"]),
        bezier_steps=int(dcfg["bezier_steps"]),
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
    train_loader_kw = {
        "num_workers": workers,
        "pin_memory": pin,
        "persistent_workers": (workers > 0),
        "collate_fn": multitask_collate_fn,
    }
    val_loader_kw = {
        "num_workers": val_workers,
        "pin_memory": pin,
        "persistent_workers": False,
        "collate_fn": multitask_collate_fn,
    }
    if workers > 0:
        train_loader_kw["prefetch_factor"] = prefetch_factor
    if val_workers > 0:
        val_loader_kw["prefetch_factor"] = val_prefetch_factor

    train_loader = DataLoader(train_ds, batch_sampler=sampler, **train_loader_kw)
    val_loader = DataLoader(val_ds, batch_size=val_batch_size, shuffle=False, **val_loader_kw)

    model = build_model(cfg, taxonomy).to(device)
    criterion = MultiTaskLoss(cfg, taxonomy).to(device)

    if args.run_dir is not None:
        run_dir = args.run_dir
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = paths.runs_dir / f"stage1_{cfg['model']['backbone']}_{stamp}"

    print(
        f"Training {cfg['model']['backbone']} on {hw_profile.device_name} ({device}) | "
        f"ram={hw_profile.system_ram_gb:.1f}GB bs={batch_size} val_bs={val_batch_size} "
        f"seg/b={seg_per_batch} lr={cfg['training']['lr']:.2e} "
        f"prec={cfg['training'].get('precision', 'fp16')} cl={channels_last} "
        f"compile={compile_model} w={workers} val_w={val_workers} | "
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
        precision=cfg["training"].get("precision"),
        channels_last=channels_last,
        compile_model=compile_model,
        show_progress=not args.no_progress,
    )
    print(f"Done. Best composite score: {summary['best_score'] * 100:.2f}%")


if __name__ == "__main__":
    main()

"""AMP multi-task training loop, optimizer/scheduler builders, and resumable fit()."""
from __future__ import annotations

import json
import math
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

from bdd100k_perception.config import TaxonomyConfig
from bdd100k_perception.engine.checkpoint import load_checkpoint, save_checkpoint
from bdd100k_perception.eval.evaluator import evaluate_multitask, sanitize_metrics_for_json


def _resolve_train_precision(
    precision: str | None,
    use_amp: bool,
    device: torch.device,
) -> tuple[str, torch.dtype, bool]:
    """Resolve effective autocast precision (``bf16``, ``fp16``, or ``fp32``)."""
    if device.type != "cuda" or not use_amp:
        return "fp32", torch.float32, False
    mode = (precision or "fp16").lower()
    if mode == "fp32":
        return "fp32", torch.float32, False
    if mode == "bf16":
        if getattr(torch.cuda, "is_bf16_supported", lambda: False)():
            return "bf16", torch.bfloat16, True
        print("Warning: CUDA bf16 not supported on this GPU; falling back to fp16.")
        return "fp16", torch.float16, True
    if mode == "fp16":
        return "fp16", torch.float16, True
    raise ValueError(f"Unsupported training precision {precision!r}")


def build_optimizer(
    model: nn.Module,
    criterion: nn.Module,
    cfg: dict,
) -> torch.optim.AdamW:
    """Build AdamW with differential backbone/head LRs and zero decay on Kendall log_vars."""
    tcfg = cfg["training"]
    base_lr = float(tcfg["lr"])
    bb_mult = float(tcfg.get("backbone_lr_multiplier", 0.2))
    wd = float(tcfg.get("weight_decay", 0.01))

    bb_params, head_params = model.named_parameters_grouped()
    param_groups = [
        {"params": bb_params, "lr": base_lr * bb_mult, "weight_decay": wd, "name": "backbone"},
        {"params": head_params, "lr": base_lr, "weight_decay": wd, "name": "heads"},
    ]
    loss_params = [p for p in criterion.parameters() if p.requires_grad]
    if loss_params:
        param_groups.append(
            {"params": loss_params, "lr": base_lr, "weight_decay": 0.0, "name": "loss_weights"}
        )

    return torch.optim.AdamW(param_groups)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: dict,
    total_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by clamped cosine decay."""
    tcfg = cfg["training"]
    total_steps = max(1, int(total_steps))
    warmup_ratio = float(tcfg.get("warmup_ratio", 0.05))
    min_lr_ratio = float(tcfg.get("min_lr_ratio", 0.01))
    warmup_steps = min(total_steps, max(1, int(round(total_steps * warmup_ratio))))

    def lr_lambda(step: int) -> float:
        s = min(max(int(step), 0), total_steps)
        if s < warmup_steps:
            return float(s + 1) / float(warmup_steps)
        if total_steps == warmup_steps:
            return min_lr_ratio
        progress = float(s - warmup_steps) / float(total_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(
    model: nn.Module,
    criterion: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
    *,
    grad_clip: float = 5.0,
    epoch: int = 1,
    max_steps: int | None = None,
    log_interval: int = 50,
    precision: str | None = None,
    channels_last: bool = False,
    show_progress: bool = False,
) -> dict:
    """Run one training epoch with bf16/fp16 autocast and sync-free metric accumulation."""
    model.train()
    criterion.train()

    if precision is not None:
        _, amp_dtype, amp_enabled = _resolve_train_precision(
            precision, use_amp=(precision != "fp32"), device=device
        )
    else:
        amp_enabled = bool(scaler is not None and device.type == "cuda")
        amp_dtype = torch.float16 if amp_enabled else torch.float32

    use_cl = bool(channels_last and device.type == "cuda")
    all_params = [p for p in model.parameters() if p.requires_grad] + [
        p for p in criterion.parameters() if p.requires_grad
    ]

    total_sum_t = torch.zeros((), device=device, dtype=torch.float32)
    task_sums_t = {
        k: torch.zeros((), device=device, dtype=torch.float32)
        for k in ("det", "drivable", "lane", "seg")
    }
    task_counts = {"det": 0, "drivable": 0, "lane": 0, "seg": 0}
    steps_run = 0
    last_log_vars: dict[str, float] = {}

    try:
        total_batches = len(loader)
        if max_steps is not None:
            total_batches = min(total_batches, max_steps)
    except TypeError:
        total_batches = max_steps

    iter_loader = (
        tqdm(loader, total=total_batches, desc=f"Epoch {epoch:02d}", leave=False)
        if (show_progress and tqdm is not None)
        else loader
    )

    for step_idx, batch in enumerate(iter_loader):
        if max_steps is not None and step_idx >= max_steps:
            break

        if use_cl:
            images = batch["image"].to(device, memory_format=torch.channels_last, non_blocking=True)
        else:
            images = batch["image"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            outputs = model(images)
            loss_dict = criterion(outputs, batch)
            loss = loss_dict["total"]

        if scaler is not None:
            scale_before = scaler.get_scale()
            scaler.scale(loss).backward()
            if grad_clip and grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(all_params, grad_clip)
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                scheduler.step()
        else:
            loss.backward()
            if grad_clip and grad_clip > 0:
                nn.utils.clip_grad_norm_(all_params, grad_clip)
            optimizer.step()
            scheduler.step()

        steps_run += 1
        total_sum_t.add_(loss.detach().float())
        for task in task_sums_t:
            if loss_dict["active"][task]:
                task_sums_t[task].add_(loss_dict[task].detach().float())
                task_counts[task] += 1
        last_log_vars = loss_dict.get("log_vars", {})

        if log_interval > 0 and (steps_run % log_interval == 0):
            avg_tot = float(total_sum_t.item()) / steps_run
            print(
                f"  [Epoch {epoch:02d} step {steps_run:04d}] "
                f"total={avg_tot:.4f} "
                f"det={loss_dict['det'].item():.3f} "
                f"drv={loss_dict['drivable'].item():.3f} "
                f"lane={loss_dict['lane'].item():.3f} "
                f"seg={loss_dict['seg'].item():.3f}"
            )

    if steps_run == 0:
        raise RuntimeError("Training loader yielded 0 batches.")

    total_sum = float(total_sum_t.item())
    return {
        "loss_total": total_sum / steps_run,
        "loss_det": (
            float(task_sums_t["det"].item()) / task_counts["det"]
            if task_counts["det"]
            else float("nan")
        ),
        "loss_drivable": (
            float(task_sums_t["drivable"].item()) / task_counts["drivable"]
            if task_counts["drivable"]
            else float("nan")
        ),
        "loss_lane": (
            float(task_sums_t["lane"].item()) / task_counts["lane"]
            if task_counts["lane"]
            else float("nan")
        ),
        "loss_seg": (
            float(task_sums_t["seg"].item()) / task_counts["seg"]
            if task_counts["seg"]
            else float("nan")
        ),
        "steps": steps_run,
        "lr_backbone": float(optimizer.param_groups[0]["lr"]),
        "lr_heads": float(optimizer.param_groups[1]["lr"]),
        "log_vars": last_log_vars,
    }


def _mirror_artifacts(src_dir: Path, mirror_dir: Path, copy_best: bool) -> None:
    mirror_weights = mirror_dir / "weights"
    mirror_weights.mkdir(parents=True, exist_ok=True)
    for rel in ("weights/last.pt", "history.jsonl", "effective_config.json"):
        src = src_dir / rel
        if src.is_file():
            dst = mirror_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    if copy_best and (src_dir / "weights/best.pt").is_file():
        shutil.copy2(src_dir / "weights/best.pt", mirror_weights / "best.pt")


def fit(
    model: nn.Module,
    criterion: nn.Module,
    train_loader,
    val_loader,
    taxonomy: TaxonomyConfig,
    cfg: dict,
    run_dir: Path,
    device: torch.device,
    *,
    resume_path: Path | None = None,
    mirror_dir: Path | None = None,
    max_steps_per_epoch: int | None = None,
    max_val_batches: int | None = None,
    native_val: bool = True,
    log_interval: int = 50,
    precision: str | None = None,
    channels_last: bool | None = None,
    compile_model: bool = False,
    show_progress: bool = False,
) -> dict:
    """Full multi-task training and validation loop with resume and best checkpointing."""
    run_dir = Path(run_dir).resolve()
    weights_dir = run_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    tcfg = cfg["training"]
    num_epochs = int(tcfg["epochs"])
    grad_clip = float(tcfg.get("grad_clip", 5.0))
    use_amp_cfg = bool(tcfg.get("amp", True))
    req_precision = precision or tcfg.get("precision", "fp16" if use_amp_cfg else "fp32")
    eff_precision, _, amp_enabled = _resolve_train_precision(
        req_precision, use_amp=use_amp_cfg, device=device
    )

    eff_channels_last = (
        bool(channels_last)
        if channels_last is not None
        else bool(tcfg.get("channels_last", False))
    ) and (device.type == "cuda")
    if eff_channels_last:
        model = model.to(memory_format=torch.channels_last)

    steps_per_epoch = (
        min(len(train_loader), max_steps_per_epoch)
        if max_steps_per_epoch is not None
        else len(train_loader)
    )
    total_steps = max(1, num_epochs * max(1, steps_per_epoch))

    optimizer = build_optimizer(model, criterion, cfg)
    scheduler = build_scheduler(optimizer, cfg, total_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda") if (eff_precision == "fp16" and amp_enabled) else None

    effective_cfg = {
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "amp": amp_enabled,
        "precision": eff_precision,
        "channels_last": eff_channels_last,
        "compile_model": bool(compile_model and device.type == "cuda"),
        "total_steps": total_steps,
        "config": cfg,
    }
    (run_dir / "effective_config.json").write_text(
        json.dumps(effective_cfg, indent=2), encoding="utf-8"
    )

    start_epoch = 1
    global_step = 0
    best_score = -1.0

    if resume_path is not None and Path(resume_path).is_file():
        ckpt_meta = load_checkpoint(
            Path(resume_path),
            model,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            map_location=device,
        )
        start_epoch = ckpt_meta["epoch"] + 1
        global_step = ckpt_meta["global_step"]
        best_score = ckpt_meta["best_score"]
        ckpt_bs = ckpt_meta["config"].get("sampling", {}).get("batch_size")
        cur_bs = cfg.get("sampling", {}).get("batch_size")
        if ckpt_bs is not None and cur_bs is not None and ckpt_bs != cur_bs:
            print(
                f"Warning: resumed batch_size={cur_bs} differs from checkpoint batch_size={ckpt_bs}; "
                "scheduler state retains checkpoint step schedule."
            )
        print(
            f"Resumed from {resume_path} at epoch {start_epoch} "
            f"(global_step={global_step}, best_score={best_score:.4f})"
        )

    if compile_model and device.type == "cuda" and hasattr(torch, "compile"):
        try:
            model = torch.compile(model)
            print("Enabled torch.compile(model) for training & evaluation.")
        except Exception as exc:  # pragma: no cover
            print(f"Warning: torch.compile failed ({exc}); continuing in eager mode.")

    history: list[dict] = []
    history_path = run_dir / "history.jsonl"

    for epoch in range(start_epoch, num_epochs + 1):
        t_ep = time.perf_counter()
        batch_sampler = getattr(train_loader, "batch_sampler", None)
        if batch_sampler is not None and hasattr(batch_sampler, "set_epoch"):
            batch_sampler.set_epoch(epoch)

        train_metrics = train_one_epoch(
            model,
            criterion,
            train_loader,
            optimizer,
            scheduler,
            scaler,
            device,
            grad_clip=grad_clip,
            epoch=epoch,
            max_steps=max_steps_per_epoch,
            log_interval=log_interval,
            precision=eff_precision,
            channels_last=eff_channels_last,
            show_progress=show_progress,
        )
        global_step += train_metrics["steps"]

        val_metrics = evaluate_multitask(
            model,
            val_loader,
            taxonomy,
            device,
            native_resolution=native_val,
            max_batches=max_val_batches,
            use_amp=amp_enabled,
            precision=eff_precision,
            channels_last=eff_channels_last,
            show_progress=show_progress,
        )

        score = float(val_metrics["composite_score"])
        is_best = score > best_score
        if is_best:
            best_score = score
            save_checkpoint(
                weights_dir / "best.pt",
                epoch=epoch,
                global_step=global_step,
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                best_score=best_score,
                cfg=cfg,
            )

        save_checkpoint(
            weights_dir / "last.pt",
            epoch=epoch,
            global_step=global_step,
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            best_score=best_score,
            cfg=cfg,
        )

        record = sanitize_metrics_for_json(
            {
                "epoch": epoch,
                "global_step": global_step,
                "elapsed_sec": round(time.perf_counter() - t_ep, 2),
                "is_best": is_best,
                "train": train_metrics,
                "val": {
                    "composite_score": val_metrics["composite_score"],
                    "seg_miou": val_metrics["seg"]["miou"],
                    "drivable_miou": val_metrics["drivable"]["miou"],
                    "lane_fg_miou": val_metrics["lane"]["fg_miou"],
                    "det_map50": val_metrics["det"]["map50"],
                    "det_map75": val_metrics["det"]["map75"],
                    "tl_color_acc": val_metrics["det"]["tl_color_acc"],
                },
            }
        )
        history.append(record)
        with history_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        if mirror_dir is not None:
            _mirror_artifacts(run_dir, Path(mirror_dir).resolve(), copy_best=is_best)

        print(
            f"Epoch {epoch:02d}/{num_epochs:02d} ({record['elapsed_sec']:.1f}s) | "
            f"loss={train_metrics['loss_total']:.4f} | "
            f"comp={score*100:.2f}% | "
            f"seg={val_metrics['seg']['miou']*100:.2f}% "
            f"drv={val_metrics['drivable']['miou']*100:.2f}% "
            f"lane={val_metrics['lane']['fg_miou']*100:.2f}% "
            f"mAP50={val_metrics['det']['map50']*100:.2f}%"
            f"{' [BEST]' if is_best else ''}"
        )

    return {
        "best_score": best_score,
        "run_dir": str(run_dir),
        "history": history,
    }

"""Atomic full-state checkpoint saving and loading for resumable training."""
from __future__ import annotations

from pathlib import Path

import torch


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Unwrap ``torch.compile`` modules so checkpoint keys stay backend-agnostic."""
    return getattr(model, "_orig_mod", model)


def save_checkpoint(
    path: Path,
    *,
    epoch: int,
    global_step: int,
    model: torch.nn.Module,
    criterion: torch.nn.Module | None,
    optimizer: torch.optim.Optimizer | None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    scaler: torch.amp.GradScaler | None,
    best_score: float,
    cfg: dict,
) -> None:
    """Atomically save full training/model state via temp file + rename."""
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    raw_model = _unwrap_model(model)

    payload = {
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_score": float(best_score),
        "config": cfg,
        "model_state": raw_model.state_dict(),
        "criterion_state": criterion.state_dict() if criterion is not None else None,
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state": scaler.state_dict() if scaler is not None else None,
    }
    torch.save(payload, tmp)
    tmp.replace(target)


def load_checkpoint(
    path: Path,
    model: torch.nn.Module,
    *,
    criterion: torch.nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    scaler: torch.amp.GradScaler | None = None,
    map_location: str | torch.device = "cpu",
) -> dict:
    """Restore model and optional criterion/optimizer/scheduler/scaler states."""
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
    _unwrap_model(model).load_state_dict(ckpt["model_state"], strict=True)

    if criterion is not None and ckpt.get("criterion_state") is not None:
        criterion.load_state_dict(ckpt["criterion_state"], strict=True)
    if optimizer is not None and ckpt.get("optimizer_state") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    if scheduler is not None and ckpt.get("scheduler_state") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state"])
    if scaler is not None and ckpt.get("scaler_state") is not None:
        scaler.load_state_dict(ckpt["scaler_state"])

    return {
        "epoch": int(ckpt.get("epoch", 0)),
        "global_step": int(ckpt.get("global_step", 0)),
        "best_score": float(ckpt.get("best_score", -1.0)),
        "config": ckpt.get("config", {}),
    }

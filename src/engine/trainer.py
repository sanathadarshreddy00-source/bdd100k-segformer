"""Training engine for BDD100K SegFormer.

Public API:
    build_loss(cfg, class_weights, device)  → loss function
    build_optimizer(model, cfg)             → AdamW with differential LR
    build_scheduler(optimizer, cfg, ...)    → poly / cosine / onecycle
    train_one_epoch(...)                    → dict(loss, miou, pixel_acc)
    validate(...)                           → dict(loss, miou, pixel_acc, iou_per_class)
"""
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from tqdm import tqdm

from src.utils.metrics import compute_miou, compute_pixel_accuracy


# ─────────────────────────────────────────────
# Loss builder
# ─────────────────────────────────────────────

def build_loss(cfg: dict, class_weights=None, device="cuda"):
    """Build loss function from the 'loss' section of experiment_config.yaml.

    Args:
        cfg:           loss section dict (keys: name, use_class_weights)
        class_weights: optional float tensor of shape [num_classes]
        device:        torch device string

    Returns:
        callable nn.Module loss
    """
    ignore_index = 255
    weights = (
        class_weights.to(device)
        if cfg.get("use_class_weights") and class_weights is not None
        else None
    )

    name = cfg["name"]

    if name == "cross_entropy":
        return nn.CrossEntropyLoss(weight=weights, ignore_index=ignore_index)

    elif name == "dicefocal":
        from src.engine.losses import DiceFocalLoss
        return DiceFocalLoss(num_classes=19, ignore_index=ignore_index, class_weights=weights)

    else:
        raise ValueError(f"Unknown loss function: '{name}'. Choose 'cross_entropy' or 'dicefocal'.")


# ─────────────────────────────────────────────
# Optimizer builder
# ─────────────────────────────────────────────

def build_optimizer(model, cfg: dict):
    """AdamW with differential LR: slower for pretrained backbone, faster for decoder.

    If the model exposes named_parameters_grouped() (all registry wrappers do),
    the split is delegated to the model.  Otherwise all parameters use base_lr.

    backbone_lr = base_lr * backbone_lr_multiplier  (default 0.1)
    decoder_lr  = base_lr
    """
    base_lr      = cfg["optimizer"]["lr"]
    multiplier   = cfg["optimizer"].get("backbone_lr_multiplier", 0.1)
    weight_decay = cfg["optimizer"]["weight_decay"]

    if hasattr(model, "named_parameters_grouped"):
        backbone_params, decoder_params = model.named_parameters_grouped()
        param_groups = [
            {"params": backbone_params, "lr": base_lr * multiplier},
            {"params": decoder_params,  "lr": base_lr},
        ]
    else:
        # Fallback: all trainable parameters at base_lr
        param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": base_lr}]

    return torch.optim.AdamW(param_groups, weight_decay=weight_decay)


# ─────────────────────────────────────────────
# Scheduler builder
# ─────────────────────────────────────────────

def build_scheduler(optimizer, cfg: dict, num_epochs: int, steps_per_epoch: int):
    """Build LR scheduler.

    Supported (scheduler.name in experiment_config.yaml):
        poly     — polynomial decay (community standard for segmentation)
        cosine   — cosine annealing
        onecycle — OneCycleLR
    """
    name        = cfg["scheduler"]["name"]
    total_steps = num_epochs * steps_per_epoch
    min_lr      = cfg["scheduler"].get("min_lr", 1e-6)
    base_lr     = cfg["optimizer"]["lr"]

    if name == "poly":
        power = cfg["scheduler"].get("power", 0.9)
        def poly_lambda(step):
            factor = (1 - step / total_steps) ** power
            return max(factor, min_lr / base_lr)
        return torch.optim.lr_scheduler.LambdaLR(optimizer, poly_lambda)

    elif name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps, eta_min=min_lr
        )

    elif name == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=base_lr, total_steps=total_steps
        )

    else:
        raise ValueError(f"Unknown scheduler: '{name}'. Choose 'poly', 'cosine', or 'onecycle'.")


# ─────────────────────────────────────────────
# Train one epoch
# ─────────────────────────────────────────────

def train_one_epoch(
    model,
    loader,
    optimizer,
    scheduler,
    loss_fn,
    scaler,
    device: str,
    num_classes: int,
    grad_clip: float,
    epoch: int,
) -> dict:
    """Run one training epoch.

    Returns:
        dict with keys: loss, miou, pixel_acc
    """
    model.train()
    total_loss      = 0.0
    all_preds_list  = []
    all_target_list = []

    pbar = tqdm(loader, desc=f"Epoch {epoch:03d} [train]", leave=False)
    for batch in pbar:
        images = batch["image"].to(device)
        masks  = batch["mask"].to(device)

        optimizer.zero_grad()

        device_type = device.split(":")[0]
        with autocast(device_type, enabled=(scaler is not None)):
            logits = model(images)
            loss   = loss_fn(logits, masks)

        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        scheduler.step()

        total_loss += loss.item()
        all_preds_list.append(logits.argmax(dim=1).detach().cpu())
        all_target_list.append(masks.detach().cpu())
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    all_preds   = torch.cat(all_preds_list)
    all_targets = torch.cat(all_target_list)
    miou, _     = compute_miou(all_preds, all_targets, num_classes)
    pixel_acc   = compute_pixel_accuracy(all_preds, all_targets)

    return {
        "loss":      total_loss / len(loader),
        "miou":      miou,
        "pixel_acc": pixel_acc,
    }


# ─────────────────────────────────────────────
# Validation
# ─────────────────────────────────────────────

@torch.no_grad()
def validate(model, loader, loss_fn, device: str, num_classes: int) -> dict:
    """Run one validation pass.

    Returns:
        dict with keys: loss, miou, pixel_acc, iou_per_class
    """
    model.eval()
    total_loss      = 0.0
    all_preds_list  = []
    all_target_list = []

    for batch in tqdm(loader, desc="Val", leave=False):
        images = batch["image"].to(device)
        masks  = batch["mask"].to(device)

        logits     = model(images)
        total_loss += loss_fn(logits, masks).item()

        all_preds_list.append(logits.argmax(dim=1).cpu())
        all_target_list.append(masks.cpu())

    all_preds   = torch.cat(all_preds_list)
    all_targets = torch.cat(all_target_list)
    miou, iou_per_class = compute_miou(all_preds, all_targets, num_classes)
    pixel_acc           = compute_pixel_accuracy(all_preds, all_targets)

    return {
        "loss":          total_loss / len(loader),
        "miou":          miou,
        "pixel_acc":     pixel_acc,
        "iou_per_class": iou_per_class,
    }

"""Vectorized, sync-free segmentation losses for semantic, drivable, and lane tasks."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _masked_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = 255,
) -> torch.Tensor:
    """NaN-safe masked cross-entropy without GPU-CPU syncs."""
    if targets.dtype != torch.long:
        targets = targets.long()
    valid = (targets != ignore_index) & (targets >= 0) & (targets < logits.shape[1])
    safe_targets = torch.where(valid, targets, torch.zeros_like(targets))
    ce = F.cross_entropy(logits, safe_targets, reduction="none")
    valid_f = valid.float()
    return (ce * valid_f).sum() / valid_f.sum().clamp(min=1.0)


class SoftDiceLoss(nn.Module):
    """Vectorized soft Dice loss averaged over classes present in ``targets``."""

    def __init__(
        self,
        num_classes: int,
        ignore_index: int = 255,
        include_background: bool = True,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.include_background = bool(include_background)
        self.smooth = float(smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.dtype != torch.long:
            targets = targets.long()
        probs = F.softmax(logits.float(), dim=1)
        valid = (targets != self.ignore_index) & (targets >= 0) & (targets < self.num_classes)
        safe_targets = torch.where(valid, targets, torch.zeros_like(targets))

        gt_onehot = (
            F.one_hot(safe_targets, num_classes=self.num_classes)
            .permute(0, 3, 1, 2)
            .float()
        )
        valid_f = valid.unsqueeze(1).float()
        probs = probs * valid_f
        gt_onehot = gt_onehot * valid_f

        dims = (0, 2, 3)
        intersection = (probs * gt_onehot).sum(dim=dims)
        p_sum = probs.sum(dim=dims)
        g_sum = gt_onehot.sum(dim=dims)

        present = g_sum > 0
        if not self.include_background:
            present = present.clone()
            present[0] = False

        dice_per_cls = 1.0 - (2.0 * intersection + self.smooth) / (p_sum + g_sum + self.smooth)
        present_f = present.float()
        return (dice_per_cls * present_f).sum() / present_f.sum().clamp(min=1.0)


class MultiClassFocalLoss(nn.Module):
    """Multi-class focal loss computed directly from ``log_softmax`` (true ``pt``)."""

    def __init__(
        self,
        gamma: float = 2.0,
        ignore_index: int = 255,
    ) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.ignore_index = int(ignore_index)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.dtype != torch.long:
            targets = targets.long()
        num_classes = logits.shape[1]
        valid = (targets != self.ignore_index) & (targets >= 0) & (targets < num_classes)
        safe_targets = torch.where(valid, targets, torch.zeros_like(targets))

        log_probs = F.log_softmax(logits.float(), dim=1)
        log_pt = log_probs.gather(1, safe_targets.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        focal = ((1.0 - pt).clamp(min=0.0) ** self.gamma) * (-log_pt)

        valid_f = valid.float()
        return (focal * valid_f).sum() / valid_f.sum().clamp(min=1.0)


class SegLoss(nn.Module):
    """19-class semantic segmentation loss (CE + soft Dice)."""

    def __init__(
        self,
        num_classes: int = 19,
        ignore_index: int = 255,
        dice_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.ignore_index = int(ignore_index)
        self.dice_weight = float(dice_weight)
        self.dice = SoftDiceLoss(
            num_classes=num_classes,
            ignore_index=ignore_index,
            include_background=True,
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = _masked_cross_entropy(logits, targets, ignore_index=self.ignore_index)
        return ce + self.dice_weight * self.dice(logits, targets)


class DrivableLoss(nn.Module):
    """3-class drivable-area loss (CE + soft Dice)."""

    def __init__(self, num_classes: int = 3, dice_weight: float = 0.5) -> None:
        super().__init__()
        self.dice_weight = float(dice_weight)
        self.dice = SoftDiceLoss(
            num_classes=num_classes,
            ignore_index=255,
            include_background=True,
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = _masked_cross_entropy(logits, targets, ignore_index=255)
        return ce + self.dice_weight * self.dice(logits, targets)


class LaneLoss(nn.Module):
    """Imbalance-aware lane-marking loss (Focal + foreground-only soft Dice)."""

    def __init__(
        self,
        num_classes: int = 4,
        gamma: float = 2.0,
        dice_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.dice_weight = float(dice_weight)
        self.focal = MultiClassFocalLoss(gamma=gamma, ignore_index=255)
        self.dice = SoftDiceLoss(
            num_classes=num_classes,
            ignore_index=255,
            include_background=False,
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.focal(logits, targets) + self.dice_weight * self.dice(logits, targets)

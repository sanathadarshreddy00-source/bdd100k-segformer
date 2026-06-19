"""DiceFocal loss for semantic segmentation.

Provides three classes:
  DiceLoss     — soft Dice per class, handles class imbalance
  FocalLoss    — focal cross-entropy, suppresses easy pixels
  DiceFocalLoss — combined (lambda * Dice + (1-lambda) * Focal)

Usage (from experiment_config.yaml):
    loss.name: "dicefocal"
    loss.use_class_weights: true
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Soft Dice Loss per class, averaged over classes present in the batch."""

    def __init__(self, num_classes: int, ignore_index: int = 255, smooth: float = 1.0):
        super().__init__()
        self.num_classes   = num_classes
        self.ignore_index  = ignore_index
        self.smooth        = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:  [B, C, H, W] raw logits
            targets: [B, H, W]    long class IDs
        """
        probs = logits.softmax(dim=1)
        valid = (targets != self.ignore_index).float()

        dice_losses = []
        for cls in range(self.num_classes):
            p = probs[:, cls] * valid                    # predicted prob for class
            g = (targets == cls).float() * valid         # ground truth for class

            intersection = (p * g).sum()
            denom        = p.sum() + g.sum()

            if denom.item() == 0:
                continue  # class absent in this batch — skip

            dice_losses.append(1 - (2 * intersection + self.smooth) / (denom + self.smooth))

        if not dice_losses:
            return logits.sum() * 0.0

        return torch.stack(dice_losses).mean()


class FocalLoss(nn.Module):
    """Focal Loss for semantic segmentation.

    Down-weights easy (high-confidence) pixels so the model focuses on
    hard / rare class pixels.
    """

    def __init__(self, gamma: float = 2.0, ignore_index: int = 255, class_weights=None):
        super().__init__()
        self.gamma         = gamma
        self.ignore_index  = ignore_index
        self.class_weights = class_weights

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(
            logits,
            targets,
            weight=self.class_weights,
            ignore_index=self.ignore_index,
            reduction="none",
        )
        pt          = torch.exp(-ce_loss)
        focal_loss  = ((1 - pt) ** self.gamma) * ce_loss
        valid       = targets != self.ignore_index
        return focal_loss[valid].mean()


class DiceFocalLoss(nn.Module):
    """Combined Dice + Focal loss.

    L = lam * Dice + (1 - lam) * Focal

    Default lam=0.5 gives equal weight to both terms.
    """

    def __init__(
        self,
        num_classes:   int,
        ignore_index:  int   = 255,
        class_weights        = None,
        lam:           float = 0.5,
    ):
        super().__init__()
        self.dice  = DiceLoss(num_classes, ignore_index)
        self.focal = FocalLoss(ignore_index=ignore_index, class_weights=class_weights)
        self.lam   = lam

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.lam * self.dice(logits, targets) + (1 - self.lam) * self.focal(logits, targets)

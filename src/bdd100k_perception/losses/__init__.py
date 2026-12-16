"""Multi-task loss functions for BDD100K perception."""

from bdd100k_perception.losses.detection import FCOSDetectionLoss, assign_fcos_targets, ciou_loss
from bdd100k_perception.losses.multitask import MultiTaskLoss
from bdd100k_perception.losses.segmentation import (
    DrivableLoss,
    LaneLoss,
    MultiClassFocalLoss,
    SegLoss,
    SoftDiceLoss,
)

__all__ = [
    "DrivableLoss",
    "FCOSDetectionLoss",
    "LaneLoss",
    "MultiClassFocalLoss",
    "MultiTaskLoss",
    "SegLoss",
    "SoftDiceLoss",
    "assign_fcos_targets",
    "ciou_loss",
]

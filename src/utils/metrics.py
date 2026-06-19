"""Segmentation metrics: mIoU, pixel accuracy, per-class IoU."""
import numpy as np
import torch


def compute_iou_per_class(preds, targets, num_classes, ignore_index=255):
    """Compute per-class IoU over a batch.

    Args:
        preds:       [B, H, W] long tensor of predicted class IDs
        targets:     [B, H, W] long tensor of ground truth class IDs
        num_classes: number of valid classes (19 for BDD100K)
        ignore_index: pixel value to ignore (255 = void)

    Returns:
        numpy array of shape [num_classes], NaN where class is absent in batch
    """
    iou_list = []
    valid = targets != ignore_index

    for cls in range(num_classes):
        pred_cls = (preds == cls) & valid
        gt_cls   = (targets == cls) & valid

        intersection = (pred_cls & gt_cls).sum().item()
        union        = (pred_cls | gt_cls).sum().item()

        iou_list.append(float("nan") if union == 0 else intersection / union)

    return np.array(iou_list)


def compute_miou(preds, targets, num_classes, ignore_index=255):
    """Compute mean IoU, ignoring absent classes.

    Returns:
        miou:          scalar float
        iou_per_class: numpy array [num_classes]
    """
    iou_per_class = compute_iou_per_class(preds, targets, num_classes, ignore_index)
    miou = float(np.nanmean(iou_per_class))
    return miou, iou_per_class


def compute_pixel_accuracy(preds, targets, ignore_index=255):
    """Compute pixel accuracy, ignoring void pixels.

    Returns:
        scalar float
    """
    valid   = targets != ignore_index
    correct = ((preds == targets) & valid).sum().item()
    total   = valid.sum().item()
    return 0.0 if total == 0 else correct / total

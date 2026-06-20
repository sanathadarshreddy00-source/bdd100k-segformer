"""Segmentation metrics: mIoU, pixel accuracy, per-class IoU."""
import numpy as np
import torch


def make_confusion_matrix(num_classes: int) -> torch.Tensor:
    """Return a zeroed [num_classes, num_classes] int64 confusion matrix."""
    return torch.zeros(num_classes, num_classes, dtype=torch.long)


def update_confusion_matrix(
    conf_mat: torch.Tensor,
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    ignore_index: int = 255,
) -> None:
    """Accumulate one batch into conf_mat in-place.

    Args:
        conf_mat: [num_classes, num_classes] long tensor (modified in-place)
        preds:    [N, H, W] or [B, H, W] long tensor of predicted class IDs
        targets:  same shape, ground truth class IDs
    """
    mask          = targets != ignore_index
    preds_flat    = preds[mask].long()
    targets_flat  = targets[mask].long()

    # discard out-of-range predictions (corrupt data safety)
    valid        = (preds_flat >= 0) & (preds_flat < num_classes)
    preds_flat   = preds_flat[valid]
    targets_flat = targets_flat[valid]

    indices = num_classes * targets_flat + preds_flat
    conf_mat += torch.bincount(indices, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def metrics_from_confusion_matrix(conf_mat: torch.Tensor, num_classes: int):
    """Compute mIoU, per-class IoU, and pixel accuracy from a confusion matrix.

    Returns:
        miou:          scalar float
        iou_per_class: numpy array [num_classes], NaN for absent classes
        pixel_acc:     scalar float
    """
    iou_per_class = np.full(num_classes, np.nan, dtype=np.float64)
    for cls in range(num_classes):
        tp    = conf_mat[cls, cls].item()
        fn    = conf_mat[cls, :].sum().item() - tp
        fp    = conf_mat[:, cls].sum().item() - tp
        union = tp + fn + fp
        if union > 0:
            iou_per_class[cls] = tp / union

    miou      = float(np.nanmean(iou_per_class))
    total_px  = conf_mat.sum().item()
    pixel_acc = conf_mat.diagonal().sum().item() / total_px if total_px > 0 else 0.0
    return miou, iou_per_class, pixel_acc


# ── Legacy helpers (kept for evaluate.py / visualize scripts) ─────────────────

def compute_iou_per_class(preds, targets, num_classes, ignore_index=255):
    iou_list = []
    valid = targets != ignore_index
    for cls in range(num_classes):
        pred_cls     = (preds == cls) & valid
        gt_cls       = (targets == cls) & valid
        intersection = (pred_cls & gt_cls).sum().item()
        union        = (pred_cls | gt_cls).sum().item()
        iou_list.append(float("nan") if union == 0 else intersection / union)
    return np.array(iou_list)


def compute_miou(preds, targets, num_classes, ignore_index=255):
    iou_per_class = compute_iou_per_class(preds, targets, num_classes, ignore_index)
    return float(np.nanmean(iou_per_class)), iou_per_class


def compute_pixel_accuracy(preds, targets, ignore_index=255):
    valid   = targets != ignore_index
    correct = ((preds == targets) & valid).sum().item()
    total   = valid.sum().item()
    return 0.0 if total == 0 else correct / total

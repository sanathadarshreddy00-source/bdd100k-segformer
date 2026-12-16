"""Vectorized NumPy confusion-matrix metrics for semantic and drivable segmentation."""
from __future__ import annotations

import numpy as np


def _to_numpy_int64(arr) -> np.ndarray:
    """Convert NumPy arrays or tensor-like objects (`.detach().cpu().numpy()`) to int64."""
    if hasattr(arr, "detach"):
        arr = arr.detach()
    if hasattr(arr, "cpu"):
        arr = arr.cpu()
    if hasattr(arr, "numpy"):
        arr = arr.numpy()
    return np.asarray(arr, dtype=np.int64)


def make_confusion_matrix(num_classes: int) -> np.ndarray:
    """Allocate a zeroed ``[num_classes, num_classes]`` int64 confusion matrix."""
    if num_classes <= 0:
        raise ValueError(f"num_classes must be > 0, got {num_classes}")
    return np.zeros((num_classes, num_classes), dtype=np.int64)


def update_confusion_matrix(
    conf_mat: np.ndarray,
    preds,
    targets,
    num_classes: int,
    ignore_index: int = 255,
) -> None:
    """Accumulate one batch of predictions and targets into ``conf_mat`` in-place."""
    preds_np = _to_numpy_int64(preds)
    targets_np = _to_numpy_int64(targets)

    if preds_np.shape != targets_np.shape:
        raise ValueError(
            f"Shape mismatch: preds {preds_np.shape} vs targets {targets_np.shape}"
        )

    valid = (
        (targets_np != ignore_index)
        & (targets_np >= 0)
        & (targets_np < num_classes)
        & (preds_np >= 0)
        & (preds_np < num_classes)
    )
    if not np.any(valid):
        return

    t_flat = targets_np[valid]
    p_flat = preds_np[valid]
    indices = num_classes * t_flat + p_flat
    counts = np.bincount(indices, minlength=num_classes * num_classes)
    conf_mat += counts.reshape(num_classes, num_classes)


def metrics_from_confusion_matrix(conf_mat: np.ndarray) -> dict:
    """Compute mIoU, pixel accuracy, mean class accuracy, and per-class IoU."""
    cm = np.asarray(conf_mat, dtype=np.float64)
    tp = np.diag(cm)
    gt_sum = cm.sum(axis=1)
    pred_sum = cm.sum(axis=0)
    union = gt_sum + pred_sum - tp

    iou_per_class = np.full(cm.shape[0], np.nan, dtype=np.float64)
    valid_union = union > 0
    iou_per_class[valid_union] = tp[valid_union] / union[valid_union]

    acc_per_class = np.full(cm.shape[0], np.nan, dtype=np.float64)
    valid_gt = gt_sum > 0
    acc_per_class[valid_gt] = tp[valid_gt] / gt_sum[valid_gt]

    total_px = cm.sum()
    pixel_acc = float(tp.sum() / total_px) if total_px > 0 else 0.0
    miou = float(np.nanmean(iou_per_class)) if np.any(valid_union) else float("nan")
    mean_acc = float(np.nanmean(acc_per_class)) if np.any(valid_gt) else float("nan")

    return {
        "miou": miou,
        "pixel_acc": pixel_acc,
        "mean_acc": mean_acc,
        "iou_per_class": iou_per_class,
    }

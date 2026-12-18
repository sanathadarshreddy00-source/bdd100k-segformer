"""Pure-NumPy 2D object detection evaluation (mAP@0.50, mAP@0.75, TL color accuracy)."""
from __future__ import annotations

from typing import Sequence

import numpy as np


def _to_numpy(arr, dtype) -> np.ndarray:
    if hasattr(arr, "detach"):
        arr = arr.detach()
    if hasattr(arr, "is_floating_point") and arr.is_floating_point():
        arr = arr.float()
    if hasattr(arr, "cpu"):
        arr = arr.cpu()
    if hasattr(arr, "numpy"):
        arr = arr.numpy()
    return np.asarray(arr, dtype=dtype)


def box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU ``[M, N]`` between two ``xyxy`` box arrays."""
    a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)

    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute all-point monotonic precision-envelope AP (VOC2010+/COCO)."""
    if recalls.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], np.asarray(recalls, dtype=np.float64), [1.0]))
    mpre = np.concatenate(([0.0], np.asarray(precisions, dtype=np.float64), [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        if mpre[i - 1] < mpre[i]:
            mpre[i - 1] = mpre[i]
    idx = np.nonzero(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


class DetectionEvaluator:
    """Accumulates predictions & GT across images and computes mAP@50, mAP@75, and TL color accuracy."""

    def __init__(
        self,
        num_classes: int,
        class_names: Sequence[str],
        iou_thresholds: Sequence[float] = (0.5, 0.75),
        tl_class_id: int = 8,
    ) -> None:
        if len(class_names) != num_classes:
            raise ValueError("len(class_names) must match num_classes")
        self.num_classes = int(num_classes)
        self.class_names = tuple(class_names)
        self.iou_thresholds = tuple(float(t) for t in iou_thresholds)
        self.tl_class_id = int(tl_class_id)

        self._preds: list[dict[str, np.ndarray]] = []
        self._targets: list[dict[str, np.ndarray]] = []

    def update(self, preds: Sequence[dict], targets: Sequence[dict]) -> None:
        if len(preds) != len(targets):
            raise ValueError(f"Batch mismatch: {len(preds)} preds vs {len(targets)} targets")

        for pred, tgt in zip(preds, targets):
            self._preds.append(
                {
                    "boxes": _to_numpy(pred["boxes"], np.float64).reshape(-1, 4),
                    "scores": _to_numpy(pred["scores"], np.float64).reshape(-1),
                    "labels": _to_numpy(pred["labels"], np.int64).reshape(-1),
                    "tl_colors": _to_numpy(
                        pred.get("tl_colors", np.zeros((0,), dtype=np.int64)), np.int64
                    ).reshape(-1),
                }
            )
            self._targets.append(
                {
                    "boxes": _to_numpy(tgt["boxes"], np.float64).reshape(-1, 4),
                    "labels": _to_numpy(tgt["labels"], np.int64).reshape(-1),
                    "tl_colors": _to_numpy(
                        tgt.get("tl_colors", np.zeros((0,), dtype=np.int64)), np.int64
                    ).reshape(-1),
                }
            )

    def _eval_class_at_threshold(
        self, cls_id: int, iou_thresh: float, collect_tl: bool = False
    ) -> tuple[float, int, int, int]:
        gt_by_img: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        total_gt = 0
        pred_records: list[tuple[float, int, np.ndarray, int]] = []

        for img_idx, (pred, tgt) in enumerate(zip(self._preds, self._targets)):
            gt_mask = tgt["labels"] == cls_id
            if np.any(gt_mask):
                gt_boxes = tgt["boxes"][gt_mask]
                gt_tl = (
                    tgt["tl_colors"][gt_mask]
                    if tgt["tl_colors"].size == tgt["labels"].size
                    else np.zeros(gt_boxes.shape[0], dtype=np.int64)
                )
                gt_by_img[img_idx] = (
                    gt_boxes,
                    gt_tl,
                    np.zeros(gt_boxes.shape[0], dtype=bool),
                )
                total_gt += int(gt_boxes.shape[0])

            p_mask = pred["labels"] == cls_id
            if np.any(p_mask):
                p_boxes = pred["boxes"][p_mask]
                p_scores = pred["scores"][p_mask]
                p_tl = (
                    pred["tl_colors"][p_mask]
                    if pred["tl_colors"].size == pred["labels"].size
                    else np.zeros(p_boxes.shape[0], dtype=np.int64)
                )
                for box, score, tl_c in zip(p_boxes, p_scores, p_tl):
                    pred_records.append((float(score), img_idx, box, int(tl_c)))

        if total_gt == 0:
            return float("nan"), 0, 0, 0
        if not pred_records:
            return 0.0, total_gt, 0, 0

        pred_records.sort(key=lambda x: x[0], reverse=True)
        tp = np.zeros(len(pred_records), dtype=np.float64)
        fp = np.zeros(len(pred_records), dtype=np.float64)
        tl_matched = 0
        tl_correct = 0

        for idx, (_, img_idx, p_box, p_tl) in enumerate(pred_records):
            gt_entry = gt_by_img.get(img_idx)
            if gt_entry is None:
                fp[idx] = 1.0
                continue
            gt_boxes, gt_tl, used = gt_entry
            ious = box_iou_matrix(p_box[None, :], gt_boxes)[0]
            best_gt = int(np.argmax(ious))
            if ious[best_gt] >= iou_thresh and not used[best_gt]:
                used[best_gt] = True
                tp[idx] = 1.0
                if collect_tl:
                    tl_matched += 1
                    if p_tl == int(gt_tl[best_gt]):
                        tl_correct += 1
            else:
                fp[idx] = 1.0

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recalls = tp_cum / float(total_gt)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
        return compute_ap(recalls, precisions), total_gt, tl_matched, tl_correct

    def compute(self) -> dict:
        ap_by_thresh: dict[float, np.ndarray] = {}
        gt_counts = np.zeros(self.num_classes, dtype=np.int64)
        tl_matched_total = 0
        tl_correct_total = 0

        for thr in self.iou_thresholds:
            aps = np.full(self.num_classes, np.nan, dtype=np.float64)
            is_50 = abs(thr - 0.5) < 1e-6
            for cls_id in range(self.num_classes):
                collect_tl = is_50 and (cls_id == self.tl_class_id)
                ap, n_gt, tl_m, tl_c = self._eval_class_at_threshold(
                    cls_id, thr, collect_tl=collect_tl
                )
                aps[cls_id] = ap
                if is_50:
                    gt_counts[cls_id] = n_gt
                if collect_tl:
                    tl_matched_total = tl_m
                    tl_correct_total = tl_c
            ap_by_thresh[thr] = aps

        aps_50 = ap_by_thresh.get(0.5, next(iter(ap_by_thresh.values())))
        map50 = float(np.nanmean(aps_50)) if np.any(~np.isnan(aps_50)) else float("nan")
        if 0.75 in ap_by_thresh:
            aps_75 = ap_by_thresh[0.75]
            map75 = float(np.nanmean(aps_75)) if np.any(~np.isnan(aps_75)) else float("nan")
        else:
            map75 = float("nan")

        tl_acc = (
            float(tl_correct_total / tl_matched_total)
            if tl_matched_total > 0
            else float("nan")
        )

        return {
            "map50": map50,
            "map75": map75,
            "ap50_per_class": {
                name: float(aps_50[i]) for i, name in enumerate(self.class_names)
            },
            "gt_count_per_class": {
                name: int(gt_counts[i]) for i, name in enumerate(self.class_names)
            },
            "tl_color_acc": tl_acc,
            "tl_matched_count": int(tl_matched_total),
            "total_gt_boxes": int(sum(t["boxes"].shape[0] for t in self._targets)),
            "total_pred_boxes": int(sum(p["boxes"].shape[0] for p in self._preds)),
        }

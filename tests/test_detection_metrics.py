"""Unit tests for NumPy 2D detection mAP@50, mAP@75, and traffic-light color accuracy."""
from __future__ import annotations

import numpy as np

from bdd100k_perception.eval.detection_metrics import DetectionEvaluator, box_iou_matrix


def test_box_iou_matrix():
    a = np.array([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]])
    b = np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 0.0, 15.0, 10.0]])
    iou = box_iou_matrix(a, b)
    assert iou.shape == (2, 2)
    assert abs(iou[0, 0] - 1.0) < 1e-9
    # overlap 5x10=50, union 100+100-50=150 -> 1/3
    assert abs(iou[0, 1] - (1.0 / 3.0)) < 1e-9
    assert iou[1, 0] == 0.0


def test_detection_evaluator_perfect_and_tl_color():
    names = ["car", "traffic light"]
    ev = DetectionEvaluator(num_classes=2, class_names=names, tl_class_id=1)

    preds = [
        {
            "boxes": np.array([[10, 10, 50, 50], [60, 10, 80, 30]], dtype=np.float32),
            "scores": np.array([0.95, 0.9], dtype=np.float32),
            "labels": np.array([0, 1], dtype=np.int64),
            "tl_colors": np.array([0, 2], dtype=np.int64),
        }
    ]
    targets = [
        {
            "boxes": np.array([[10, 10, 50, 50], [60, 10, 80, 30]], dtype=np.float32),
            "labels": np.array([0, 1], dtype=np.int64),
            "tl_colors": np.array([0, 2], dtype=np.int64),
        }
    ]
    ev.update(preds, targets)
    res = ev.compute()
    assert abs(res["map50"] - 1.0) < 1e-9
    assert abs(res["map75"] - 1.0) < 1e-9
    assert abs(res["tl_color_acc"] - 1.0) < 1e-9
    assert res["tl_matched_count"] == 1


def test_detection_evaluator_ranked_ap_and_absent_class():
    names = ["car", "person", "train"]
    ev = DetectionEvaluator(num_classes=3, class_names=names, tl_class_id=2)

    # 2 GT cars across 2 images; preds sorted by score: [TP(0.9), FP(0.8), TP(0.7)]
    # recalls = [0.5, 0.5, 1.0], precisions = [1.0, 0.5, 2/3]
    # monotonic envelope = [1.0, 2/3, 2/3] -> AP = 0.5*1.0 + 0.5*(2/3) = 5/6
    preds = [
        {
            "boxes": np.array([[0, 0, 20, 20], [100, 100, 120, 120]], dtype=np.float32),
            "scores": np.array([0.9, 0.8], dtype=np.float32),
            "labels": np.array([0, 0], dtype=np.int64),
            "tl_colors": np.array([0, 0], dtype=np.int64),
        },
        {
            "boxes": np.array([[10, 10, 30, 30]], dtype=np.float32),
            "scores": np.array([0.7], dtype=np.float32),
            "labels": np.array([0], dtype=np.int64),
            "tl_colors": np.array([0], dtype=np.int64),
        },
    ]
    targets = [
        {
            "boxes": np.array([[0, 0, 20, 20], [40, 40, 60, 60]], dtype=np.float32),
            "labels": np.array([0, 1], dtype=np.int64),
            "tl_colors": np.array([0, 0], dtype=np.int64),
        },
        {
            "boxes": np.array([[10, 10, 30, 30]], dtype=np.float32),
            "labels": np.array([0], dtype=np.int64),
            "tl_colors": np.array([0], dtype=np.int64),
        },
    ]
    ev.update(preds, targets)
    res = ev.compute()

    assert abs(res["ap50_per_class"]["car"] - (5.0 / 6.0)) < 1e-6
    assert res["ap50_per_class"]["person"] == 0.0
    assert np.isnan(res["ap50_per_class"]["train"])
    assert abs(res["map50"] - (5.0 / 12.0)) < 1e-6
    assert np.isnan(res["tl_color_acc"])

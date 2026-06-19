"""Tests for segmentation metrics — no GPU required."""
import sys
from pathlib import Path

import numpy as np
import torch
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.metrics import compute_iou_per_class, compute_miou, compute_pixel_accuracy

NUM_CLASSES   = 19
IGNORE_INDEX  = 255


def test_perfect_prediction():
    """Perfect prediction → mIoU = 1.0, pixel_acc = 1.0."""
    targets = torch.randint(0, NUM_CLASSES, (2, 64, 64))
    preds   = targets.clone()

    miou, iou_pc = compute_miou(preds, targets, NUM_CLASSES, IGNORE_INDEX)
    acc          = compute_pixel_accuracy(preds, targets, IGNORE_INDEX)

    assert abs(miou - 1.0) < 1e-6, f"Expected mIoU=1.0, got {miou}"
    assert abs(acc  - 1.0) < 1e-6, f"Expected acc=1.0,  got {acc}"


def test_all_wrong_prediction():
    """All pixels predicted as wrong class → mIoU ≈ 0."""
    targets = torch.zeros(2, 64, 64, dtype=torch.long)      # all class 0
    preds   = torch.ones(2, 64, 64, dtype=torch.long)       # all class 1

    miou, _ = compute_miou(preds, targets, NUM_CLASSES, IGNORE_INDEX)
    assert miou < 0.01, f"Expected mIoU≈0, got {miou}"


def test_ignore_index_excluded():
    """Void pixels (255) must not affect metric computation."""
    targets    = torch.full((2, 64, 64), IGNORE_INDEX, dtype=torch.long)
    preds      = torch.zeros(2, 64, 64, dtype=torch.long)

    acc = compute_pixel_accuracy(preds, targets, IGNORE_INDEX)
    assert acc == 0.0, f"Expected acc=0.0 when all pixels are void, got {acc}"


def test_iou_per_class_nan_for_absent_classes():
    """Classes absent from both pred and target should be NaN (not 0)."""
    targets = torch.zeros(1, 32, 32, dtype=torch.long)   # only class 0
    preds   = torch.zeros(1, 32, 32, dtype=torch.long)   # only class 0

    iou_pc = compute_iou_per_class(preds, targets, NUM_CLASSES, IGNORE_INDEX)
    # Class 0 present → should not be NaN
    assert not np.isnan(iou_pc[0]), "Class 0 is present and should have a valid IoU"
    # Classes 1-18 absent → should be NaN
    for cls in range(1, NUM_CLASSES):
        assert np.isnan(iou_pc[cls]), f"Class {cls} is absent and should be NaN"


def test_miou_ignores_nan():
    """compute_miou should use nanmean — absent classes don't drag down the score."""
    targets = torch.zeros(1, 32, 32, dtype=torch.long)   # only class 0 present
    preds   = targets.clone()

    miou, iou_pc = compute_miou(preds, targets, NUM_CLASSES, IGNORE_INDEX)
    assert abs(iou_pc[0] - 1.0) < 1e-6, "Present class should have IoU=1.0"
    assert abs(miou - 1.0) < 1e-6,      "Mean over 1 valid class should be 1.0"


def test_pixel_accuracy_partial():
    """Half correct prediction → pixel_acc = 0.5."""
    targets = torch.zeros(1, 100, 1, dtype=torch.long)   # all class 0
    preds   = torch.zeros(1, 100, 1, dtype=torch.long)
    preds[0, 50:, 0] = 1                                 # 50 wrong

    acc = compute_pixel_accuracy(preds, targets, IGNORE_INDEX)
    assert abs(acc - 0.5) < 1e-6, f"Expected 0.5, got {acc}"

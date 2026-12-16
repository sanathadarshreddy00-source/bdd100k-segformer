"""Unit tests for NumPy confusion-matrix segmentation metrics."""
from __future__ import annotations

import numpy as np

from bdd100k_perception.eval.metrics import (
    make_confusion_matrix,
    metrics_from_confusion_matrix,
    update_confusion_matrix,
)

NUM_CLASSES = 19
IGNORE_INDEX = 255


def test_perfect_prediction():
    rng = np.random.default_rng(42)
    targets = rng.integers(0, NUM_CLASSES, size=(2, 32, 32), dtype=np.int64)
    preds = targets.copy()

    cm = make_confusion_matrix(NUM_CLASSES)
    update_confusion_matrix(cm, preds, targets, NUM_CLASSES, IGNORE_INDEX)
    res = metrics_from_confusion_matrix(cm)

    assert abs(res["miou"] - 1.0) < 1e-12
    assert abs(res["pixel_acc"] - 1.0) < 1e-12
    assert abs(res["mean_acc"] - 1.0) < 1e-12


def test_all_wrong_prediction():
    targets = np.zeros((2, 32, 32), dtype=np.int64)
    preds = np.ones((2, 32, 32), dtype=np.int64)

    cm = make_confusion_matrix(NUM_CLASSES)
    update_confusion_matrix(cm, preds, targets, NUM_CLASSES, IGNORE_INDEX)
    res = metrics_from_confusion_matrix(cm)

    assert res["miou"] == 0.0
    assert res["pixel_acc"] == 0.0


def test_ignore_index_excluded():
    targets = np.full((2, 32, 32), IGNORE_INDEX, dtype=np.int64)
    preds = np.zeros((2, 32, 32), dtype=np.int64)

    cm = make_confusion_matrix(NUM_CLASSES)
    update_confusion_matrix(cm, preds, targets, NUM_CLASSES, IGNORE_INDEX)
    res = metrics_from_confusion_matrix(cm)

    assert res["pixel_acc"] == 0.0
    assert np.isnan(res["miou"])
    assert np.all(np.isnan(res["iou_per_class"]))


def test_absent_classes_are_nan_and_excluded_from_mean():
    targets = np.zeros((1, 16, 16), dtype=np.int64)
    preds = np.zeros((1, 16, 16), dtype=np.int64)

    cm = make_confusion_matrix(NUM_CLASSES)
    update_confusion_matrix(cm, preds, targets, NUM_CLASSES, IGNORE_INDEX)
    res = metrics_from_confusion_matrix(cm)

    assert abs(res["iou_per_class"][0] - 1.0) < 1e-12
    assert np.all(np.isnan(res["iou_per_class"][1:]))
    assert abs(res["miou"] - 1.0) < 1e-12


def test_incremental_batches_match_full_batch():
    rng = np.random.default_rng(7)
    targets = rng.integers(0, NUM_CLASSES, size=(4, 24, 24), dtype=np.int64)
    targets[:, :4, :] = IGNORE_INDEX
    preds = rng.integers(0, NUM_CLASSES, size=(4, 24, 24), dtype=np.int64)

    cm_full = make_confusion_matrix(NUM_CLASSES)
    update_confusion_matrix(cm_full, preds, targets, NUM_CLASSES, IGNORE_INDEX)

    cm_inc = make_confusion_matrix(NUM_CLASSES)
    for i in range(4):
        update_confusion_matrix(cm_inc, preds[i : i + 1], targets[i : i + 1], NUM_CLASSES, IGNORE_INDEX)

    np.testing.assert_array_equal(cm_inc, cm_full)
    res_full = metrics_from_confusion_matrix(cm_full)
    res_inc = metrics_from_confusion_matrix(cm_inc)
    assert abs(res_full["miou"] - res_inc["miou"]) < 1e-12
    assert abs(res_full["pixel_acc"] - res_inc["pixel_acc"]) < 1e-12

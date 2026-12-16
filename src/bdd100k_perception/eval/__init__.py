"""Evaluation metrics and multi-task evaluation engine."""

from bdd100k_perception.eval.detection_metrics import (
    DetectionEvaluator,
    box_iou_matrix,
    compute_ap,
)
from bdd100k_perception.eval.evaluator import (
    evaluate_multitask,
    format_eval_markdown,
    sanitize_metrics_for_json,
)
from bdd100k_perception.eval.metrics import (
    make_confusion_matrix,
    metrics_from_confusion_matrix,
    update_confusion_matrix,
)

__all__ = [
    "DetectionEvaluator",
    "box_iou_matrix",
    "compute_ap",
    "evaluate_multitask",
    "format_eval_markdown",
    "make_confusion_matrix",
    "metrics_from_confusion_matrix",
    "sanitize_metrics_for_json",
    "update_confusion_matrix",
]

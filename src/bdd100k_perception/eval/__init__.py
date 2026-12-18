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
from bdd100k_perception.eval.visualize import (
    blend_mask,
    colorize_mask,
    denormalize_image,
    draw_detections,
    render_multitask_panel,
)

__all__ = [
    "DetectionEvaluator",
    "blend_mask",
    "box_iou_matrix",
    "colorize_mask",
    "compute_ap",
    "denormalize_image",
    "draw_detections",
    "evaluate_multitask",
    "format_eval_markdown",
    "make_confusion_matrix",
    "metrics_from_confusion_matrix",
    "render_multitask_panel",
    "sanitize_metrics_for_json",
    "update_confusion_matrix",
]

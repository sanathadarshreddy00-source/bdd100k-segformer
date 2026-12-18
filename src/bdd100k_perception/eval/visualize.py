"""4-head qualitative visualization helpers using OpenCV + NumPy."""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
import torch

from bdd100k_perception.config import TaxonomyConfig
from bdd100k_perception.data.transforms import IMAGENET_MEAN, IMAGENET_STD


def denormalize_image(img_tensor: torch.Tensor) -> np.ndarray:
    """Convert an ImageNet-normalized ``[3, H, W]`` tensor to ``uint8`` RGB ``[H, W, 3]``."""
    arr = img_tensor.detach().cpu().permute(1, 2, 0).numpy().astype(np.float32)
    rgb = np.clip((arr * IMAGENET_STD + IMAGENET_MEAN) * 255.0, 0.0, 255.0)
    return rgb.astype(np.uint8)


def colorize_mask(
    mask: np.ndarray,
    palette: Sequence[Sequence[int]],
    ignore_index: int = 255,
) -> np.ndarray:
    """Map integer class IDs ``[H, W]`` to ``uint8`` RGB ``[H, W, 3]`` via a 256-entry LUT."""
    lut = np.zeros((256, 3), dtype=np.uint8)
    for cls_id, rgb in enumerate(palette):
        if cls_id < 256:
            lut[cls_id] = [int(rgb[0]), int(rgb[1]), int(rgb[2])]
    if 0 <= ignore_index < 256:
        lut[ignore_index] = [0, 0, 0]
    safe = np.clip(np.asarray(mask, dtype=np.int64), 0, 255)
    return lut[safe]


def blend_mask(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    palette: Sequence[Sequence[int]],
    alpha: float = 0.5,
    skip_background: bool = False,
    ignore_index: int = 255,
) -> np.ndarray:
    """Overlay a colorized mask onto an RGB image."""
    base = np.asarray(image_rgb, dtype=np.uint8).copy()
    mask_arr = np.asarray(mask)
    color = colorize_mask(mask_arr, palette, ignore_index=ignore_index)

    active = mask_arr != ignore_index
    if skip_background:
        active = active & (mask_arr != 0)
    if not np.any(active):
        return base

    blended = (
        (1.0 - alpha) * base[active].astype(np.float32)
        + alpha * color[active].astype(np.float32)
    )
    base[active] = np.clip(blended, 0.0, 255.0).astype(np.uint8)
    return base


def _class_color(cls_id: int) -> tuple[int, int, int]:
    palette = (
        (220, 20, 60),
        (255, 140, 0),
        (0, 191, 255),
        (65, 105, 225),
        (30, 144, 255),
        (138, 43, 226),
        (50, 205, 50),
        (255, 215, 0),
        (255, 69, 0),
        (255, 255, 0),
    )
    return palette[cls_id % len(palette)]


def draw_detections(
    image_rgb: np.ndarray,
    det: dict,
    class_names: Sequence[str],
    tl_color_names: Sequence[str],
    tl_class_id: int = 8,
) -> np.ndarray:
    """Draw 2D bounding boxes, class labels, scores, and traffic-light state on RGB image."""
    canvas = np.asarray(image_rgb, dtype=np.uint8).copy()
    boxes = det["boxes"].detach().cpu().numpy() if hasattr(det["boxes"], "detach") else np.asarray(det["boxes"])
    scores = det["scores"].detach().cpu().numpy() if hasattr(det["scores"], "detach") else np.asarray(det["scores"])
    labels = det["labels"].detach().cpu().numpy() if hasattr(det["labels"], "detach") else np.asarray(det["labels"])
    tl_colors = (
        det["tl_colors"].detach().cpu().numpy()
        if hasattr(det.get("tl_colors"), "detach")
        else np.asarray(det.get("tl_colors", np.zeros(len(boxes), dtype=np.int64)))
    )

    for box, score, cls_id, tl_id in zip(boxes, scores, labels, tl_colors):
        x1, y1, x2, y2 = [int(round(float(v))) for v in box]
        cls_int = int(cls_id)
        color = _class_color(cls_int)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        name = class_names[cls_int] if 0 <= cls_int < len(class_names) else str(cls_int)
        if cls_int == tl_class_id and 0 <= int(tl_id) < len(tl_color_names):
            tl_name = tl_color_names[int(tl_id)]
            if tl_name != "none":
                name = f"{name}:{tl_name}"
        text = f"{name} {float(score):.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        ty1 = max(0, y1 - th - 4)
        cv2.rectangle(canvas, (x1, ty1), (x1 + tw + 4, ty1 + th + 4), color, -1)
        cv2.putText(
            canvas,
            text,
            (x1 + 2, ty1 + th + 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    return canvas


def _add_banner(tile: np.ndarray, title: str) -> np.ndarray:
    out = tile.copy()
    cv2.rectangle(out, (0, 0), (min(out.shape[1], 340), 26), (18, 18, 18), -1)
    cv2.putText(
        out,
        title,
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return out


def render_multitask_panel(
    image_rgb: np.ndarray,
    seg_pred: np.ndarray,
    drivable_pred: np.ndarray,
    lane_pred: np.ndarray,
    det_pred: dict,
    taxonomy: TaxonomyConfig,
    stem: str = "",
) -> np.ndarray:
    """Compose a 2x2 RGB panel: [Det+TL | Drivable / Lanes | Semantic Seg]."""
    tl_id = taxonomy.detection_class_to_id.get("traffic light", 8)
    det_img = draw_detections(
        image_rgb,
        det_pred,
        taxonomy.detection_classes,
        taxonomy.traffic_light_colors,
        tl_class_id=tl_id,
    )
    drv_img = blend_mask(
        image_rgb, drivable_pred, taxonomy.drivable_palette, alpha=0.45, skip_background=True
    )
    lane_img = blend_mask(
        image_rgb, lane_pred, taxonomy.lane_group_palette, alpha=0.75, skip_background=True
    )
    seg_img = blend_mask(
        image_rgb,
        seg_pred,
        taxonomy.seg_palette,
        alpha=0.55,
        skip_background=False,
        ignore_index=taxonomy.seg_ignore_index,
    )

    det_title = f"Det + TL ({stem})" if stem else "Det + TL"
    top = np.hstack([_add_banner(det_img, det_title), _add_banner(drv_img, "Drivable Area")])
    bot = np.hstack([_add_banner(lane_img, "Lane Markings"), _add_banner(seg_img, "Semantic Seg (19 cls)")])
    return np.vstack([top, bot])

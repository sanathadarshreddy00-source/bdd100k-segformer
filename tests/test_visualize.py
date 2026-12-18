"""Unit tests for 4-head visualization helpers."""
from __future__ import annotations

import numpy as np
import torch

from bdd100k_perception.config import load_taxonomy
from bdd100k_perception.eval.visualize import (
    blend_mask,
    colorize_mask,
    denormalize_image,
    draw_detections,
    render_multitask_panel,
)


def test_denormalize_and_colorize_and_blend():
    taxonomy = load_taxonomy()
    tensor = torch.zeros(3, 32, 48, dtype=torch.float32)
    rgb = denormalize_image(tensor)
    assert rgb.shape == (32, 48, 3)
    assert rgb.dtype == np.uint8

    mask = np.zeros((32, 48), dtype=np.uint8)
    mask[8:24, 8:24] = 1
    mask[:4, :] = 255
    color = colorize_mask(mask, taxonomy.drivable_palette, ignore_index=255)
    assert color.shape == (32, 48, 3)
    assert tuple(color[12, 12].tolist()) == tuple(taxonomy.drivable_palette[1])
    assert tuple(color[0, 0].tolist()) == (0, 0, 0)

    base = np.full((32, 48, 3), 100, dtype=np.uint8)
    blended = blend_mask(base, mask, taxonomy.drivable_palette, alpha=0.5, skip_background=True)
    # Background pixel (30, 30) untouched when skip_background=True
    assert tuple(blended[30, 30].tolist()) == (100, 100, 100)
    # Foreground pixel (12, 12) blended
    assert tuple(blended[12, 12].tolist()) != (100, 100, 100)


def test_draw_detections_and_render_panel():
    taxonomy = load_taxonomy()
    rgb = np.full((64, 96, 3), 80, dtype=np.uint8)
    det = {
        "boxes": torch.tensor([[10.0, 10.0, 50.0, 40.0], [60.0, 5.0, 75.0, 25.0]]),
        "scores": torch.tensor([0.92, 0.85]),
        "labels": torch.tensor([2, 8]),      # car, traffic light
        "tl_colors": torch.tensor([0, 3]),   # none, green
    }
    drawn = draw_detections(
        rgb, det, taxonomy.detection_classes, taxonomy.traffic_light_colors, tl_class_id=8
    )
    assert drawn.shape == (64, 96, 3)
    assert not np.array_equal(drawn, rgb)

    seg_pred = np.zeros((64, 96), dtype=np.uint8)
    drv_pred = np.ones((64, 96), dtype=np.uint8)
    lane_pred = np.zeros((64, 96), dtype=np.uint8)
    lane_pred[30:34, :] = 1

    panel = render_multitask_panel(rgb, seg_pred, drv_pred, lane_pred, det, taxonomy, stem="sample01")
    assert panel.shape == (128, 192, 3)
    assert panel.dtype == np.uint8

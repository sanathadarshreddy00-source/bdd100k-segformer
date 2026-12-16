"""Unit tests for polygon/polyline rasterization and joint multi-task transforms."""
from __future__ import annotations

import numpy as np
import torch

from bdd100k_perception.config import load_taxonomy
from bdd100k_perception.data.rasterize import rasterize_drivable, rasterize_lanes
from bdd100k_perception.data.transforms import MultiTaskTransform


def test_rasterize_drivable_direct_overrides_alternative():
    items = [
        {
            "area_type": "direct",
            "poly2d": [
                {
                    "vertices": [[20, 20], [80, 20], [80, 80], [20, 80], [20, 20]],
                    "types": "LLLLL",
                    "closed": True,
                }
            ],
        },
        {
            "area_type": "alternative",
            "poly2d": [
                {
                    "vertices": [[10, 10], [90, 10], [90, 90], [10, 90], [10, 10]],
                    "types": "LLLLL",
                    "closed": True,
                }
            ],
        },
    ]
    mask = rasterize_drivable(items, width=100, height=100)
    assert mask.dtype == np.uint8
    assert mask.shape == (100, 100)
    assert mask[5, 5] == 0
    assert mask[15, 15] == 2
    assert mask[50, 50] == 1


def test_rasterize_lanes_grouped_classes_and_priority():
    taxonomy = load_taxonomy()
    items = [
        {
            "lane_type": "single white",
            "lane_style": "solid",
            "lane_direction": "parallel",
            "poly2d": [{"vertices": [[10, 50], [90, 50]], "types": "LL", "closed": False}],
        },
        {
            "lane_type": "road curb",
            "lane_style": "solid",
            "lane_direction": "parallel",
            "poly2d": [{"vertices": [[10, 80], [90, 80]], "types": "LL", "closed": False}],
        },
        {
            "lane_type": "crosswalk",
            "lane_style": "dashed",
            "lane_direction": "vertical",
            "poly2d": [{"vertices": [[50, 10], [50, 90]], "types": "LL", "closed": False}],
        },
    ]
    mask = rasterize_lanes(items, taxonomy.lane_type_to_group_id, width=100, height=100, thickness=4)
    assert mask.shape == (100, 100)
    assert mask[20, 50] == 3  # crosswalk
    assert mask[80, 20] == 2  # road_curb
    # Intersection (y=50, x=50) must retain lane_divider (1) over crosswalk (3)
    assert mask[50, 50] == 1


def test_multitask_transform_resize_and_deterministic_hflip():
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    image[:, :640] = 200
    seg_mask = np.full((720, 1280), 255, dtype=np.uint8)
    seg_mask[100:200, 100:300] = 13
    drivable_mask = np.zeros((720, 1280), dtype=np.uint8)
    drivable_mask[400:700, 200:500] = 1
    lane_mask = np.zeros((720, 1280), dtype=np.uint8)
    lane_mask[400:700, 100:120] = 1

    # Include 1 valid box and 1 degenerate sub-pixel box that must be filtered out
    boxes = np.array([[100.0, 180.0, 300.0, 360.0], [10.0, 10.0, 10.5, 50.0]], dtype=np.float32)
    labels = np.array([2, 0], dtype=np.int64)
    tl_colors = np.array([0, 1], dtype=np.int64)

    tf_eval = MultiTaskTransform(target_hw=(384, 640), is_train=False)
    out_eval = tf_eval(image, seg_mask, drivable_mask, lane_mask, boxes, labels, tl_colors)
    assert out_eval["image"].shape == (3, 384, 640)
    assert out_eval["image"].dtype == torch.float32
    assert out_eval["seg_mask"].shape == (384, 640)
    assert out_eval["boxes"].shape == (1, 4)
    np.testing.assert_allclose(
        out_eval["boxes"][0].numpy(),
        [50.0, 180.0 * (384.0 / 720.0), 150.0, 360.0 * (384.0 / 720.0)],
        atol=1e-4,
    )

    tf_flip = MultiTaskTransform(
        target_hw=(384, 640), is_train=True, hflip_prob=1.0, color_jitter_prob=0.0, seed=7
    )
    out_flip = tf_flip(image, seg_mask, drivable_mask, lane_mask, boxes, labels, tl_colors)
    assert out_flip["boxes"].shape == (1, 4)
    np.testing.assert_allclose(
        out_flip["boxes"][0].numpy(),
        [640.0 - 150.0, 180.0 * (384.0 / 720.0), 640.0 - 50.0, 360.0 * (384.0 / 720.0)],
        atol=1e-4,
    )
    # Flipped image bright half should now be on the right
    assert out_flip["image"][0, 100, 600] > out_flip["image"][0, 100, 40]
    # Flipped drivable mask x=[100..250) moves to [390..540)
    assert out_flip["drivable_mask"][300, 450].item() == 1
    assert out_flip["drivable_mask"][300, 150].item() == 0

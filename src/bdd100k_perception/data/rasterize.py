"""Polygon and polyline rasterization for BDD100K drivable areas and lane markings."""
from __future__ import annotations

import cv2
import numpy as np

from bdd100k_perception.data.geometry import sample_poly2d


def rasterize_drivable(
    drivable_items: list[dict],
    width: int = 1280,
    height: int = 720,
    steps_per_curve: int = 12,
    scale_xy: tuple[float, float] = (1.0, 1.0),
) -> np.ndarray:
    """Rasterize BDD100K drivable-area ``poly2d`` annotations to a ``uint8`` mask.

    Class IDs: ``0 = background``, ``1 = direct`` (ego lane), ``2 = alternative``.
    ``alternative`` polygons are drawn before ``direct`` so the ego lane takes
    precedence where polygons overlap. ``scale_xy`` allows direct target-resolution
    rasterization without a post-hoc nearest-neighbor resize pass.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    sx, sy = float(scale_xy[0]), float(scale_xy[1])
    needs_scale = sx != 1.0 or sy != 1.0
    draw_order = (("alternative", 2), ("direct", 1))

    for area_name, cls_id in draw_order:
        for item in drivable_items:
            if item.get("area_type") != area_name:
                continue
            for poly in item.get("poly2d") or ():
                pts = sample_poly2d(
                    poly["vertices"],
                    poly["types"],
                    bool(poly["closed"]),
                    steps_per_curve=steps_per_curve,
                )
                if pts.shape[0] < 3:
                    continue
                if needs_scale:
                    pts = pts.copy()
                    pts[:, 0] *= sx
                    pts[:, 1] *= sy
                poly_i32 = np.rint(pts).astype(np.int32)
                cv2.fillPoly(mask, [poly_i32], color=int(cls_id))

    return mask


def rasterize_lanes(
    lane_items: list[dict],
    lane_type_to_group_id: dict[str, int],
    width: int = 1280,
    height: int = 720,
    thickness: int = 8,
    steps_per_curve: int = 12,
    scale_xy: tuple[float, float] = (1.0, 1.0),
) -> np.ndarray:
    """Rasterize BDD100K lane ``poly2d`` polylines into grouped class IDs.

    Draws higher-ID background structures first (``3 = crosswalk``, then
    ``2 = road_curb``, then ``1 = lane_divider``) so primary lane dividers stay
    unoccluded at intersections.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    sx, sy = float(scale_xy[0]), float(scale_xy[1])
    needs_scale = sx != 1.0 or sy != 1.0
    eff_thickness = (
        int(thickness)
        if not needs_scale
        else max(2, int(round(float(thickness) * min(sx, sy))))
    )
    grouped: dict[int, list[dict]] = {}
    for item in lane_items:
        cls_id = lane_type_to_group_id[item["lane_type"]]
        grouped.setdefault(cls_id, []).append(item)

    for cls_id in sorted(grouped.keys(), reverse=True):
        if cls_id <= 0:
            continue
        for item in grouped[cls_id]:
            for poly in item.get("poly2d") or ():
                pts = sample_poly2d(
                    poly["vertices"],
                    poly["types"],
                    bool(poly["closed"]),
                    steps_per_curve=steps_per_curve,
                )
                if pts.shape[0] < 2:
                    continue
                if needs_scale:
                    pts = pts.copy()
                    pts[:, 0] *= sx
                    pts[:, 1] *= sy
                poly_i32 = np.rint(pts).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(
                    mask,
                    [poly_i32],
                    isClosed=False,
                    color=int(cls_id),
                    thickness=eff_thickness,
                    lineType=cv2.LINE_8,
                )

    return mask

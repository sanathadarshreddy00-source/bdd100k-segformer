"""Geometry helpers for BDD100K poly2d Bezier curves and 2D bounding boxes."""
from __future__ import annotations

from typing import Sequence

import numpy as np


def sample_cubic_bezier(
    p0: Sequence[float],
    p1: Sequence[float],
    p2: Sequence[float],
    p3: Sequence[float],
    steps: int = 12,
) -> np.ndarray:
    """Sample a cubic Bezier curve for ``t in {1/steps, ..., 1.0}``.

    Omits ``t = 0`` (``p0``) so chained segments do not duplicate joint vertices.
    """
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")

    t = np.linspace(1.0 / steps, 1.0, steps, dtype=np.float32)[:, None]
    omt = 1.0 - t

    c0 = omt ** 3
    c1 = 3.0 * (omt ** 2) * t
    c2 = 3.0 * omt * (t ** 2)
    c3 = t ** 3

    pts = (
        c0 * np.asarray(p0, dtype=np.float32)
        + c1 * np.asarray(p1, dtype=np.float32)
        + c2 * np.asarray(p2, dtype=np.float32)
        + c3 * np.asarray(p3, dtype=np.float32)
    )
    return pts.astype(np.float32, copy=False)


def sample_poly2d(
    vertices: Sequence[Sequence[float]],
    types: str,
    closed: bool,
    steps_per_curve: int = 12,
) -> np.ndarray:
    """Flatten a BDD100K v1 ``poly2d`` entry into a dense ``(M, 2)`` float32 array.

    BDD100K v1 encodes closed polygons (drivable areas) and open polylines (lanes)
    differently in ``types``:
      - Closed polygons place the initial ``MOVETO`` code at ``types[0]``, so
        segment codes for ``vertices[1:]`` are ``types[1:]`` (e.g. ``LLLLCCC``).
      - Open polylines left-shift ``types`` so the trailing code corresponds to
        closing/placeholder metadata and segment codes for ``vertices[1:]`` are
        ``types[:-1]`` (e.g. ``CCCL``, ``LCCCL``, ``CCCCCCL``).
    """
    n = len(vertices)
    if len(types) != n:
        raise ValueError(
            f"poly2d length mismatch: len(vertices)={n}, len(types)={len(types)}"
        )
    if n == 0:
        return np.empty((0, 2), dtype=np.float32)
    if n == 1:
        return np.asarray(vertices, dtype=np.float32).reshape(1, 2)

    pts_out: list[np.ndarray] = [
        np.asarray(vertices[0], dtype=np.float32).reshape(1, 2)
    ]
    seg_codes = types[1:] if closed else types[:-1]

    i = 1
    while i < n:
        code = seg_codes[i - 1]
        if code == "C" and i + 2 < n and seg_codes[i - 1 : i + 2] == "CCC":
            p0 = pts_out[-1][-1]
            curve_pts = sample_cubic_bezier(
                p0,
                vertices[i],
                vertices[i + 1],
                vertices[i + 2],
                steps=steps_per_curve,
            )
            pts_out.append(curve_pts)
            i += 3
        elif code in ("L", "C"):
            pts_out.append(np.asarray(vertices[i], dtype=np.float32).reshape(1, 2))
            i += 1
        else:
            raise ValueError(f"Unsupported poly2d vertex type {code!r} in {types!r}")

    return np.vstack(pts_out).astype(np.float32, copy=False)


def validate_and_clip_box2d(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: float = 1280.0,
    height: float = 720.0,
) -> tuple[float, float, float, float] | None:
    """Clip a 2D box to ``[0, width] x [0, height]``; return ``None`` if degenerate."""
    cx1 = max(0.0, min(float(width), float(x1)))
    cy1 = max(0.0, min(float(height), float(y1)))
    cx2 = max(0.0, min(float(width), float(x2)))
    cy2 = max(0.0, min(float(height), float(y2)))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return (cx1, cy1, cx2, cy2)

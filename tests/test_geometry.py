"""Unit tests for BDD100K poly2d Bezier sampling and 2D box validation."""
from __future__ import annotations

import numpy as np
import pytest

from bdd100k_perception.data.geometry import (
    sample_cubic_bezier,
    sample_poly2d,
    validate_and_clip_box2d,
)


def _analytic_bezier(p0, p1, p2, p3, t: float) -> np.ndarray:
    omt = 1.0 - t
    return (
        (omt ** 3) * np.asarray(p0, dtype=np.float32)
        + 3.0 * (omt ** 2) * t * np.asarray(p1, dtype=np.float32)
        + 3.0 * omt * (t ** 2) * np.asarray(p2, dtype=np.float32)
        + (t ** 3) * np.asarray(p3, dtype=np.float32)
    )


def test_sample_poly2d_straight_open_lines():
    pts_ll = sample_poly2d([[10.0, 20.0], [100.0, 200.0]], "LL", closed=False)
    assert pts_ll.dtype == np.float32
    assert pts_ll.shape == (2, 2)
    np.testing.assert_allclose(pts_ll, [[10.0, 20.0], [100.0, 200.0]])

    pts_lll = sample_poly2d([[0.0, 0.0], [5.0, 5.0], [10.0, 0.0]], "LLL", closed=False)
    assert pts_lll.shape == (3, 2)
    np.testing.assert_allclose(pts_lll[1], [5.0, 5.0])


@pytest.mark.parametrize(
    "types,n_verts,expected_pts",
    [
        ("CCCL", 4, 1 + 12),
        ("LCCCL", 5, 1 + 1 + 12),
        ("CCCLL", 5, 1 + 12 + 1),
        ("CCCCCCL", 7, 1 + 12 + 12),
        ("LCCCLL", 6, 1 + 1 + 12 + 1),
    ],
)
def test_sample_poly2d_open_lane_bezier_patterns(types, n_verts, expected_pts):
    verts = [[float(i * 10), float((i % 3) * 25)] for i in range(n_verts)]
    pts = sample_poly2d(verts, types, closed=False, steps_per_curve=12)
    assert pts.shape == (expected_pts, 2)
    np.testing.assert_allclose(pts[0], verts[0])
    np.testing.assert_allclose(pts[-1], verts[-1])


def test_sample_poly2d_cccl_matches_analytic_midpoint():
    verts = [[0.0, 0.0], [0.0, 100.0], [100.0, 100.0], [100.0, 0.0]]
    pts = sample_poly2d(verts, "CCCL", closed=False, steps_per_curve=10)
    assert pts.shape == (11, 2)
    expected_mid = _analytic_bezier(verts[0], verts[1], verts[2], verts[3], t=0.5)
    np.testing.assert_allclose(pts[5], expected_mid, atol=1e-5)


def test_sample_poly2d_closed_drivable_polygons():
    verts_lin = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]]
    pts_lin = sample_poly2d(verts_lin, "LLLLL", closed=True, steps_per_curve=8)
    assert pts_lin.shape == (5, 2)
    np.testing.assert_allclose(pts_lin[0], pts_lin[-1])

    verts_curve = [
        [0.0, 0.0],
        [50.0, 0.0],
        [60.0, 20.0],
        [60.0, 40.0],
        [50.0, 60.0],
        [10.0, 60.0],
        [0.0, 0.0],
    ]
    pts_curve = sample_poly2d(verts_curve, "LLCCCLL", closed=True, steps_per_curve=8)
    # v0 (1) + L->v1 (1) + C(v1..v4) (8) + L->v5 (1) + L->v6 (1) = 12
    assert pts_curve.shape == (12, 2)
    np.testing.assert_allclose(pts_curve[0], pts_curve[-1])
    expected_mid = _analytic_bezier(
        verts_curve[1], verts_curve[2], verts_curve[3], verts_curve[4], t=0.5
    )
    np.testing.assert_allclose(pts_curve[1 + 4], expected_mid, atol=1e-5)

    pts_end_c = sample_poly2d(verts_curve, "LLLLCCC", closed=True, steps_per_curve=8)
    assert pts_end_c.shape == (12, 2)
    np.testing.assert_allclose(pts_end_c[0], pts_end_c[-1])


def test_sample_poly2d_edge_cases():
    empty = sample_poly2d([], "", closed=False)
    assert empty.shape == (0, 2)

    single = sample_poly2d([[3.0, 4.0]], "L", closed=False)
    assert single.shape == (1, 2)
    np.testing.assert_allclose(single[0], [3.0, 4.0])

    with pytest.raises(ValueError, match="length mismatch"):
        sample_poly2d([[0.0, 0.0], [1.0, 1.0]], "L", closed=False)

    with pytest.raises(ValueError, match="steps must be >= 1"):
        sample_cubic_bezier([0, 0], [1, 1], [2, 1], [3, 0], steps=0)


def test_validate_and_clip_box2d():
    assert validate_and_clip_box2d(10.0, 20.0, 100.0, 200.0) == (10.0, 20.0, 100.0, 200.0)
    assert validate_and_clip_box2d(-15.0, -5.0, 1300.0, 750.0) == (0.0, 0.0, 1280.0, 720.0)
    assert validate_and_clip_box2d(50.0, 10.0, 50.0, 100.0) is None
    assert validate_and_clip_box2d(1300.0, 10.0, 1400.0, 100.0) is None

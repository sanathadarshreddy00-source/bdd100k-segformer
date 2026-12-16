"""Typed annotation schemas for BDD100K multi-task labels."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DomainAttributes:
    """Image-level environmental metadata."""

    weather: str
    scene: str
    timeofday: str


@dataclass(frozen=True)
class Box2D:
    """2D object detection bounding box annotation."""

    category: str
    x1: float
    y1: float
    x2: float
    y2: float
    occluded: bool
    truncated: bool
    traffic_light_color: str


@dataclass(frozen=True)
class Poly2D:
    """Raw BDD100K polygon/polyline with per-vertex ``L``/``C`` codes."""

    vertices: tuple[tuple[float, float], ...]
    types: str
    closed: bool


@dataclass(frozen=True)
class DrivableArea:
    """Drivable area region (``direct`` ego lane or ``alternative`` lane)."""

    area_type: str
    poly: Poly2D


@dataclass(frozen=True)
class LaneMarking:
    """Road lane marking or crosswalk polyline."""

    lane_type: str
    lane_style: str
    lane_direction: str
    poly: Poly2D

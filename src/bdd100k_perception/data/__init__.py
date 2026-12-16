"""Dataset indexing, annotation schemas, geometry utilities, and splits."""

from bdd100k_perception.data.geometry import (
    sample_cubic_bezier,
    sample_poly2d,
    validate_and_clip_box2d,
)
from bdd100k_perception.data.indexing import (
    build_unified_index,
    iter_json_array,
    read_png_dimensions,
)
from bdd100k_perception.data.schema import (
    Box2D,
    DomainAttributes,
    DrivableArea,
    LaneMarking,
    Poly2D,
)
from bdd100k_perception.data.splits import (
    assign_multitask_split,
    verify_no_split_leakage,
)

__all__ = [
    "Box2D",
    "DomainAttributes",
    "DrivableArea",
    "LaneMarking",
    "Poly2D",
    "assign_multitask_split",
    "build_unified_index",
    "iter_json_array",
    "read_png_dimensions",
    "sample_cubic_bezier",
    "sample_poly2d",
    "validate_and_clip_box2d",
    "verify_no_split_leakage",
]

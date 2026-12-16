"""Configuration loaders for dataset paths, multi-task taxonomy, and Stage 1 settings."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11 (e.g. Colab 3.10)
    import tomli as tomllib


def find_project_root(start: Path | None = None) -> Path:
    """Walk upward from ``start`` until ``pyproject.toml`` is found."""
    cur = (start or Path(__file__)).resolve()
    if cur.is_file():
        cur = cur.parent
    for candidate in (cur, *cur.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError(f"Could not locate pyproject.toml above {cur}")


@dataclass(frozen=True)
class DatasetPaths:
    """Resolved filesystem paths for BDD100K datasets and project artifacts."""

    project_root: Path
    images_100k_root: Path
    labels_100k_dir: Path
    labels_100k_train: Path
    labels_100k_val: Path
    seg_10k_root: Path
    index_db: Path
    reports_dir: Path
    runs_dir: Path


@dataclass(frozen=True)
class TaxonomyConfig:
    """Canonical class names, palettes, and domain attributes across all tasks."""

    detection_classes: tuple[str, ...]
    traffic_light_colors: tuple[str, ...]
    drivable_classes: tuple[str, ...]
    drivable_palette: tuple[tuple[int, int, int], ...]
    lane_types: tuple[str, ...]
    lane_styles: tuple[str, ...]
    lane_directions: tuple[str, ...]
    lane_group_classes: tuple[str, ...]
    lane_group_palette: tuple[tuple[int, int, int], ...]
    lane_type_to_group_id: dict[str, int]
    seg_ignore_index: int
    seg_mask_suffix: str
    seg_classes: tuple[str, ...]
    seg_palette: tuple[tuple[int, int, int], ...]
    weather_values: tuple[str, ...]
    scene_values: tuple[str, ...]
    timeofday_values: tuple[str, ...]

    @property
    def detection_class_to_id(self) -> dict[str, int]:
        return {name: idx for idx, name in enumerate(self.detection_classes)}

    @property
    def tl_color_to_id(self) -> dict[str, int]:
        return {name: idx for idx, name in enumerate(self.traffic_light_colors)}

    @property
    def drivable_type_to_id(self) -> dict[str, int]:
        return {name: idx for idx, name in enumerate(self.drivable_classes)}


def _resolve_path(base: Path, raw: str) -> Path:
    p = Path(raw)
    return p.resolve() if p.is_absolute() else (base / p).resolve()


def load_paths(
    config_path: Path | None = None,
    project_root: Path | None = None,
) -> DatasetPaths:
    """Load ``configs/paths.toml`` and resolve all dataset/artifact paths.

    If the environment variable ``BDD100K_DATA_ROOT`` is set, dataset paths
    (under ``[datasets]``) resolve relative to it rather than ``project_root``.
    """
    root = (project_root or find_project_root()).resolve()
    cfg_file = (config_path or (root / "configs" / "paths.toml")).resolve()
    with cfg_file.open("rb") as f:
        raw = tomllib.load(f)

    data_env = os.environ.get("BDD100K_DATA_ROOT")
    data_base = Path(data_env).resolve() if data_env else root

    ds = raw["datasets"]
    files = ds["labels_100k_files"]
    art = raw["artifacts"]

    labels_dir = _resolve_path(data_base, ds["labels_100k_dir"])
    return DatasetPaths(
        project_root=root,
        images_100k_root=_resolve_path(data_base, ds["images_100k_root"]),
        labels_100k_dir=labels_dir,
        labels_100k_train=labels_dir / files["train"],
        labels_100k_val=labels_dir / files["val"],
        seg_10k_root=_resolve_path(data_base, ds["seg_10k_root"]),
        index_db=_resolve_path(root, art["index_db"]),
        reports_dir=_resolve_path(root, art["reports_dir"]),
        runs_dir=_resolve_path(root, art["runs_dir"]),
    )


def load_taxonomy(
    config_path: Path | None = None,
    project_root: Path | None = None,
) -> TaxonomyConfig:
    """Load ``configs/taxonomy.toml`` into a frozen ``TaxonomyConfig``."""
    root = (project_root or find_project_root()).resolve()
    cfg_file = (config_path or (root / "configs" / "taxonomy.toml")).resolve()
    with cfg_file.open("rb") as f:
        raw = tomllib.load(f)

    det = raw["detection"]
    drv = raw["drivable_area"]
    lane = raw["lane_marking"]
    seg = raw["semantic_seg"]
    dom = raw["domains"]

    lane_group_classes = tuple(lane["lane_group_classes"])
    group_name_to_id = {name: idx for idx, name in enumerate(lane_group_classes)}
    lane_type_to_group_id = {
        str(ltype): group_name_to_id[str(gname)]
        for ltype, gname in lane["type_to_group"].items()
    }

    return TaxonomyConfig(
        detection_classes=tuple(det["classes"]),
        traffic_light_colors=tuple(det["traffic_light_colors"]),
        drivable_classes=tuple(drv["classes"]),
        drivable_palette=tuple(tuple(int(c) for c in rgb) for rgb in drv["palette"]),
        lane_types=tuple(lane["lane_types"]),
        lane_styles=tuple(lane["lane_styles"]),
        lane_directions=tuple(lane["lane_directions"]),
        lane_group_classes=lane_group_classes,
        lane_group_palette=tuple(tuple(int(c) for c in rgb) for rgb in lane["lane_group_palette"]),
        lane_type_to_group_id=lane_type_to_group_id,
        seg_ignore_index=int(seg["ignore_index"]),
        seg_mask_suffix=str(seg["mask_suffix"]),
        seg_classes=tuple(seg["classes"]),
        seg_palette=tuple(tuple(int(c) for c in rgb) for rgb in seg["palette"]),
        weather_values=tuple(dom["weather"]),
        scene_values=tuple(dom["scene"]),
        timeofday_values=tuple(dom["timeofday"]),
    )


def load_stage1_config(
    config_path: Path | None = None,
    project_root: Path | None = None,
) -> dict:
    """Load ``configs/stage1_multitask.toml`` as a plain dictionary."""
    root = (project_root or find_project_root()).resolve()
    cfg_file = (config_path or (root / "configs" / "stage1_multitask.toml")).resolve()
    with cfg_file.open("rb") as f:
        return tomllib.load(f)

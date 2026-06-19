"""Central path loader.

Loads configs/paths.yaml and exposes Path objects for all project locations.
Scripts import from here rather than hard-coding paths.
"""
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH  = PROJECT_ROOT / "configs" / "paths.yaml"


def _load_config():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"paths config not found: {CONFIG_PATH}")
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


_cfg = _load_config()


def _p(section, key):
    val = _cfg.get(section, {}).get(key)
    if val is None:
        return None
    return (PROJECT_ROOT / val).resolve()


# ---------- data ----------
ROOT           = _p("data", "root")
IMAGES_TRAIN   = _p("data", "images_train")
IMAGES_VAL     = _p("data", "images_val")
IMAGES_TEST    = _p("data", "images_test")
MASKS_TRAIN    = _p("data", "masks_train")
MASKS_VAL      = _p("data", "masks_val")
SPLITS         = _p("data", "splits")

# ---------- outputs ----------
RUNS_PROJECT   = _p("outputs", "runs_project")
PREDICTIONS    = _p("outputs", "predictions")
VIDEOS         = _p("outputs", "videos")
EDA            = _p("outputs", "eda")
VISUALIZATIONS = _p("outputs", "visualizations")

# ---------- logging ----------
LOGS           = _p("logging", "logs")


def ensure_dirs(*paths):
    """Create directories for the provided Path objects if they do not exist."""
    for p in paths:
        if p is not None:
            Path(p).mkdir(parents=True, exist_ok=True)


__all__ = [
    "PROJECT_ROOT",
    "IMAGES_TRAIN", "IMAGES_VAL", "IMAGES_TEST",
    "MASKS_TRAIN", "MASKS_VAL",
    "SPLITS",
    "RUNS_PROJECT", "PREDICTIONS", "VIDEOS", "EDA", "VISUALIZATIONS",
    "LOGS",
    "ensure_dirs",
]

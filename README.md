# BDD100K Multi-Task Driving Perception

Revamped multi-task perception, post-training robustness, and deployment-focused codebase built on the full **BDD100K** dataset (`100K` + `10K` segmentation) on disk.

> **Legacy baseline:** The original single-task SegFormer-B2 semantic segmentation pipeline (**54.70% val mIoU**, **91.31% pixel accuracy** across 19 classes) is preserved on git tag [`v1-legacy-segformer`](../../releases/tag/v1-legacy-segformer).

---

## Why BDD100K (All 4 Static-Frame Tasks + Domain Shifts)

BDD100K was designed for heterogeneous driving perception under real-world domain shifts (`timeofday`, `weather`, `scene`):

1. **2D Object Detection** (`100K`, `box2d`): 10 traffic classes + `occluded`, `truncated`, and `trafficLightColor` (`red` / `yellow` / `green` / `none`).
2. **Drivable Area Segmentation** (`100K`, `poly2d` Bezier polygons): `direct` (ego lane) vs. `alternative` (adjacent lanes).
3. **Lane Marking Detection** (`100K`, `poly2d` Bezier polylines): `laneType` (white/yellow/curb/crosswalk), `laneStyle` (solid/dashed), `laneDirection` (parallel/vertical).
4. **Semantic Segmentation** (`10K`, `_train_id.png`): 19 Cityscapes-compatible classes (`ignore_index = 255`).

*(Note: raw video clips, MOT tracking IDs, and camera intrinsics are not part of this local dataset copy.)*

---

## Project Roadmap

- **Stage 0 (Current) — Clean Foundation & Unified Leakage-Free Index:**
  Canonical configs (`configs/paths.toml`, `configs/taxonomy.toml`), exact BDD100K `poly2d` cubic-Bezier sampler, streaming 1.45 GB JSON parser, unified SQLite index preventing `seg_train ∩ 100k_val` leakage, and automated dataset audit.
- **Stage 1 — Multi-Task Architecture & Colab Training:**
  Shared encoder with heterogeneous multi-task heads trained across all 4 tasks.
- **Stage 2 — Post-Training Reliability & Domain-Shift Analysis:**
  Day/night/weather/scene slice evaluation, calibration (ECE), and uncertainty-based selective prediction.
- **Stage 3 — Optimization, C++ Deployment & Downstream Fusion:**
  ONNX -> TensorRT FP16/INT8 benchmarking on RTX 3060, C++ inference engine, and ego-lane / BEV perception fusion.

---

## Stage 0 Quickstart

From the repository root (requires Python 3.11+ and `numpy`; `pytest` for tests):

```powershell
# 1. Run unit tests (geometry, split anti-leakage, streaming JSON index, metrics)
pytest -v

# 2. Build the unified SQLite index (streams 1.45 GB train JSON + 10K seg masks)
python scripts/build_index.py

# 3. Run full dataset integrity & poly2d audit (writes reports/stage0_dataset_audit.{md,json})
python scripts/audit_dataset.py
```

### Repository Structure

```text
AGENTS.md             Repository rules for coding agents
DECISIONS.md          Architecture decision log (ADRs) and project context
configs/
  paths.toml          Dataset and artifact paths (supports BDD100K_DATA_ROOT override)
  taxonomy.toml       Canonical classes, palettes, and domain attribute vocabularies
src/bdd100k_perception/
  config.py           TOML configuration loaders
  data/schema.py      Typed dataclasses for 2D boxes, drivable areas, lanes, domains
  data/geometry.py    BDD100K poly2d cubic-Bezier curve sampler & box clipping
  data/splits.py      Leakage-free multitask split assignment & SQL assertions
  data/indexing.py    Memory-safe JSON streamer & unified SQLite index builder
  eval/metrics.py     Vectorized NumPy confusion-matrix mIoU & accuracy metrics
scripts/
  build_index.py      CLI to generate data_index/bdd100k.sqlite
  audit_dataset.py    CLI to verify splits, geometry, domains, and emit reports/
tests/
  test_geometry.py
  test_indexing_and_splits.py
  test_metrics.py
```

Latest Stage 0 audit output: [reports/stage0_dataset_audit.md](reports/stage0_dataset_audit.md).

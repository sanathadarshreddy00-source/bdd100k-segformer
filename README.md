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

- **Stage 0 (Complete) — Clean Foundation & Unified Leakage-Free Index:**
  Canonical configs (`configs/paths.toml`, `configs/taxonomy.toml`), exact BDD100K `poly2d` cubic-Bezier sampler, streaming 1.45 GB JSON parser, unified SQLite index preventing `seg_train ∩ 100k_val` leakage, and automated dataset audit.
- **Stage 1 (Complete locally; ready for Colab training) — Multi-Task Architecture & Engine:**
  Shared `ConvNeXt-Tiny + FPN` encoder at `384×640` with 4 task heads (`det + tl_color`, `drivable`, `lanes`, `semantic_seg`), clamped Kendall uncertainty weighting, task-balanced sampling, native `1280×720` domain-sliced evaluation, full-state AMP resume, and Colab runner.
- **Stage 2 — Post-Training Reliability & Domain-Shift Analysis:**
  Day/night/weather/scene slice evaluation, calibration (ECE), and uncertainty-based selective prediction.
- **Stage 3 — Optimization, C++ Deployment & Downstream Fusion:**
  ONNX -> TensorRT FP16/INT8 benchmarking on RTX 3060, C++ inference engine, and ego-lane / BEV perception fusion.

---

## Quickstart

From the repository root:

```powershell
# 1. Run CPU unit tests
pytest -v

# 2. Build & audit the unified SQLite index (writes reports/stage0_dataset_audit.{md,json})
python scripts/build_index.py
python scripts/audit_dataset.py

# 3. 1-batch CUDA/CPU smoke check on real BDD100K data
python scripts/smoke_check_stage1.py

# 4. Train & evaluate multi-task model (full run via Colab — zero Drive dataset upload needed)
python scripts/train_multitask.py --epochs 24 --batch-size 8 --seg-per-batch 2 --workers 4
python scripts/evaluate_multitask.py --checkpoint runs/<run>/weights/best.pt
```

Colab launcher (clones this repo directly and downloads `solesensei/solesensei_bdd100k` via Kaggle Secrets or `kaggle.json`):
[Open `colab_train_stage1.ipynb` in Google Colab](https://colab.research.google.com/github/sanathadarshreddy00-source/bdd100k-segformer/blob/master/notebooks/colab_train_stage1.ipynb)

### Repository Structure

```text
AGENTS.md             Repository rules for coding agents
DECISIONS.md          Architecture decision log (ADRs) and project context
configs/
  paths.toml          Dataset and artifact paths (supports BDD100K_DATA_ROOT override)
  taxonomy.toml       Canonical classes, palettes, and domain attribute vocabularies
  stage1_multitask.toml  Stage 1 ConvNeXt-Tiny + FPN hyperparameters
src/bdd100k_perception/
  config.py           TOML configuration loaders
  data/               Schema, Bezier geometry, SQLite indexer, rasterizer, dataset, sampler
  models/             ConvNeXt/ResNet backbones, GroupNorm FPN, dense & FCOS heads, factory
  losses/             Sync-free segmentation losses, FCOS CIoU loss, masked Kendall loss
  eval/               Confusion-matrix mIoU, NumPy mAP, native-res domain-sliced evaluator
  engine/             Reproducibility, atomic checkpoints, AMP/GradScaler trainer
scripts/
  build_index.py      CLI to generate data_index/bdd100k.sqlite
  audit_dataset.py    CLI to verify splits, geometry, domains, and emit reports/
  smoke_check_stage1.py  1-batch real-data forward/backward verification
  train_multitask.py  Multi-task training CLI
  evaluate_multitask.py  Native-resolution multi-task evaluation CLI
notebooks/
  colab_train_stage1.ipynb  Colab GPU training + Drive resume/mirror runner
tests/
  test_geometry.py
  test_indexing_and_splits.py
  test_metrics.py
  test_rasterize_and_transforms.py
  test_dataset_and_sampler.py
  test_model_and_losses.py
  test_detection_metrics.py
  test_engine_and_eval.py
```

Latest Stage 0 audit output: [reports/stage0_dataset_audit.md](reports/stage0_dataset_audit.md).

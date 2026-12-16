# DECISIONS.md — Architecture Decision Record

Living context and architectural decisions for `bdd100k-perception`.
Agents: read this before starting work and append a new `ADR-NNN` entry (`Date`, `Status`, `Context`, `Decision`, `Reason / Trade-offs`) whenever a meaningful design, split, model, or deployment choice is made.

---

## Project Vision & Compute Split

- **Goal:** Build a rigorous, multi-task driving perception system on **BDD100K** covering all four static-frame tasks (`2D object detection`, `drivable area`, `lane markings`, `semantic segmentation`) plus domain-shift metadata (`timeofday`, `weather`, `scene`), then push past training into **post-training calibration/uncertainty**, **ONNX/TensorRT FP16/INT8 optimization**, **C++ real-time inference**, and **downstream fusion / BEV free-space applications**.
- **Compute split:**
  - **Google Colab (cloud GPU):** Heavy multi-task training runs (portable via `BDD100K_DATA_ROOT`).
  - **Local RTX 3060 laptop (Windows):** Development, CPU unit tests, dataset indexing/audits, domain-slice evaluation, TensorRT quantization benchmarks, and C++ inference.

---

## ADR-001 — Revamp from Single-Task SegFormer to Multi-Task BDD100K
- **Date:** 2026-12-16
- **Status:** Accepted
- **Context:** The original repository (`v1-legacy-segformer`, tag on `a2c992e`) trained SegFormer-B2 solely on the 10K semantic segmentation subset (80 epochs on Colab T4, **54.70% val mIoU**, **91.31% pixel acc**, `train` IoU **0.00%**; checkpoints archived under `archive/legacy_segformer/`). Meanwhile, the workspace already contained the full 100K image set and 100K multi-task JSON labels (`1.45 GB` train, `208 MB` val) completely unused.
- **What is / is not on disk:**
  - *Present:* `100k` images (70k/10k/20k), `bdd100k_labels_images_{train,val}.json` (`box2d` + `trafficLightColor`, `drivable area`, `lane`, `weather`/`scene`/`timeofday`), and `bdd100k_seg` (7k/1k/2k, 19 classes).
  - *Absent:* Raw video clips, MOT tracking IDs, and camera intrinsics/depth (all tasks are single-frame monocular RGB).
- **Decision:** Archive v1 artifacts and rebuild cleanly around `src/bdd100k_perception/` rather than patching the single-image/single-mask scripts. Explicitly guard against six bugs identified in v1:
  1. Empty backbone optimizer group caused by `"segformer.encoder"` string matching against newer `transformers` (`model.segformer.stages.*`).
  2. Train vs. eval/vis/export wrapper mismatch (`SegFormerWrapper` vs. unwrapped `build_segformer`).
  3. Unclamped median-frequency class weights spanning `0.043` (`road`) to `67.32` (`train`) (`1,565×` range).
  4. 16:9→1:1 aspect-ratio warping and scoring against downsampled 512×512 GT masks during validation.
  5. `FocalLoss` computing `pt = exp(-weighted_ce)` and `DiceLoss` triggering 19 `.item()` GPU syncs/step.
  6. Unit tests covering only unused legacy metric helpers instead of the active confusion-matrix path.

---

## ADR-002 — Unified SQLite Index & Streaming JSON Parser
- **Date:** 2026-12-16
- **Status:** Accepted
- **Context:** `bdd100k_labels_images_train.json` is 1.45 GB (69,863 records) and spans different directory layouts than `bdd100k_seg`.
- **Decision:**
  - Use TOML configs (`configs/paths.toml`, `configs/taxonomy.toml`) loaded via stdlib `tomllib` so Stage 0 runs with only Python 3.11+ and `numpy`.
  - Stream 100K JSON arrays via chunked `json.JSONDecoder().raw_decode` (`iter_json_array`) and store unified image/task metadata + compact JSON payloads in `data_index/bdd100k.sqlite` using paths relative to dataset roots (with `BDD100K_DATA_ROOT` override for Colab).
- **Reason / Trade-offs:** Indexed 105,740 stems + 79,863 JSON records in 59.61s with low bounded RAM while enabling instant SQL filtering by task availability and domain slices (`timeofday`, `weather`, `scene`).

---

## ADR-003 — Strict Anti-Leakage `multitask_split` Policy
- **Date:** 2026-12-16
- **Status:** Accepted
- **Context:** Auditing stem overlaps between BDD100K 10K-seg and 100K revealed that official splits do not align: **454** `seg_train` stems appear in `100k_val` (and **2,976** in `100k_train`).
- **Decision:** Assign `multitask_split` with priority `val > train > test`: any stem appearing in either `100k_val` or `10k_seg_val` is forced into `multitask_split = 'val'`.
- **Measured Result (`reports/stage0_dataset_audit.md`):**
  - `train`: 73,570 images (`69,863` det, `66,806` drivable, `66,533` lane, `6,546` seg, `2,714` all-4-task).
  - `val`: 11,000 images (`10,000` det, `9,546` drivable, `9,526` lane, `1,454` seg, `422` all-4-task).
  - `test`: 21,170 images (`val_in_train = 0`, `test_in_train = 0`).

---

## ADR-004 — Exact BDD100K v1 `poly2d` Cubic-Bezier Handling
- **Date:** 2026-12-16
- **Status:** Accepted
- **Context:** BDD100K v1 `poly2d` encodes straight (`L`) and cubic Bezier (`C`) vertices differently for closed vs. open shapes: closed drivable polygons store segment codes at `types[1:]` (with `vertices[0] == vertices[-1]`), whereas open lane polylines left-shift codes to `types[:-1]` (e.g. `CCCL`, `LCCCL`, `CCCCCCL`).
- **Decision:** Implement `sample_poly2d()` and `sample_cubic_bezier()` in `src/bdd100k_perception/data/geometry.py` handling both conventions explicitly in pure NumPy.
- **Reason / Trade-offs:** Verified across all **93,711** polygons/polylines in `100k_val` (639,403 sampled vertices) with **0 parse errors**.

---

## ADR-005 — Repo Governance (`AGENTS.md` + `DECISIONS.md`) & Git Identity Normalization
- **Date:** 2026-12-16
- **Status:** Accepted
- **Context:** Earlier commits on `master` carried placeholder author/committer metadata (`YOLOv8 VisDrone Project <user@example.com>`). Also, project rules and architectural context needed clean separation so `AGENTS.md` stays concise.
- **Decision:**
  - Rewrote all 13 legacy commits to `Sanath <244988845+sanathadarshreddy00-source@users.noreply.github.com>` preserving original dates and tree contents, tagged `v1-legacy-segformer`.
  - Placed enforceable rules in `AGENTS.md` and evolving architectural decisions/measurements in `DECISIONS.md`.

---

## ADR-006 — Stage 1A Multi-Task Architecture (`ConvNeXt-Tiny + FPN`, 4 Tasks, `640×384`)
- **Date:** 2026-12-16
- **Status:** Accepted
- **Context:** Stage 1 moves beyond single-task SegFormer-B2 to jointly predict all four BDD100K static-frame tasks (`2D detection + trafficLightColor`, `drivable area`, `lane markings`, `19-class semantic segmentation`) while keeping Stage 3 ONNX/TensorRT FP16/INT8 deployment on the local RTX 3060 practical.
- **Decision:**
  1. **Input geometry (`384 × 640`, H×W):** Preserves native 16:9 aspect ratio (`1280×720 → 640×384`), divisible by 32, using fewer pixels (`245,760`) than v1's warped `512×512` (`262,144`). Native `720×1280` upsampling is used at evaluation time.
  2. **Backbone + Neck (`ConvNeXt-Tiny + FPN-256`):** Pure CNN (`7×7` depthwise convs + `LayerNorm`) returning `[C2, C3, C4, C5]` at strides `[4, 8, 16, 32]`, fused by a `GroupNorm` FPN neck (`256` channels, batch-size independent). Chosen over `SegFormer MiT-B2` for cleaner ONNX/TensorRT INT8 export, and over `ResNet-34` for wider spatial context and a more informative FP16 vs. INT8 sensitivity study. Modular backbone interface (`ResNet-34` supported as swap-in).
  3. **Four task heads:**
     - Three `DenseFPNHead`s (`P2..P5`) for `semantic_seg` (19 classes), `drivable_area` (3 classes: `background`, `direct`, `alternative`), and `lane_marking` (4 grouped classes: `background`, `lane_divider`, `road_curb`, `crosswalk` — collapsing ultra-rare subtypes like `double other` with 1 val instance).
     - One custom anchor-free FCOS-style `AnchorFreeDetHead` (`P3..P5`, strides `[8, 16, 32]`) predicting 10-class `cls`, `[l, t, r, b]` box regression, `centerness`, and 4-class `trafficLightColor` (`none`, `red`, `yellow`, `green`). Avoids Ultralytics coupling and keeps tensor contracts transparent for C++/TensorRT.
  4. **Heterogeneous Loss & Sampling:** Clamped Kendall uncertainty weighting (`log_var` in `[-4.0, 4.0]`) with strict sample masking (`has_det`, `has_drivable`, `has_lane`, `has_seg`) so absent tasks emit zero gradient and never update their `log_var`. `TaskBalancedBatchSampler` guarantees `seg_per_batch = 2` in every batch of 8 to counter the ~10.7:1 100K-to-10K label ratio.

---

## ADR-007 — Stage 1B Training, Full-State Resume & Native-Res Evaluation Contract
- **Date:** 2026-12-16
- **Status:** Accepted
- **Context:** Stage 1B implements the training and evaluation loop for `MultiTaskDrivingNet`. In v1, Colab disconnect recovery lost AdamW momentum and `GradScaler` state, validation downsampled ground-truth masks, and rare classes / domain slices were hidden behind a single mIoU.
- **Decision:**
  1. **Native-Resolution Evaluation (`evaluate_multitask`):** Upsample dense predictions and rescale decoded detection boxes to native `1280×720` targets before computing mIoU, mAP@0.50 / mAP@0.75, `trafficLightColor` accuracy, per-class tables, and `timeofday`/`weather`/`scene` slices.
  2. **Pure-NumPy Detection Evaluator:** Implement `DetectionEvaluator` (`box_iou_matrix` + all-point monotonic AP) in NumPy without `pycocotools` C-build dependencies for Windows/CI portability.
  3. **Optimizer & AMP Discipline:** Keep Kendall `log_vars` in a dedicated AdamW parameter group with `weight_decay = 0.0`; warmup + clamped cosine LR scheduler steps only when `GradScaler` did not skip an overflowed step.
  4. **Atomic Full-State Checkpoints:** Save `model`, `criterion` (`log_vars`), `optimizer`, `scheduler`, `scaler`, `epoch`, `global_step`, `best_score`, and `config` via temp-file replace (`weights/last.pt` and `weights/best.pt`), with optional Drive mirroring (`--mirror-dir`).

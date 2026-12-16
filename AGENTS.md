# AGENTS.md — Repository Rules

Repository-specific engineering rules for all coding agents working in this project.

## 1. Context & Documentation Split
- Read `DECISIONS.md` and `reports/stage0_dataset_audit.md` before modifying data loading, splits, models, losses, or evaluation.
- Keep `AGENTS.md` strictly for enforceable rules. Record architecture choices, rationale, measurements, and rejected alternatives as dated entries (`ADR-NNN`) in `DECISIONS.md`.

## 2. Collaboration & Scope
- The user designs the approach and drives stage order. State every design choice with its reason and wait for confirmation before starting a new stage.
- Never modify, move, or delete raw datasets (`bdd100k/`, `bdd100k_labels_release/`, `bdd100k_seg/`) or archived checkpoints (`archive/`).

## 3. Git Discipline
- Always commit under the user's global identity (`Sanath <244988845+sanathadarshreddy00-source@users.noreply.github.com>`). Never set placeholder repo-local `user.name` or `user.email`.
- Keep commits small, scoped, and atomic (`Stage N: ...`, `feat: ...`, `fix: ...`, `refactor: ...`, `test: ...`, `docs: ...`).
- Never push, force-push, or rewrite shared history unless the user explicitly asks.
- Never commit raw datasets, `data_index/*.sqlite`, `archive/`, `runs/`, weights (`*.pt`, `*.pth`, `*.onnx`, `*.engine`, `*.trt`), or scratch logs.

## 4. Code Architecture & Standards
- All reusable library code lives in `src/bdd100k_perception/`; `scripts/` are thin CLIs only.
- Never hardcode filesystem paths or class lists. Use `load_paths()` (`configs/paths.toml`, honoring `BDD100K_DATA_ROOT` for Colab/cloud portability) and `load_taxonomy()` (`configs/taxonomy.toml`).
- Maintain a single model and checkpoint contract across training, evaluation, visualization, and ONNX/TensorRT export — never bypass the model factory/wrapper.
- Keep core data, geometry, split, and metric modules lightweight and free of unnecessary GPU/ML framework imports where practical.

## 5. BDD100K Data & Evaluation Integrity
- Multi-task training must filter strictly on `multitask_split = 'train'`. Never leak `100k_val` or `10k_seg_val` stems into training (the 454 `seg_train ∩ 100k_val` overlap stems stay in `val`).
- Parse `poly2d` annotations exclusively through `sample_poly2d()` so cubic Bezier `'C'` segments and open vs. closed `types` conventions are preserved.
- Evaluate segmentation and drivable-area masks at native ground-truth resolution (upsample logits/predictions, never downsample ground-truth masks for final metrics).
- Always report per-class metrics (explicitly flagging rare or 0% classes such as `train`) and domain slices (`timeofday`, `weather`, `scene`) alongside aggregate scores.
- Save the effective merged config and fixed random seed for every training and evaluation run.

## 6. Tests & Checks (Required Before Commit)
- Every new module or bug fix requires fast, deterministic, CPU-only unit tests in `tests/` exercising the actual production code path (not legacy helpers).
- Run `pytest -v` after the final edit and confirm all tests pass with zero skipped or relaxed assertions.
- Re-run `python scripts/audit_dataset.py` (and `python scripts/build_index.py` if indexing/split/schema logic changed) whenever data, split, or geometry code changes.

## 7. Review Checklist (Required Before Finishing a Task)
- Inspect `git status` and `git diff --stat` to confirm no stray files, temp artifacts, or unintended edits.
- Audit specifically for silent ML bugs:
  - Empty optimizer parameter groups (e.g., library layer-naming changes like `segformer.encoder` vs. `stages`).
  - Aspect-ratio distortion or train/eval transform mismatches.
  - `GradScaler` / AMP / `scheduler.step()` ordering and step bounds.
  - Weighted-CE + focal probability distortion or GPU→CPU syncs inside loss loops.
  - Cross-split leakage between `100k` and `10k_seg`.
- Report limitations, failure modes, and unverified steps plainly — never overstate metrics or claim unverified checks passed.

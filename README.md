# BDD100K Semantic Segmentation — SegFormer

Config-driven semantic segmentation on the BDD100K driving dataset using **SegFormer-B2**.

**19 classes** · **7,000 / 1,000 / 2,000** official train/val/test · **512×512** · developed on **RTX 3060**, trained on **Google Colab T4**

---

## Summary

This project is an end-to-end segmentation pipeline: dataset verification, class-weight generation, training, evaluation (optional TTA), prediction visualization, and video inference. The training/eval stack is custom PyTorch + Hugging Face Transformers (not Ultralytics).

Local RTX 3060 was used to build and smoke-test the pipeline. Full SegFormer-B2 training at 512×512 was too resource-hungry for a reliable laptop run, so the **80-epoch baseline was offloaded to Google Colab (T4)** via `notebooks/bdd100k_colab_training.ipynb` and `configs/profile_colab_segformer.yaml`.

---

## Measured results

SegFormer-B2 baseline, 80 epochs, official BDD100K val set (`eval/metrics.txt`):

| Metric | Value |
|---|---:|
| **mIoU** | **54.70%** |
| **Pixel accuracy** | **91.31%** |

Strong classes include sky (94.5%), road (93.4%), car (88.4%), vegetation (84.1%), and building (81.7%). Rare classes remain weak — **train IoU is 0%** on this eval. Do not treat the result as balanced per-class performance.

These numbers exceed the original planning band of ~47–53% mIoU. Weights are gitignored; restore `best.pt` from your Colab/Drive run to re-evaluate without retraining.

---

## Architecture

- **Model:** SegFormer-B2 (`nvidia/mit-b2`, ~25M params)
- **Backbone:** Mix Transformer (MiT-B2), ImageNet-pretrained
- **Decoder:** lightweight All-MLP head (Hugging Face SegFormer)
- **Important detail:** SegFormer logits are 1/4 resolution; `segformer_forward()` bilinearly upsamples them to mask size before the loss

---

## Dataset

Official BDD100K semantic-segmentation splits (Cityscapes-compatible 19 classes, ignore index 255):

| Split | Images | File |
|---|---:|---|
| Train | 7,000 | `splits/train.txt` |
| Val | 1,000 | `splits/val.txt` |
| Test | 2,000 | `splits/test.txt` (inference only; no masks) |

Masks use the `_train_id.png` naming convention. Point `configs/paths.yaml` at your local `bdd100k_seg/` layout (dataset is not committed).

---

## Setup

```powershell
conda env create -f environment.yml
conda activate seg310
$env:PYTHONPATH = "$(Get-Location)"
```

---

## Quickstart

### Local pipeline check (RTX 3060)

```powershell
python scripts/01_verify_dataset.py
python scripts/02_explore_dataset.py
python scripts/03_prepare_dataset.py
python tools/generate_class_weights.py
python scripts/04_train.py --epochs 5 --no_wandb
```

For a lighter local model when SegFormer is too heavy:

```powershell
python scripts/04_train.py --model unet --profile configs/profile_local_unet.yaml --no_wandb
```

### Full SegFormer training (Colab T4)

1. Upload the project zip and `bdd100k_seg` data to Google Drive (`MyDrive/bdd100k_project/`).
2. Open `notebooks/bdd100k_colab_training.ipynb` on Colab with a **GPU (T4 or better)** runtime.
3. Run cells top to bottom (Drive mount → deps → data sync → train → copy artifacts back).

Equivalent CLI profile on a Linux GPU host:

```bash
python scripts/04_train.py --model segformer --profile configs/profile_colab_segformer.yaml
```

Colab profile defaults: **batch 4**, **workers 2**, **AMP on**, **TensorBoard off** (avoids TF+PyTorch GPU OOM), W&B optional.

### Evaluate / visualize

```powershell
python scripts/05_evaluate.py --weights runs/segment/<run>/weights/best.pt
python scripts/05_evaluate.py --weights runs/segment/<run>/weights/best.pt --tta
python scripts/06_visualize_predictions.py --weights runs/segment/<run>/weights/best.pt --n 16
python scripts/07_video_inference.py --weights runs/segment/<run>/weights/best.pt --video path/to/clip.mp4
```

---

## Canonical training config

Baseline (`configs/experiment_config.yaml` + Colab profile overrides):

| Setting | Value |
|---|---|
| Epochs | 80 |
| Image size | 512×512 |
| Batch size | 4 (Colab) / 2 (local default config) |
| Optimizer | AdamW, lr `6e-5`, weight decay `0.01` |
| Backbone LR multiplier | 0.1 |
| Scheduler | poly (power 0.9) |
| Loss | cross-entropy + median-frequency class weights |
| Seed | 42 |
| Checkpoint rule | best val mIoU → `best.pt` |

Documented experiment knobs (class weights on/off, Dice+Focal, Cityscapes-finetuned backbone, backbone LR sweeps) live in [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md).

---

## Project structure

```text
configs/          experiment, dataset, path, and Colab/UNet profiles
src/              data, models, engine, utils
scripts/          numbered pipeline (01–07)
tools/            class weights, ONNX export, directory record
tests/            CPU unit tests (dataset + metrics)
notebooks/        Colab training notebook
splits/           official train/val/test stem lists
eval/             measured metrics snapshot
runs/segment/     experiment outputs (weights gitignored)
```

---

## Reproducibility notes

**Included:** configs, splits, code, Colab notebook, `environment.yml`, `eval/metrics.txt`, tests.

**Not in git (by design):** raw BDD100K images/masks, `*.pt` weights, large run artifacts.

**Honest limits:** rare-class IoU can be near zero; clone-and-run needs the dataset and a restored checkpoint (or a full Colab retrain) to match the reported metrics exactly.

---

## License / data

Code in this repository is for portfolio/research use. BDD100K is subject to its own dataset license and must be obtained separately.

# BDD100K Semantic Segmentation — SegFormer

Semantic segmentation on the BDD100K driving dataset using SegFormer-B2 (Vision Transformer).

**19 classes** | **7,000 train / 1,000 val** | **512×512 input** | **RTX 3060**

---

## Architecture

- **Model**: SegFormer-B2 (`nvidia/mit-b2`, ~25M params)
- **Backbone**: Mix Transformer (MiT-B2) — hierarchical self-attention
- **Decoder**: Lightweight All-MLP head
- **Pretrained**: ImageNet backbone via HuggingFace `transformers`

---

## Setup

```powershell
conda env create -f environment.yml
conda activate seg310
$env:PYTHONPATH = "$(Get-Location)"
```

---

## Quickstart

```powershell
python scripts/01_verify_dataset.py
python scripts/02_explore_dataset.py
python scripts/03_prepare_dataset.py
python tools/generate_class_weights.py
python scripts/04_train.py --epochs 5 --no_wandb   # pipeline check
python scripts/04_train.py                          # full 80-epoch run
python scripts/05_evaluate.py --weights runs/segment/<run>/weights/best.pt
```

---

## Expected Results (SegFormer-B2, 80 epochs)

| Metric | Expected |
|---|---|
| mIoU | 47–53% |
| Pixel Accuracy | 90–93% |
| Road IoU | >87% |

---

## Project Structure

```
configs/          hyperparameters and dataset definition
src/              reusable modules (data, models, engine, utils)
scripts/          numbered pipeline scripts (01–07)
tools/            class weights, ONNX export, directory record
tests/            unit tests (no GPU required)
runs/segment/     all experiment outputs
splits/           train.txt / val.txt
```

See [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md) for full documentation.

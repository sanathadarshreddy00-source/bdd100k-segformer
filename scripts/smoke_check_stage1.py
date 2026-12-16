"""Real-data Stage 1A smoke check: 1 task-balanced batch through model + loss + backward."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from bdd100k_perception.config import load_paths, load_stage1_config, load_taxonomy
from bdd100k_perception.data.dataset import BDD100KMultiTaskDataset, multitask_collate_fn
from bdd100k_perception.data.sampler import TaskBalancedBatchSampler
from bdd100k_perception.data.transforms import MultiTaskTransform
from bdd100k_perception.losses.multitask import MultiTaskLoss
from bdd100k_perception.models.factory import build_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1A real-data 1-batch smoke check.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seg-per-batch", type=int, default=1)
    parser.add_argument("--pretrained", action="store_true", help="Download pretrained backbone weights.")
    args = parser.parse_args()

    paths = load_paths(project_root=_ROOT)
    taxonomy = load_taxonomy(project_root=_ROOT)
    cfg = load_stage1_config(project_root=_ROOT)
    cfg["model"]["pretrained"] = bool(args.pretrained)

    image_hw = tuple(cfg["data"]["image_size"])
    transform = MultiTaskTransform(target_hw=image_hw, is_train=True, seed=cfg["training"]["seed"])
    dataset = BDD100KMultiTaskDataset(
        paths=paths,
        taxonomy=taxonomy,
        split="train",
        transform=transform,
        lane_thickness=cfg["data"]["lane_thickness"],
        bezier_steps=cfg["data"]["bezier_steps"],
    )
    sampler = TaskBalancedBatchSampler(
        dataset.has_seg_flags,
        dataset.has_100k_flags,
        batch_size=args.batch_size,
        seg_per_batch=args.seg_per_batch,
        seed=cfg["training"]["seed"],
    )
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=multitask_collate_fn)
    batch = next(iter(loader))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg, taxonomy).to(device)
    criterion = MultiTaskLoss(cfg, taxonomy).to(device)

    images = batch["image"].to(device)
    outputs = model(images)
    loss_dict = criterion(outputs, batch)
    loss_dict["total"].backward()

    bb_params, head_params = model.named_parameters_grouped()
    bb_grad = sum(float(p.grad.detach().norm()) for p in bb_params if p.grad is not None)
    head_grad = sum(float(p.grad.detach().norm()) for p in head_params if p.grad is not None)

    print(f"Device       : {device}")
    print(f"Batch stems  : {batch['stems']}")
    print(f"has_seg      : {batch['has_seg'].tolist()} | has_det: {batch['has_det'].tolist()}")
    print(f"Image shape  : {tuple(images.shape)}")
    print(
        f"Outputs      : seg={tuple(outputs['seg'].shape)}, "
        f"drivable={tuple(outputs['drivable'].shape)}, "
        f"lane={tuple(outputs['lane'].shape)}, "
        f"det_levels={[tuple(t.shape) for t in outputs['det']['cls_logits']]}"
    )
    print(
        f"Losses       : total={loss_dict['total'].item():.4f} | "
        f"det={loss_dict['det'].item():.4f}, "
        f"drivable={loss_dict['drivable'].item():.4f}, "
        f"lane={loss_dict['lane'].item():.4f}, "
        f"seg={loss_dict['seg'].item():.4f}"
    )
    print(f"Grad norm sum: backbone={bb_grad:.4f}, heads={head_grad:.4f}")


if __name__ == "__main__":
    main()

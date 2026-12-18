"""Thin CLI to render 4-head qualitative prediction panels for a trained checkpoint."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from bdd100k_perception.config import load_paths, load_stage1_config, load_taxonomy
from bdd100k_perception.data.dataset import BDD100KMultiTaskDataset, multitask_collate_fn
from bdd100k_perception.data.transforms import MultiTaskTransform
from bdd100k_perception.engine.checkpoint import load_checkpoint
from bdd100k_perception.eval.visualize import denormalize_image, render_multitask_panel
from bdd100k_perception.models.factory import build_model
from bdd100k_perception.models.heads import decode_detections


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Render 4-head prediction panels on BDD100K.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--split-column", type=str, default="multitask_split")
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--score-thresh", type=float, default=0.30)
    parser.add_argument("--nms-thresh", type=float, default=0.50)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    paths = load_paths(project_root=_ROOT)
    taxonomy = load_taxonomy(project_root=_ROOT)

    raw_ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = raw_ckpt.get("config") or load_stage1_config(project_root=_ROOT)
    cfg["model"]["pretrained"] = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg, taxonomy).to(device)
    load_checkpoint(args.checkpoint, model, map_location=device)
    model.eval()

    image_hw = tuple(cfg["data"]["image_size"])
    ds = BDD100KMultiTaskDataset(
        paths=paths,
        taxonomy=taxonomy,
        split=args.split,
        split_column=args.split_column,
        transform=MultiTaskTransform(target_hw=image_hw, is_train=False),
        lane_thickness=int(cfg["data"]["lane_thickness"]),
        bezier_steps=int(cfg["data"]["bezier_steps"]),
        limit=args.n,
        order="interleaved",
    )
    loader = DataLoader(ds, batch_size=min(args.n, 4), shuffle=False, collate_fn=multitask_collate_fn)

    out_dir = (args.output_dir or (args.checkpoint.resolve().parent.parent / "visualizations")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    panels: list[np.ndarray] = []
    for batch in loader:
        images = batch["image"].to(device)
        outputs = model(images)
        det_preds = decode_detections(
            outputs["det"],
            score_thresh=args.score_thresh,
            nms_thresh=args.nms_thresh,
            image_hw=image_hw,
        )
        seg_preds = outputs["seg"].argmax(dim=1).cpu().numpy()
        drv_preds = outputs["drivable"].argmax(dim=1).cpu().numpy()
        lane_preds = outputs["lane"].argmax(dim=1).cpu().numpy()

        for i, stem in enumerate(batch["stems"]):
            rgb = denormalize_image(batch["image"][i])
            panel = render_multitask_panel(
                rgb,
                seg_preds[i],
                drv_preds[i],
                lane_preds[i],
                det_preds[i],
                taxonomy,
                stem=stem,
            )
            panels.append(panel)
            out_file = out_dir / f"{stem}_panel.png"
            cv2.imwrite(str(out_file), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

    if panels:
        grid = np.vstack(panels[: min(len(panels), 4)])
        grid_path = out_dir / "overview_grid.png"
        cv2.imwrite(str(grid_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
        print(f"Saved {len(panels)} panels and {grid_path}")


if __name__ == "__main__":
    main()

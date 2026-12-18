"""Thin CLI to evaluate a trained multi-task checkpoint at native resolution."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from bdd100k_perception.config import load_paths, load_stage1_config, load_taxonomy
from bdd100k_perception.data.dataset import BDD100KMultiTaskDataset, multitask_collate_fn
from bdd100k_perception.data.transforms import MultiTaskTransform
from bdd100k_perception.engine.checkpoint import load_checkpoint
from bdd100k_perception.eval.evaluator import (
    evaluate_multitask,
    format_eval_markdown,
    sanitize_metrics_for_json,
)
from bdd100k_perception.models.factory import build_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a BDD100K multi-task checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to best.pt or last.pt.")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--split-column", type=str, default="multitask_split")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--score-thresh", type=float, default=0.25)
    parser.add_argument("--nms-thresh", type=float, default=0.5)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-native", action="store_true")
    args = parser.parse_args()

    paths = load_paths(project_root=_ROOT)
    taxonomy = load_taxonomy(project_root=_ROOT)

    raw_ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = raw_ckpt.get("config") or load_stage1_config(project_root=_ROOT)
    cfg["model"]["pretrained"] = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg, taxonomy).to(device)
    load_checkpoint(args.checkpoint, model, map_location=device)

    image_hw = tuple(cfg["data"]["image_size"])
    val_ds = BDD100KMultiTaskDataset(
        paths=paths,
        taxonomy=taxonomy,
        split=args.split,
        split_column=args.split_column,
        transform=MultiTaskTransform(target_hw=image_hw, is_train=False),
        lane_thickness=int(cfg["data"]["lane_thickness"]),
        bezier_steps=int(cfg["data"]["bezier_steps"]),
        return_native_masks=not args.no_native,
        order="interleaved",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=multitask_collate_fn,
    )

    results = evaluate_multitask(
        model=model,
        loader=val_loader,
        taxonomy=taxonomy,
        device=device,
        native_resolution=not args.no_native,
        score_thresh=args.score_thresh,
        nms_thresh=args.nms_thresh,
        max_batches=args.max_batches,
        use_amp=not args.no_amp,
    )

    out_dir = (args.output_dir or (args.checkpoint.resolve().parent.parent / "eval")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "eval_metrics.json"
    md_path = out_dir / "eval_summary.md"

    json_path.write_text(
        json.dumps(sanitize_metrics_for_json(results), indent=2), encoding="utf-8"
    )
    md_text = format_eval_markdown(results, taxonomy=taxonomy)
    md_path.write_text(md_text, encoding="utf-8")

    print(md_text)
    print(f"Saved: {json_path}")
    print(f"Saved: {md_path}")


if __name__ == "__main__":
    main()

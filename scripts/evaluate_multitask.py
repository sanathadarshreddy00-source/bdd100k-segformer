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
from bdd100k_perception.engine.hardware import configure_cuda_backend, detect_hardware_profile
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
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--prefetch-factor", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--score-thresh", type=float, default=0.25)
    parser.add_argument("--nms-thresh", type=float, default=0.5)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--precision", type=str, choices=("bf16", "fp16", "fp32"), default=None)
    parser.add_argument("--auto-hardware", action="store_true")
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-native", action="store_true")
    args = parser.parse_args()

    paths = load_paths(project_root=_ROOT)
    taxonomy = load_taxonomy(project_root=_ROOT)

    raw_ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = raw_ckpt.get("config") or load_stage1_config(project_root=_ROOT)
    cfg["model"]["pretrained"] = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hw_profile = detect_hardware_profile(device)
    configure_cuda_backend(hw_profile)

    batch_size = (
        args.batch_size
        if args.batch_size is not None
        else (hw_profile.val_batch_size if args.auto_hardware else 8)
    )
    workers = (
        args.workers
        if args.workers is not None
        else (hw_profile.val_workers if args.auto_hardware else 0)
    )
    prefetch_factor = (
        args.prefetch_factor
        if args.prefetch_factor is not None
        else (hw_profile.val_prefetch_factor if args.auto_hardware else 2)
    )
    if args.no_amp:
        precision = "fp32"
    elif args.precision is not None:
        precision = args.precision
    elif args.auto_hardware:
        precision = hw_profile.precision
    else:
        precision = cfg.get("training", {}).get("precision")
    channels_last = bool(
        (args.channels_last or (args.auto_hardware and hw_profile.channels_last))
        and device.type == "cuda"
    )

    model = build_model(cfg, taxonomy).to(device)
    load_checkpoint(args.checkpoint, model, map_location=device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)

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
    loader_kw = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": workers,
        "pin_memory": (device.type == "cuda"),
        "persistent_workers": (workers > 0),
        "collate_fn": multitask_collate_fn,
    }
    if workers > 0:
        loader_kw["prefetch_factor"] = prefetch_factor
    val_loader = DataLoader(val_ds, **loader_kw)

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
        precision=precision,
        channels_last=channels_last,
        show_progress=not args.no_progress,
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

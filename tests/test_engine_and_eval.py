"""Unit tests for optimizer/scheduler, fit/resume checkpointing, and native-res evaluator."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from bdd100k_perception.config import DatasetPaths, load_stage1_config, load_taxonomy
from bdd100k_perception.data.dataset import BDD100KMultiTaskDataset, multitask_collate_fn
from bdd100k_perception.data.indexing import build_unified_index
from bdd100k_perception.data.sampler import TaskBalancedBatchSampler
from bdd100k_perception.data.transforms import MultiTaskTransform
from bdd100k_perception.engine.checkpoint import load_checkpoint
from bdd100k_perception.engine.trainer import build_optimizer, build_scheduler, fit
from bdd100k_perception.eval.evaluator import (
    evaluate_multitask,
    format_eval_markdown,
    sanitize_metrics_for_json,
)
from bdd100k_perception.losses.multitask import MultiTaskLoss
from bdd100k_perception.models.factory import build_model


def _write_img(path: Path, h: int = 96, w: int = 160) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((h, w, 3), 110, dtype=np.uint8))


def _write_mask(path: Path, val: int, h: int = 96, w: int = 160) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((h, w), val, dtype=np.uint8))


def _make_tiny_dataset(tmp_path: Path) -> DatasetPaths:
    img_100k = tmp_path / "100k"
    lbl_100k = tmp_path / "labels"
    seg_10k = tmp_path / "seg"
    lbl_100k.mkdir(parents=True, exist_ok=True)

    train_records = []
    for i in range(4):
        stem = f"tr_k_{i}"
        _write_img(img_100k / "train" / "trainA" / f"{stem}.jpg")
        train_records.append(
            {
                "name": f"{stem}.jpg",
                "attributes": {"weather": "clear", "scene": "city street", "timeofday": "daytime"},
                "labels": [
                    {
                        "category": "car",
                        "attributes": {"occluded": False, "truncated": False, "trafficLightColor": "none"},
                        "box2d": {"x1": 20.0, "y1": 20.0, "x2": 70.0, "y2": 60.0},
                    },
                    {
                        "category": "drivable area",
                        "attributes": {"areaType": "direct"},
                        "poly2d": [{"vertices": [[10, 50], [150, 50], [150, 90], [10, 50]], "types": "LLLL", "closed": True}],
                    },
                    {
                        "category": "lane",
                        "attributes": {"laneType": "single white", "laneStyle": "solid", "laneDirection": "parallel"},
                        "poly2d": [{"vertices": [[20, 40], [120, 80]], "types": "LL", "closed": False}],
                    },
                ],
            }
        )

    for i in range(2):
        stem = f"tr_seg_{i}"
        _write_img(seg_10k / "images" / "train" / f"{stem}.jpg")
        _write_mask(seg_10k / "labels" / "train" / f"{stem}_train_id.png", val=0)

    val_records = []
    domains = [
        ("clear", "city street", "daytime"),
        ("rainy", "highway", "night"),
    ]
    for i, (wth, scn, tod) in enumerate(domains):
        stem = f"va_{i}"
        _write_img(img_100k / "val" / f"{stem}.jpg")
        _write_img(seg_10k / "images" / "val" / f"{stem}.jpg")
        _write_mask(seg_10k / "labels" / "val" / f"{stem}_train_id.png", val=0 if i == 0 else 13)
        val_records.append(
            {
                "name": f"{stem}.jpg",
                "attributes": {"weather": wth, "scene": scn, "timeofday": tod},
                "labels": [
                    {
                        "category": "traffic light",
                        "attributes": {"occluded": False, "truncated": False, "trafficLightColor": "red"},
                        "box2d": {"x1": 30.0, "y1": 10.0, "x2": 50.0, "y2": 30.0},
                    },
                    {
                        "category": "drivable area",
                        "attributes": {"areaType": "direct"},
                        "poly2d": [{"vertices": [[10, 50], [150, 50], [150, 90], [10, 50]], "types": "LLLL", "closed": True}],
                    },
                    {
                        "category": "lane",
                        "attributes": {"laneType": "road curb", "laneStyle": "solid", "laneDirection": "parallel"},
                        "poly2d": [{"vertices": [[15, 30], [140, 85]], "types": "LL", "closed": False}],
                    },
                ],
            }
        )

    (lbl_100k / "bdd100k_labels_images_train.json").write_text(json.dumps(train_records), encoding="utf-8")
    (lbl_100k / "bdd100k_labels_images_val.json").write_text(json.dumps(val_records), encoding="utf-8")

    ds_paths = DatasetPaths(
        project_root=tmp_path,
        images_100k_root=img_100k,
        labels_100k_dir=lbl_100k,
        labels_100k_train=lbl_100k / "bdd100k_labels_images_train.json",
        labels_100k_val=lbl_100k / "bdd100k_labels_images_val.json",
        seg_10k_root=seg_10k,
        index_db=tmp_path / "data_index" / "bdd100k.sqlite",
        reports_dir=tmp_path / "reports",
        runs_dir=tmp_path / "runs",
    )
    build_unified_index(ds_paths)
    return ds_paths


def test_optimizer_and_scheduler_contracts():
    cfg = load_stage1_config()
    cfg["model"]["pretrained"] = False
    cfg["training"]["warmup_ratio"] = 0.2
    cfg["training"]["min_lr_ratio"] = 0.05
    taxonomy = load_taxonomy()

    model = build_model(cfg, taxonomy)
    criterion = MultiTaskLoss(cfg, taxonomy)
    optimizer = build_optimizer(model, criterion, cfg)

    assert len(optimizer.param_groups) == 3
    assert optimizer.param_groups[0]["name"] == "backbone"
    assert optimizer.param_groups[1]["name"] == "heads"
    assert optimizer.param_groups[2]["name"] == "loss_weights"
    assert optimizer.param_groups[2]["weight_decay"] == 0.0

    sched = build_scheduler(optimizer, cfg, total_steps=10)
    base_head_lr = float(cfg["training"]["lr"])
    # Step 0 should already be positive (1/2 of warmup -> 0.5 * base_lr)
    assert abs(optimizer.param_groups[1]["lr"] - 0.5 * base_head_lr) < 1e-10
    for _ in range(15):
        optimizer.step()
        sched.step()
    # Clamped beyond total_steps at min_lr_ratio
    assert abs(optimizer.param_groups[1]["lr"] - 0.05 * base_head_lr) < 1e-10


def test_fit_resume_and_native_domain_evaluation(tmp_path: Path):
    ds_paths = _make_tiny_dataset(tmp_path)
    taxonomy = load_taxonomy()
    cfg = load_stage1_config()
    cfg["model"]["pretrained"] = False
    cfg["model"]["backbone"] = "resnet34"
    cfg["data"]["image_size"] = [64, 128]
    cfg["training"]["epochs"] = 1
    cfg["training"]["amp"] = False

    train_ds = BDD100KMultiTaskDataset(
        ds_paths,
        taxonomy,
        split="train",
        transform=MultiTaskTransform(target_hw=(64, 128), is_train=True, seed=42),
        lane_thickness=2,
    )
    val_ds = BDD100KMultiTaskDataset(
        ds_paths,
        taxonomy,
        split="val",
        transform=MultiTaskTransform(target_hw=(64, 128), is_train=False),
        lane_thickness=2,
        return_native_masks=True,
    )
    sampler = TaskBalancedBatchSampler(
        train_ds.has_seg_flags, train_ds.has_100k_flags, batch_size=3, seg_per_batch=1, seed=42
    )
    train_loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=multitask_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=2, shuffle=False, collate_fn=multitask_collate_fn)

    device = torch.device("cpu")
    model = build_model(cfg, taxonomy).to(device)
    criterion = MultiTaskLoss(cfg, taxonomy).to(device)
    run_dir = tmp_path / "run1"
    mirror_dir = tmp_path / "mirror"

    res1 = fit(
        model,
        criterion,
        train_loader,
        val_loader,
        taxonomy,
        cfg,
        run_dir,
        device,
        mirror_dir=mirror_dir,
        log_interval=0,
    )
    assert len(res1["history"]) == 1
    assert (run_dir / "weights" / "best.pt").is_file()
    assert (run_dir / "weights" / "last.pt").is_file()
    assert (run_dir / "effective_config.json").is_file()
    assert (mirror_dir / "weights" / "best.pt").is_file()

    # Resume for epoch 2
    cfg["training"]["epochs"] = 2
    model2 = build_model(cfg, taxonomy).to(device)
    criterion2 = MultiTaskLoss(cfg, taxonomy).to(device)
    res2 = fit(
        model2,
        criterion2,
        train_loader,
        val_loader,
        taxonomy,
        cfg,
        run_dir,
        device,
        resume_path=run_dir / "weights" / "last.pt",
        log_interval=0,
    )
    assert len(res2["history"]) == 1
    assert res2["history"][0]["epoch"] == 2
    assert res2["history"][0]["global_step"] == 4  # 2 batches/epoch * 2 epochs

    # Reload best checkpoint and verify native-resolution evaluation + domain slices + JSON sanitization
    model_eval = build_model(cfg, taxonomy).to(device)
    ckpt_meta = load_checkpoint(run_dir / "weights" / "best.pt", model_eval, map_location=device)
    assert ckpt_meta["epoch"] in (1, 2)

    ev = evaluate_multitask(
        model_eval, val_loader, taxonomy, device, native_resolution=True, score_thresh=0.05
    )
    assert ev["n_images"] == 2
    assert ev["native_resolution"] is True
    assert set(ev["domains"]["timeofday"].keys()) == {"daytime", "night"}
    assert set(ev["domains"]["weather"].keys()) == {"clear", "rainy"}
    assert set(ev["domains"]["scene"].keys()) == {"city street", "highway"}

    sanitized = sanitize_metrics_for_json(ev)
    json_str = json.dumps(sanitized, allow_nan=False)
    assert len(json_str) > 100
    md = format_eval_markdown(ev, taxonomy=taxonomy)
    assert "## Domain Slice: `timeofday`" in md

"""Unit tests for BDD100KMultiTaskDataset, collate_fn, and TaskBalancedBatchSampler."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from bdd100k_perception.config import DatasetPaths, load_taxonomy
from bdd100k_perception.data.dataset import BDD100KMultiTaskDataset, multitask_collate_fn
from bdd100k_perception.data.indexing import build_unified_index
from bdd100k_perception.data.sampler import TaskBalancedBatchSampler
from bdd100k_perception.data.transforms import MultiTaskTransform


def _save_jpg(path: Path, h: int = 36, w: int = 64) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((h, w, 3), 120, dtype=np.uint8)
    cv2.imwrite(str(path), img)


def _save_mask(path: Path, val: int, h: int = 36, w: int = 64) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mask = np.full((h, w), val, dtype=np.uint8)
    cv2.imwrite(str(path), mask)


def _make_synthetic_bdd(tmp_path: Path) -> DatasetPaths:
    img_100k = tmp_path / "100k"
    lbl_100k = tmp_path / "labels"
    seg_10k = tmp_path / "seg"
    lbl_100k.mkdir(parents=True, exist_ok=True)

    train_records = []
    # 6 100K-only train stems
    for i in range(6):
        stem = f"tr_100k_{i}"
        _save_jpg(img_100k / "train" / "trainA" / f"{stem}.jpg")
        train_records.append(
            {
                "name": f"{stem}.jpg",
                "attributes": {"weather": "clear", "scene": "city street", "timeofday": "daytime"},
                "labels": [
                    {
                        "category": "car",
                        "attributes": {"occluded": False, "truncated": False, "trafficLightColor": "none"},
                        "box2d": {"x1": 4.0, "y1": 4.0, "x2": 28.0, "y2": 24.0},
                    },
                    {
                        "category": "drivable area",
                        "attributes": {"areaType": "direct"},
                        "poly2d": [{"vertices": [[2, 20], [60, 20], [60, 34], [2, 20]], "types": "LLLL", "closed": True}],
                    },
                    {
                        "category": "lane",
                        "attributes": {"laneType": "single white", "laneStyle": "solid", "laneDirection": "parallel"},
                        "poly2d": [{"vertices": [[10, 10], [50, 30]], "types": "LL", "closed": False}],
                    },
                ],
            }
        )

    # 2 seg-only train stems + 1 all-4-task train stem
    for i in range(2):
        stem = f"tr_seg_{i}"
        _save_jpg(seg_10k / "images" / "train" / f"{stem}.jpg")
        _save_mask(seg_10k / "labels" / "train" / f"{stem}_train_id.png", val=0)

    _save_jpg(img_100k / "train" / "trainB" / "tr_all4.jpg")
    _save_jpg(seg_10k / "images" / "train" / "tr_all4.jpg")
    _save_mask(seg_10k / "labels" / "train" / "tr_all4_train_id.png", val=13)
    train_records.append(
        {
            "name": "tr_all4.jpg",
            "attributes": {"weather": "rainy", "scene": "highway", "timeofday": "night"},
            "labels": [
                {
                    "category": "traffic light",
                    "attributes": {"occluded": False, "truncated": False, "trafficLightColor": "green"},
                    "box2d": {"x1": 10.0, "y1": 2.0, "x2": 24.0, "y2": 18.0},
                }
            ],
        }
    )

    # Leakage stem: in seg_train AND 100k_val -> must stay out of train!
    _save_jpg(img_100k / "val" / "leak_overlap.jpg")
    _save_jpg(seg_10k / "images" / "train" / "leak_overlap.jpg")
    _save_mask(seg_10k / "labels" / "train" / "leak_overlap_train_id.png", val=2)
    val_records = [
        {
            "name": "leak_overlap.jpg",
            "attributes": {"weather": "overcast", "scene": "residential", "timeofday": "dawn/dusk"},
            "labels": [],
        }
    ]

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


def test_multitask_dataset_filters_train_without_leakage_and_collates(tmp_path: Path):
    ds_paths = _make_synthetic_bdd(tmp_path)
    taxonomy = load_taxonomy()
    tf = MultiTaskTransform(target_hw=(64, 128), is_train=False)

    train_ds = BDD100KMultiTaskDataset(ds_paths, taxonomy, split="train", transform=tf, lane_thickness=2)
    stems = {s.stem for s in train_ds.samples}
    assert "leak_overlap" not in stems
    assert len(train_ds) == 9  # 6 100k-only + 2 seg-only + 1 all4

    samples = [train_ds[i] for i in range(len(train_ds))]
    batch = multitask_collate_fn(samples)
    assert batch["image"].shape == (9, 3, 64, 128)
    assert batch["seg_mask"].shape == (9, 64, 128)
    assert batch["drivable_mask"].shape == (9, 64, 128)
    assert batch["lane_mask"].shape == (9, 64, 128)
    assert batch["has_seg"].sum().item() == 3
    assert batch["has_det"].sum().item() == 7

    # Check seg-only sample carries ignore_index 255 for seg? No, seg-only has valid seg mask, false 100k flags
    seg_only_idx = next(i for i, st in enumerate(batch["stems"]) if st == "tr_seg_0")
    assert not batch["has_det"][seg_only_idx]
    assert not batch["has_drivable"][seg_only_idx]
    assert not batch["has_lane"][seg_only_idx]
    assert batch["has_seg"][seg_only_idx]

    # Check 100K-only sample carries seg ignore_index=255 everywhere
    k100_idx = next(i for i, st in enumerate(batch["stems"]) if st == "tr_100k_0")
    assert not batch["has_seg"][k100_idx]
    assert torch.all(batch["seg_mask"][k100_idx] == 255)


def test_task_balanced_batch_sampler_guarantees_seg_and_determinism(tmp_path: Path):
    ds_paths = _make_synthetic_bdd(tmp_path)
    taxonomy = load_taxonomy()
    train_ds = BDD100KMultiTaskDataset(ds_paths, taxonomy, split="train")

    sampler_a = TaskBalancedBatchSampler(
        train_ds.has_seg_flags, train_ds.has_100k_flags, batch_size=4, seg_per_batch=1, seed=42
    )
    sampler_b = TaskBalancedBatchSampler(
        train_ds.has_seg_flags, train_ds.has_100k_flags, batch_size=4, seg_per_batch=1, seed=42
    )
    sampler_a.set_epoch(3)
    sampler_b.set_epoch(3)
    batches_a = list(sampler_a)
    batches_b = list(sampler_b)
    assert batches_a == batches_b
    assert len(batches_a) == 2  # 6 non-seg 100k / 3 per batch = 2 batches
    for b in batches_a:
        assert len(b) == 4
        seg_count = sum(1 for idx in b if train_ds.has_seg_flags[idx])
        assert seg_count == 1


def test_dataset_interleaved_order_is_deterministic_and_complete(tmp_path: Path):
    ds_paths = _make_synthetic_bdd(tmp_path)
    taxonomy = load_taxonomy()

    ds_stem = BDD100KMultiTaskDataset(ds_paths, taxonomy, split="train", order="stem")
    ds_inter_a = BDD100KMultiTaskDataset(ds_paths, taxonomy, split="train", order="interleaved")
    ds_inter_b = BDD100KMultiTaskDataset(ds_paths, taxonomy, split="train", order="interleaved")

    stems_stem = [s.stem for s in ds_stem.samples]
    stems_a = [s.stem for s in ds_inter_a.samples]
    stems_b = [s.stem for s in ds_inter_b.samples]

    assert stems_a == stems_b
    assert set(stems_a) == set(stems_stem)
    assert stems_a != stems_stem

    # Limit with interleaved returns a slice of the interleaved list
    ds_lim = BDD100KMultiTaskDataset(ds_paths, taxonomy, split="train", order="interleaved", limit=4)
    assert [s.stem for s in ds_lim.samples] == stems_a[:4]

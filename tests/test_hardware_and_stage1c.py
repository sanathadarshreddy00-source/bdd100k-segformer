"""CPU-only unit tests for hardware profiling, Stage 1C upgrades, and GPU metrics."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from bdd100k_perception.config import load_stage1_config, load_taxonomy
from bdd100k_perception.data.rasterize import rasterize_drivable, rasterize_lanes
from bdd100k_perception.data.transforms import MultiTaskTransform
from bdd100k_perception.engine.checkpoint import load_checkpoint, save_checkpoint
from bdd100k_perception.engine.hardware import select_hardware_profile
from bdd100k_perception.eval.detection_metrics import DetectionEvaluator
from bdd100k_perception.eval.evaluator import update_confusion_matrix_torch
from bdd100k_perception.eval.metrics import make_confusion_matrix, update_confusion_matrix
from bdd100k_perception.losses.multitask import MultiTaskLoss
from bdd100k_perception.models.factory import build_model
from bdd100k_perception.models.heads import decode_detections

_ROOT = Path(__file__).resolve().parents[1]


def test_select_hardware_profile_tiers() -> None:
    cpu = select_hardware_profile(
        device_name="CPU",
        vram_gb=0.0,
        compute_capability=(0, 0),
        cpu_count=4,
        has_cuda=False,
    )
    assert cpu.precision == "fp32"
    assert cpu.batch_size == 4
    assert cpu.channels_last is False
    assert cpu.compile_model is False

    t4 = select_hardware_profile(
        device_name="Tesla T4",
        vram_gb=15.0,
        compute_capability=(7, 5),
        cpu_count=2,
        bf16_supported=False,
        has_cuda=True,
        system_ram_gb=12.7,
    )
    assert t4.precision == "fp16"
    assert t4.use_tf32 is False
    assert t4.batch_size == 8
    assert t4.val_batch_size == 8
    assert t4.num_workers == 2
    assert t4.val_workers == 2
    assert math.isclose(t4.lr_scale, 1.0, rel_tol=1e-4)
    assert t4.compile_model is False

    l4 = select_hardware_profile(
        device_name="NVIDIA L4",
        vram_gb=22.5,
        compute_capability=(8, 9),
        cpu_count=8,
        bf16_supported=True,
        has_cuda=True,
        system_ram_gb=53.0,
    )
    assert l4.precision == "bf16"
    assert l4.use_tf32 is True
    assert l4.batch_size == 16
    assert l4.val_batch_size == 24
    assert l4.num_workers == 6
    assert l4.val_workers == 4
    assert math.isclose(l4.lr_scale, math.sqrt(2.0), rel_tol=1e-3)
    assert l4.compile_model is True
    assert l4.prefetch_factor == 2

    a100_40 = select_hardware_profile(
        device_name="NVIDIA A100-SXM4-40GB",
        vram_gb=39.6,
        compute_capability=(8, 0),
        cpu_count=12,
        bf16_supported=True,
        has_cuda=True,
        system_ram_gb=83.5,
    )
    assert a100_40.batch_size == 24
    assert a100_40.val_batch_size == 32
    assert a100_40.num_workers == 8
    assert a100_40.val_workers == 4
    assert a100_40.prefetch_factor == 3
    assert a100_40.val_prefetch_factor == 2

    a100_80 = select_hardware_profile(
        device_name="NVIDIA A100-SXM4-80GB",
        vram_gb=79.2,
        compute_capability=(8, 0),
        cpu_count=12,
        bf16_supported=True,
        has_cuda=True,
        system_ram_gb=160.0,
    )
    assert a100_80.batch_size == 32
    assert a100_80.val_batch_size == 32
    assert a100_80.lr_scale == 2.0


def test_select_hardware_profile_ram_caps() -> None:
    base_kw = dict(
        device_name="NVIDIA A100-SXM4-40GB",
        vram_gb=39.6,
        compute_capability=(8, 0),
        cpu_count=12,
        bf16_supported=True,
        has_cuda=True,
    )
    r12 = select_hardware_profile(system_ram_gb=12.0, **base_kw)
    assert (r12.num_workers, r12.val_workers, r12.prefetch_factor, r12.val_batch_size) == (2, 2, 2, 8)
    assert r12.batch_size == 24  # training batch_size remains VRAM-driven

    r24 = select_hardware_profile(system_ram_gb=24.0, **base_kw)
    assert (r24.num_workers, r24.val_workers, r24.prefetch_factor, r24.val_batch_size) == (4, 2, 2, 16)

    r50 = select_hardware_profile(system_ram_gb=50.0, **base_kw)
    assert (r50.num_workers, r50.val_workers, r50.prefetch_factor, r50.val_batch_size) == (6, 4, 2, 24)

    r80 = select_hardware_profile(system_ram_gb=80.0, **base_kw)
    assert (r80.num_workers, r80.val_workers, r80.prefetch_factor, r80.val_batch_size) == (8, 4, 3, 32)
    assert r80.val_prefetch_factor == 2


def test_uint8_masks_through_loss_and_confusion_matrix() -> None:
    img = np.full((64, 96, 3), 100, dtype=np.uint8)
    seg = np.full((64, 96), 255, dtype=np.uint8)
    seg[10:40, 20:60] = 5
    drv = np.zeros((64, 96), dtype=np.uint8)
    drv[30:60, 10:70] = 1
    lane = np.zeros((64, 96), dtype=np.uint8)
    lane[20:50, 40:44] = 2

    tf = MultiTaskTransform(target_hw=(64, 96), is_train=False)
    sample = tf(
        img,
        seg,
        drv,
        lane,
        np.zeros((0, 4), dtype=np.float32),
        np.zeros((0,), dtype=np.int64),
        np.zeros((0,), dtype=np.int64),
    )
    assert sample["seg_mask"].dtype == torch.uint8
    assert sample["drivable_mask"].dtype == torch.uint8
    assert sample["lane_mask"].dtype == torch.uint8

    # Confusion matrix matches identically for uint8 vs int64 (including ignore_index=255)
    preds = torch.randint(0, 19, (1, 64, 96), dtype=torch.int64)
    cm_u8 = torch.zeros((19, 19), dtype=torch.int64)
    cm_i64 = torch.zeros((19, 19), dtype=torch.int64)
    update_confusion_matrix_torch(cm_u8, preds, sample["seg_mask"].unsqueeze(0), 19, 255)
    update_confusion_matrix_torch(cm_i64, preds, sample["seg_mask"].unsqueeze(0).long(), 19, 255)
    assert torch.equal(cm_u8, cm_i64)
    assert int(cm_u8.sum().item()) == 30 * 40

    # MultiTaskLoss matches identically for uint8 vs int64 targets
    taxonomy = load_taxonomy(project_root=_ROOT)
    cfg = load_stage1_config(_ROOT / "configs" / "stage1c_multitask.toml", project_root=_ROOT)
    criterion = MultiTaskLoss(cfg, taxonomy)
    torch.manual_seed(0)
    outputs = {
        "seg": torch.randn(1, 19, 64, 96),
        "drivable": torch.randn(1, 3, 64, 96),
        "lane": torch.randn(1, 4, 64, 96),
        "det": {
            "cls_logits": [torch.randn(1, 10, 8, 12)],
            "box_reg": [torch.rand(1, 4, 8, 12)],
            "centerness": [torch.randn(1, 1, 8, 12)],
            "tl_color_logits": [torch.randn(1, 4, 8, 12)],
        },
    }
    base_batch = {
        "boxes": [torch.zeros((0, 4), dtype=torch.float32)],
        "box_labels": [torch.zeros((0,), dtype=torch.long)],
        "tl_colors": [torch.zeros((0,), dtype=torch.long)],
        "has_det": torch.tensor([False]),
        "has_drivable": torch.tensor([True]),
        "has_lane": torch.tensor([True]),
        "has_seg": torch.tensor([True]),
    }
    loss_u8 = criterion(
        outputs,
        {
            **base_batch,
            "seg_mask": sample["seg_mask"].unsqueeze(0),
            "drivable_mask": sample["drivable_mask"].unsqueeze(0),
            "lane_mask": sample["lane_mask"].unsqueeze(0),
        },
    )
    loss_i64 = criterion(
        outputs,
        {
            **base_batch,
            "seg_mask": sample["seg_mask"].unsqueeze(0).long(),
            "drivable_mask": sample["drivable_mask"].unsqueeze(0).long(),
            "lane_mask": sample["lane_mask"].unsqueeze(0).long(),
        },
    )
    assert torch.allclose(loss_u8["total"], loss_i64["total"])


def test_select_hardware_profile_windows_spawn_cap() -> None:
    win_3060 = select_hardware_profile(
        device_name="NVIDIA GeForce RTX 3060 Laptop GPU",
        vram_gb=6.0,
        compute_capability=(8, 6),
        cpu_count=16,
        bf16_supported=True,
        has_cuda=True,
        is_windows=True,
    )
    assert win_3060.num_workers == 0
    assert win_3060.prefetch_factor == 2
    assert win_3060.compile_model is False
    assert win_3060.precision == "bf16"
    assert win_3060.batch_size == 4


def test_direct_rasterize_scaled_coordinates() -> None:
    taxonomy = load_taxonomy(project_root=_ROOT)
    drivable_items = [
        {
            "area_type": "direct",
            "poly2d": [
                {
                    "vertices": [[200.0, 200.0], [1000.0, 200.0], [1000.0, 600.0], [200.0, 600.0]],
                    "types": "LLLL",
                    "closed": True,
                }
            ],
        }
    ]
    lane_items = [
        {
            "lane_type": "single white",
            "poly2d": [
                {"vertices": [[100.0, 400.0], [1100.0, 400.0]], "types": "LL", "closed": False}
            ],
        }
    ]
    drv = rasterize_drivable(
        drivable_items, width=640, height=384, scale_xy=(640.0 / 1280.0, 384.0 / 720.0)
    )
    lane = rasterize_lanes(
        lane_items,
        lane_type_to_group_id=taxonomy.lane_type_to_group_id,
        width=640,
        height=384,
        thickness=8,
        scale_xy=(640.0 / 1280.0, 384.0 / 720.0),
    )
    assert drv.shape == (384, 640) and drv.dtype == np.uint8
    assert lane.shape == (384, 640) and lane.dtype == np.uint8
    assert drv[200, 300] == 1
    assert np.any(lane[210:218, 200:400] == 1)


def test_scale_jitter_and_night_augmentation() -> None:
    img = np.full((720, 1280, 3), 180, dtype=np.uint8)
    seg = np.full((720, 1280), 3, dtype=np.uint8)
    drv = np.ones((720, 1280), dtype=np.uint8)
    lane = np.zeros((720, 1280), dtype=np.uint8)
    boxes = np.array([[200.0, 150.0, 600.0, 450.0]], dtype=np.float32)
    labels = np.array([2], dtype=np.int64)
    tl_colors = np.array([0], dtype=np.int64)

    tf_night = MultiTaskTransform(
        target_hw=(384, 640),
        is_train=True,
        hflip_prob=0.5,
        color_jitter_prob=0.0,
        scale_jitter=(0.75, 1.25),
        night_aug_prob=1.0,
        seed=123,
    )
    tf_day = MultiTaskTransform(
        target_hw=(384, 640),
        is_train=True,
        hflip_prob=0.0,
        color_jitter_prob=0.0,
        scale_jitter=(0.75, 1.25),
        night_aug_prob=0.0,
        seed=123,
    )

    out_night = tf_night(img, seg, drv, lane, boxes, labels, tl_colors)
    out_day = tf_day(img, seg, drv, lane, boxes, labels, tl_colors)

    assert tuple(out_night["image"].shape) == (3, 384, 640)
    assert tuple(out_night["seg_mask"].shape) == (384, 640)
    assert tuple(out_night["drivable_mask"].shape) == (384, 640)
    assert tuple(out_night["lane_mask"].shape) == (384, 640)
    assert out_night["image"].mean().item() < out_day["image"].mean().item()

    if out_night["boxes"].numel() > 0:
        b = out_night["boxes"]
        assert float(b[:, 0].min()) >= 0.0 and float(b[:, 2].max()) <= 640.0
        assert float(b[:, 1].min()) >= 0.0 and float(b[:, 3].max()) <= 384.0
        assert bool(torch.all((b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])))


def test_stage1b_compatibility_and_stage1c_config() -> None:
    taxonomy = load_taxonomy(project_root=_ROOT)

    cfg_1b = load_stage1_config(_ROOT / "configs" / "stage1_multitask.toml", project_root=_ROOT)
    cfg_1b["model"]["pretrained"] = False
    model_1b = build_model(cfg_1b, taxonomy)
    assert model_1b.lane_head.upsample_2x is False
    assert not hasattr(model_1b.lane_head, "up_refine")

    cfg_1c = load_stage1_config(_ROOT / "configs" / "stage1c_multitask.toml", project_root=_ROOT)
    cfg_1c["model"]["pretrained"] = False
    model_1c = build_model(cfg_1c, taxonomy)
    assert model_1c.lane_head.upsample_2x is True
    assert hasattr(model_1c.lane_head, "up_refine")
    # 4 conv blocks in cls_tower & reg_tower
    assert len(model_1c.det_head.cls_tower) == 4
    assert len(model_1c.det_head.reg_tower) == 4

    criterion = MultiTaskLoss(cfg_1c, taxonomy)
    assert criterion.det_loss.box_loss_weight == 2.0
    assert criterion.clamp_min == -1.0 and criterion.clamp_max == 1.0

    with torch.no_grad():
        criterion.log_vars["det"].fill_(5.0)
        criterion.log_vars["seg"].fill_(-5.0)
        x = torch.randn(2, 3, 128, 128)
        out = model_1c(x)
        assert tuple(out["seg"].shape) == (2, 19, 128, 128)
        assert tuple(out["lane"].shape) == (2, 4, 128, 128)
        batch = {
            "seg_mask": torch.zeros(2, 128, 128, dtype=torch.long),
            "drivable_mask": torch.zeros(2, 128, 128, dtype=torch.long),
            "lane_mask": torch.zeros(2, 128, 128, dtype=torch.long),
            "boxes": [torch.zeros((0, 4), dtype=torch.float32) for _ in range(2)],
            "box_labels": [torch.zeros((0,), dtype=torch.long) for _ in range(2)],
            "tl_colors": [torch.zeros((0,), dtype=torch.long) for _ in range(2)],
            "has_det": torch.tensor([True, True]),
            "has_drivable": torch.tensor([True, True]),
            "has_lane": torch.tensor([True, True]),
            "has_seg": torch.tensor([True, True]),
        }
        loss_dict = criterion(out, batch)
        assert loss_dict["log_vars"]["det"] <= 1.0
        assert loss_dict["log_vars"]["seg"] >= -1.0


def test_update_confusion_matrix_torch_matches_numpy() -> None:
    rng = np.random.default_rng(7)
    preds = rng.integers(0, 19, size=(2, 32, 48), dtype=np.int64)
    targets = rng.integers(0, 20, size=(2, 32, 48), dtype=np.int64)
    targets[targets == 19] = 255

    cm_np = make_confusion_matrix(19)
    update_confusion_matrix(cm_np, preds, targets, num_classes=19, ignore_index=255)

    cm_torch = torch.zeros((19, 19), dtype=torch.int64)
    update_confusion_matrix_torch(
        cm_torch, torch.from_numpy(preds), torch.from_numpy(targets), num_classes=19, ignore_index=255
    )
    assert np.array_equal(cm_np, cm_torch.numpy())


def test_checkpoint_unwraps_orig_mod(tmp_path: Path) -> None:
    class _CompiledLike(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self._orig_mod = inner

    raw = nn.Linear(4, 2)
    wrapped = _CompiledLike(raw)
    ckpt_path = tmp_path / "wrapped.pt"
    save_checkpoint(
        ckpt_path,
        epoch=1,
        global_step=10,
        model=wrapped,
        criterion=None,
        optimizer=None,
        scheduler=None,
        scaler=None,
        best_score=0.5,
        cfg={"model": {}},
    )
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert all(not k.startswith("_orig_mod.") for k in saved["model_state"])

    fresh = nn.Linear(4, 2)
    load_checkpoint(ckpt_path, fresh, map_location="cpu")
    assert torch.allclose(fresh.weight, raw.weight)


def test_bf16_decode_and_detection_evaluator() -> None:
    taxonomy = load_taxonomy(project_root=_ROOT)
    cls_hi = torch.full((1, len(taxonomy.detection_classes), 4, 4), -8.0, dtype=torch.bfloat16)
    cls_hi[0, 2, 1, 1] = 4.0  # strong car hit at center of stride-8 cell (12, 12)
    box_hi = torch.ones((1, 4, 4, 4), dtype=torch.bfloat16)
    ctr_hi = torch.full((1, 1, 4, 4), 4.0, dtype=torch.bfloat16)
    tl_hi = torch.zeros((1, len(taxonomy.traffic_light_colors), 4, 4), dtype=torch.bfloat16)

    det_out = {
        "cls_logits": [
            cls_hi,
            torch.full((1, len(taxonomy.detection_classes), 2, 2), -8.0, dtype=torch.bfloat16),
            torch.full((1, len(taxonomy.detection_classes), 1, 1), -8.0, dtype=torch.bfloat16),
        ],
        "box_reg": [
            box_hi,
            torch.ones((1, 4, 2, 2), dtype=torch.bfloat16),
            torch.ones((1, 4, 1, 1), dtype=torch.bfloat16),
        ],
        "centerness": [
            ctr_hi,
            torch.full((1, 1, 2, 2), -8.0, dtype=torch.bfloat16),
            torch.full((1, 1, 1, 1), -8.0, dtype=torch.bfloat16),
        ],
        "tl_color_logits": [
            tl_hi,
            torch.zeros((1, len(taxonomy.traffic_light_colors), 2, 2), dtype=torch.bfloat16),
            torch.zeros((1, len(taxonomy.traffic_light_colors), 1, 1), dtype=torch.bfloat16),
        ],
    }

    preds = decode_detections(det_out, score_thresh=0.25, image_hw=(32, 32))
    assert preds[0]["boxes"].dtype == torch.float32
    assert preds[0]["scores"].dtype == torch.float32
    assert preds[0]["boxes"].shape[0] == 1

    ev = DetectionEvaluator(
        num_classes=len(taxonomy.detection_classes),
        class_names=taxonomy.detection_classes,
        tl_class_id=taxonomy.detection_class_to_id["traffic light"],
    )
    # Also pass raw bfloat16 directly to DetectionEvaluator to test _to_numpy guard
    bf16_pred = {
        "boxes": preds[0]["boxes"].to(torch.bfloat16),
        "scores": preds[0]["scores"].to(torch.bfloat16),
        "labels": preds[0]["labels"],
        "tl_colors": preds[0]["tl_colors"],
    }
    tgt = {
        "boxes": preds[0]["boxes"].clone(),
        "labels": torch.tensor([2], dtype=torch.int64),
        "tl_colors": torch.tensor([0], dtype=torch.int64),
    }
    ev.update([bf16_pred], [tgt])
    summary = ev.compute()
    assert math.isfinite(summary["map50"])
    assert summary["map50"] > 0.99

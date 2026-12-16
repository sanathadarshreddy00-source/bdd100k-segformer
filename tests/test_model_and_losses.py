"""Unit tests for MultiTaskDrivingNet, FCOS decode, and heterogeneous MultiTaskLoss."""
from __future__ import annotations

import torch

from bdd100k_perception.config import load_stage1_config, load_taxonomy
from bdd100k_perception.losses.multitask import MultiTaskLoss
from bdd100k_perception.models.factory import build_model
from bdd100k_perception.models.heads import decode_detections


def _make_cfg() -> dict:
    cfg = load_stage1_config()
    cfg["model"]["pretrained"] = False
    return cfg


def _make_dummy_batch(
    has_det=(True, True),
    has_drivable=(True, True),
    has_lane=(True, True),
    has_seg=(True, True),
    h: int = 128,
    w: int = 192,
) -> dict:
    bsz = len(has_det)
    images = torch.randn(bsz, 3, h, w)
    seg_mask = torch.randint(0, 19, (bsz, h, w), dtype=torch.long)
    seg_mask[:, :8, :] = 255
    drivable_mask = torch.randint(0, 3, (bsz, h, w), dtype=torch.long)
    lane_mask = torch.randint(0, 4, (bsz, h, w), dtype=torch.long)

    boxes = [
        torch.tensor([[20.0, 20.0, 60.0, 60.0], [100.0, 30.0, 120.0, 60.0]], dtype=torch.float32),
        torch.tensor([[40.0, 40.0, 90.0, 90.0]], dtype=torch.float32),
    ]
    labels = [
        torch.tensor([2, 8], dtype=torch.long),  # car + traffic light
        torch.tensor([0], dtype=torch.long),     # person
    ]
    tl_colors = [
        torch.tensor([0, 1], dtype=torch.long),  # none + red
        torch.tensor([0], dtype=torch.long),
    ]
    return {
        "image": images,
        "seg_mask": seg_mask,
        "drivable_mask": drivable_mask,
        "lane_mask": lane_mask,
        "has_det": torch.tensor(has_det, dtype=torch.bool),
        "has_drivable": torch.tensor(has_drivable, dtype=torch.bool),
        "has_lane": torch.tensor(has_lane, dtype=torch.bool),
        "has_seg": torch.tensor(has_seg, dtype=torch.bool),
        "boxes": boxes,
        "box_labels": labels,
        "tl_colors": tl_colors,
    }


def test_convnext_multitask_forward_shapes_and_param_groups():
    cfg = _make_cfg()
    taxonomy = load_taxonomy()
    model = build_model(cfg, taxonomy)

    x = torch.randn(2, 3, 128, 192)
    out = model(x)
    assert out["seg"].shape == (2, 19, 128, 192)
    assert out["drivable"].shape == (2, 3, 128, 192)
    assert out["lane"].shape == (2, 4, 128, 192)
    assert [t.shape[-2:] for t in out["det"]["cls_logits"]] == [(16, 24), (8, 12), (4, 6)]

    # Verify native resolution upsampling contract
    out_native = model(x, output_size=(256, 384))
    assert out_native["seg"].shape == (2, 19, 256, 384)
    assert out_native["drivable"].shape == (2, 3, 256, 384)
    assert out_native["lane"].shape == (2, 4, 256, 384)

    bb_params, head_params = model.named_parameters_grouped()
    assert len(bb_params) > 0 and len(head_params) > 0
    total_trainable = sum(1 for p in model.parameters() if p.requires_grad)
    assert len(bb_params) + len(head_params) == total_trainable

    decoded = decode_detections(out["det"], score_thresh=0.01, image_hw=(128, 192))
    assert len(decoded) == 2
    for item in decoded:
        assert item["boxes"].shape[1] == 4
        if item["boxes"].numel() > 0:
            assert (item["boxes"][:, 0] >= 0).all()
            assert (item["boxes"][:, 2] <= 192).all()


def test_multitask_loss_strict_masking_blocks_absent_task_gradients():
    cfg = _make_cfg()
    taxonomy = load_taxonomy()
    model = build_model(cfg, taxonomy)
    criterion = MultiTaskLoss(cfg, taxonomy)

    # Case 1: semantic seg absent from entire batch -> seg_head and log_vars['seg'] get zero grad
    batch_no_seg = _make_dummy_batch(has_seg=(False, False))
    model.zero_grad()
    criterion.zero_grad()
    loss_dict = criterion(model(batch_no_seg["image"]), batch_no_seg)
    assert loss_dict["active"] == {"det": True, "drivable": True, "lane": True, "seg": False}
    loss_dict["total"].backward()

    for p in model.seg_head.parameters():
        assert p.grad is None or torch.all(p.grad == 0)
    assert criterion.log_vars["seg"].grad is None or criterion.log_vars["seg"].grad.item() == 0.0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.det_head.parameters())

    # Case 2: detection absent from entire batch -> det_head and log_vars['det'] get zero grad
    batch_no_det = _make_dummy_batch(has_det=(False, False))
    model.zero_grad()
    criterion.zero_grad()
    loss_dict2 = criterion(model(batch_no_det["image"]), batch_no_det)
    assert loss_dict2["active"] == {"det": False, "drivable": True, "lane": True, "seg": True}
    loss_dict2["total"].backward()

    for p in model.det_head.parameters():
        assert p.grad is None or torch.all(p.grad == 0)
    assert criterion.log_vars["det"].grad is None or criterion.log_vars["det"].grad.item() == 0.0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.seg_head.parameters())


def test_full_four_task_step_finite_losses_and_optimizer_update():
    cfg = _make_cfg()
    taxonomy = load_taxonomy()
    model = build_model(cfg, taxonomy)
    criterion = MultiTaskLoss(cfg, taxonomy)

    bb_params, head_params = model.named_parameters_grouped()
    optimizer = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": 2e-5},
            {"params": head_params, "lr": 1e-4},
            {"params": list(criterion.parameters()), "lr": 1e-4},
        ]
    )

    batch = _make_dummy_batch()
    optimizer.zero_grad()
    out = model(batch["image"])
    loss_dict = criterion(out, batch)
    assert torch.isfinite(loss_dict["total"])
    for k in ("det", "drivable", "lane", "seg"):
        assert loss_dict["active"][k] is True
        assert torch.isfinite(loss_dict[k])

    loss_dict["total"].backward()
    for head in (model.seg_head, model.drivable_head, model.lane_head, model.det_head):
        assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in head.parameters())
    optimizer.step()

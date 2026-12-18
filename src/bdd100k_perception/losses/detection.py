"""Anchor-free FCOS-style detection target assignment, CIoU, and multi-branch loss."""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def ciou_loss(
    pred_boxes: torch.Tensor,
    gt_boxes: torch.Tensor,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Compute per-box Complete IoU loss ``[N]`` for ``xyxy`` boxes."""
    if pred_boxes.numel() == 0:
        return pred_boxes.sum() * 0.0

    px1, py1, px2, py2 = pred_boxes.unbind(dim=-1)
    gx1, gy1, gx2, gy2 = gt_boxes.unbind(dim=-1)

    ix1 = torch.maximum(px1, gx1)
    iy1 = torch.maximum(py1, gy1)
    ix2 = torch.minimum(px2, gx2)
    iy2 = torch.minimum(py2, gy2)

    inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
    pred_w = (px2 - px1).clamp(min=eps)
    pred_h = (py2 - py1).clamp(min=eps)
    gt_w = (gx2 - gx1).clamp(min=eps)
    gt_h = (gy2 - gy1).clamp(min=eps)

    union = pred_w * pred_h + gt_w * gt_h - inter + eps
    iou = inter / union

    cx1 = torch.minimum(px1, gx1)
    cy1 = torch.minimum(py1, gy1)
    cx2 = torch.maximum(px2, gx2)
    cy2 = torch.maximum(py2, gy2)
    c2 = (cx2 - cx1) ** 2 + (cy2 - cy1) ** 2 + eps

    pcx = 0.5 * (px1 + px2)
    pcy = 0.5 * (py1 + py2)
    gcx = 0.5 * (gx1 + gx2)
    gcy = 0.5 * (gy1 + gy2)
    rho2 = (pcx - gcx) ** 2 + (pcy - gcy) ** 2

    v = (4.0 / (math.pi ** 2)) * (torch.atan(gt_w / gt_h) - torch.atan(pred_w / pred_h)) ** 2
    with torch.no_grad():
        alpha = v / (1.0 - iou + v + eps)

    return 1.0 - iou + (rho2 / c2) + alpha * v


def _sigmoid_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = prob * targets + (1.0 - prob) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    modulating = (1.0 - p_t).clamp(min=0.0) ** gamma
    return (alpha_t * modulating * bce).sum()


@torch.no_grad()
def assign_fcos_targets(
    boxes_list: Sequence[torch.Tensor],
    labels_list: Sequence[torch.Tensor],
    tl_colors_list: Sequence[torch.Tensor],
    feat_shapes: Sequence[tuple[int, int]],
    strides: Sequence[int] = (8, 16, 32),
    scale_ranges: Sequence[Sequence[float]] = ((0, 64), (64, 160), (160, 10000)),
    center_radius: float = 1.5,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """Assign each FPN grid cell across levels to at most one GT box."""
    grid_xs, grid_ys, grid_strides, min_sizes, max_sizes = [], [], [], [], []
    for (h_l, w_l), stride, (s_min, s_max) in zip(feat_shapes, strides, scale_ranges):
        sx = (torch.arange(w_l, device=device, dtype=torch.float32) + 0.5) * stride
        sy = (torch.arange(h_l, device=device, dtype=torch.float32) + 0.5) * stride
        gy, gx = torch.meshgrid(sy, sx, indexing="ij")
        n_pts = h_l * w_l
        grid_xs.append(gx.reshape(-1))
        grid_ys.append(gy.reshape(-1))
        grid_strides.append(torch.full((n_pts,), float(stride), device=device))
        min_sizes.append(torch.full((n_pts,), float(s_min), device=device))
        max_sizes.append(torch.full((n_pts,), float(s_max), device=device))

    all_x = torch.cat(grid_xs)
    all_y = torch.cat(grid_ys)
    all_strides = torch.cat(grid_strides)
    all_min_sz = torch.cat(min_sizes)
    all_max_sz = torch.cat(max_sizes)
    num_points = all_x.numel()
    batch_size = len(boxes_list)

    cls_targets = torch.full((batch_size, num_points), -1, dtype=torch.long, device=device)
    tl_targets = torch.zeros((batch_size, num_points), dtype=torch.long, device=device)
    ltrb_targets = torch.zeros((batch_size, num_points, 4), dtype=torch.float32, device=device)
    ctr_targets = torch.zeros((batch_size, num_points), dtype=torch.float32, device=device)

    for b in range(batch_size):
        gt_boxes = boxes_list[b].to(device=device, dtype=torch.float32)
        gt_labels = labels_list[b].to(device=device, dtype=torch.long)
        gt_tl = tl_colors_list[b].to(device=device, dtype=torch.long)
        if gt_boxes.numel() == 0:
            continue

        l = all_x[:, None] - gt_boxes[None, :, 0]
        t = all_y[:, None] - gt_boxes[None, :, 1]
        r = gt_boxes[None, :, 2] - all_x[:, None]
        btm = gt_boxes[None, :, 3] - all_y[:, None]
        ltrb = torch.stack([l, t, r, btm], dim=-1)  # [M, N, 4]

        inside_box = ltrb.min(dim=-1).values > 0.0

        gt_cx = 0.5 * (gt_boxes[:, 0] + gt_boxes[:, 2])
        gt_cy = 0.5 * (gt_boxes[:, 1] + gt_boxes[:, 3])
        rad = center_radius * all_strides[:, None]
        inside_center = (
            (torch.abs(all_x[:, None] - gt_cx[None, :]) <= rad)
            & (torch.abs(all_y[:, None] - gt_cy[None, :]) <= rad)
        )

        max_side = ltrb.max(dim=-1).values
        in_scale = (max_side >= all_min_sz[:, None]) & (max_side <= all_max_sz[:, None])
        valid = inside_box & inside_center & in_scale

        areas = ((gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1]))[None, :]
        area_mat = torch.where(valid, areas.expand(num_points, -1), torch.full_like(valid, 1e12, dtype=torch.float32))
        min_area, matched_idx = area_mat.min(dim=1)
        pos_mask = min_area < 1e11

        if not torch.any(pos_mask):
            continue

        pos_pts = torch.nonzero(pos_mask, as_tuple=True)[0]
        pos_gt = matched_idx[pos_pts]
        pos_ltrb = ltrb[pos_pts, pos_gt]  # pixels

        cls_targets[b, pos_pts] = gt_labels[pos_gt]
        tl_targets[b, pos_pts] = gt_tl[pos_gt]
        ltrb_targets[b, pos_pts] = pos_ltrb / all_strides[pos_pts, None]

        lr_min = torch.minimum(pos_ltrb[:, 0], pos_ltrb[:, 2]).clamp(min=0.0)
        lr_max = torch.maximum(pos_ltrb[:, 0], pos_ltrb[:, 2]).clamp(min=1e-6)
        tb_min = torch.minimum(pos_ltrb[:, 1], pos_ltrb[:, 3]).clamp(min=0.0)
        tb_max = torch.maximum(pos_ltrb[:, 1], pos_ltrb[:, 3]).clamp(min=1e-6)
        ctr_targets[b, pos_pts] = torch.sqrt((lr_min / lr_max) * (tb_min / tb_max))

    return {
        "cls_targets": cls_targets,
        "tl_targets": tl_targets,
        "ltrb_targets": ltrb_targets,
        "ctr_targets": ctr_targets,
        "grid_x": all_x,
        "grid_y": all_y,
        "grid_strides": all_strides,
    }


class FCOSDetectionLoss(nn.Module):
    """Multi-scale FCOS detection loss + traffic-light color loss."""

    def __init__(
        self,
        num_classes: int = 10,
        tl_class_id: int = 8,
        strides: Sequence[int] = (8, 16, 32),
        scale_ranges: Sequence[Sequence[float]] = ((0, 64), (64, 160), (160, 10000)),
        center_radius: float = 1.5,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        tl_loss_weight: float = 0.5,
        box_loss_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.tl_class_id = int(tl_class_id)
        self.strides = tuple(int(s) for s in strides)
        self.scale_ranges = tuple(tuple(float(v) for v in r) for r in scale_ranges)
        self.center_radius = float(center_radius)
        self.focal_alpha = float(focal_alpha)
        self.focal_gamma = float(focal_gamma)
        self.tl_loss_weight = float(tl_loss_weight)
        self.box_loss_weight = float(box_loss_weight)

    def forward(
        self,
        det_out: dict[str, list[torch.Tensor]],
        boxes_list: Sequence[torch.Tensor],
        labels_list: Sequence[torch.Tensor],
        tl_colors_list: Sequence[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        feat_shapes = [tuple(t.shape[-2:]) for t in det_out["cls_logits"]]
        device = det_out["cls_logits"][0].device
        batch_size = det_out["cls_logits"][0].shape[0]

        targets = assign_fcos_targets(
            boxes_list=boxes_list,
            labels_list=labels_list,
            tl_colors_list=tl_colors_list,
            feat_shapes=feat_shapes,
            strides=self.strides,
            scale_ranges=self.scale_ranges,
            center_radius=self.center_radius,
            device=device,
        )

        cls_preds = torch.cat(
            [c.permute(0, 2, 3, 1).reshape(batch_size, -1, self.num_classes) for c in det_out["cls_logits"]],
            dim=1,
        )
        box_preds = torch.cat(
            [b.permute(0, 2, 3, 1).reshape(batch_size, -1, 4) for b in det_out["box_reg"]],
            dim=1,
        )
        ctr_preds = torch.cat(
            [c.permute(0, 2, 3, 1).reshape(batch_size, -1) for c in det_out["centerness"]],
            dim=1,
        )
        tl_preds = torch.cat(
            [t.permute(0, 2, 3, 1).reshape(batch_size, -1, det_out["tl_color_logits"][0].shape[1]) for t in det_out["tl_color_logits"]],
            dim=1,
        )

        cls_t = targets["cls_targets"]
        pos_mask = cls_t >= 0
        num_pos = float(pos_mask.sum().clamp(min=1))

        cls_onehot = torch.zeros_like(cls_preds)
        if pos_mask.any():
            b_idx, p_idx = torch.nonzero(pos_mask, as_tuple=True)
            cls_onehot[b_idx, p_idx, cls_t[b_idx, p_idx]] = 1.0

        cls_loss = _sigmoid_focal_loss(
            cls_preds.float(), cls_onehot.float(), self.focal_alpha, self.focal_gamma
        ) / num_pos

        if pos_mask.any():
            b_idx, p_idx = torch.nonzero(pos_mask, as_tuple=True)
            strides_pos = targets["grid_strides"][p_idx]
            gx_pos = targets["grid_x"][p_idx]
            gy_pos = targets["grid_y"][p_idx]

            pred_ltrb_px = box_preds[b_idx, p_idx].float() * strides_pos[:, None]
            gt_ltrb_px = targets["ltrb_targets"][b_idx, p_idx].float() * strides_pos[:, None]
            gt_ctr = targets["ctr_targets"][b_idx, p_idx].float()

            pred_xyxy = torch.stack(
                [
                    gx_pos - pred_ltrb_px[:, 0],
                    gy_pos - pred_ltrb_px[:, 1],
                    gx_pos + pred_ltrb_px[:, 2],
                    gy_pos + pred_ltrb_px[:, 3],
                ],
                dim=-1,
            )
            gt_xyxy = torch.stack(
                [
                    gx_pos - gt_ltrb_px[:, 0],
                    gy_pos - gt_ltrb_px[:, 1],
                    gx_pos + gt_ltrb_px[:, 2],
                    gy_pos + gt_ltrb_px[:, 3],
                ],
                dim=-1,
            )

            box_per_pos = ciou_loss(pred_xyxy, gt_xyxy)
            box_loss = (box_per_pos * gt_ctr).sum() / gt_ctr.sum().clamp(min=1e-6)
            ctr_loss = F.binary_cross_entropy_with_logits(
                ctr_preds[b_idx, p_idx].float(), gt_ctr
            )

            tl_mask = cls_t[b_idx, p_idx] == self.tl_class_id
            if tl_mask.any():
                tl_loss = F.cross_entropy(
                    tl_preds[b_idx, p_idx][tl_mask].float(),
                    targets["tl_targets"][b_idx, p_idx][tl_mask],
                )
            else:
                tl_loss = tl_preds.sum() * 0.0
        else:
            box_loss = box_preds.sum() * 0.0
            ctr_loss = ctr_preds.sum() * 0.0
            tl_loss = tl_preds.sum() * 0.0

        total_det = (
            cls_loss
            + self.box_loss_weight * box_loss
            + ctr_loss
            + self.tl_loss_weight * tl_loss
        )
        return {
            "loss": total_det,
            "cls_loss": cls_loss,
            "box_loss": box_loss,
            "centerness_loss": ctr_loss,
            "tl_loss": tl_loss,
        }

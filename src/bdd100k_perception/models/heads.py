"""Multi-task prediction heads: DenseFPNHead (pixel masks) and AnchorFreeDetHead (FCOS)."""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import batched_nms


def _conv_gn_silu(
    in_channels: int,
    out_channels: int,
    kernel_size: int = 3,
    norm_groups: int = 32,
) -> nn.Sequential:
    groups = math.gcd(norm_groups, out_channels)
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=False,
        ),
        nn.GroupNorm(groups, out_channels),
        nn.SiLU(inplace=True),
    )


class DenseFPNHead(nn.Module):
    """Lightweight semantic/drivable/lane head fusing ``[P2, P3, P4, P5]`` at stride 4."""

    def __init__(
        self,
        in_channels: int = 256,
        num_classes: int = 19,
        mid_channels: int = 128,
        norm_groups: int = 32,
        upsample_2x: bool = False,
    ) -> None:
        super().__init__()
        self.upsample_2x = bool(upsample_2x)
        self.scale_convs = nn.ModuleList(
            [_conv_gn_silu(in_channels, mid_channels, 3, norm_groups) for _ in range(4)]
        )
        self.refine = _conv_gn_silu(mid_channels, mid_channels, 3, norm_groups)
        if self.upsample_2x:
            self.up_refine = _conv_gn_silu(mid_channels, mid_channels, 3, norm_groups)
        self.classifier = nn.Conv2d(mid_channels, num_classes, kernel_size=1)

    def forward(self, pyramid: Sequence[torch.Tensor]) -> torch.Tensor:
        target_hw = pyramid[0].shape[-2:]
        fused = self.scale_convs[0](pyramid[0])
        for i in range(1, 4):
            proj = self.scale_convs[i](pyramid[i])
            fused = fused + F.interpolate(
                proj, size=target_hw, mode="bilinear", align_corners=False
            )
        feat = self.refine(fused)
        if self.upsample_2x:
            feat = F.interpolate(
                feat, scale_factor=2.0, mode="bilinear", align_corners=False
            )
            feat = self.up_refine(feat)
        return self.classifier(feat)


class AnchorFreeDetHead(nn.Module):
    """Anchor-free FCOS-style detection head over ``[P3, P4, P5]`` + traffic light color."""

    def __init__(
        self,
        in_channels: int = 256,
        num_classes: int = 10,
        num_tl_colors: int = 4,
        num_convs: int = 2,
        norm_groups: int = 32,
        prior_prob: float = 0.01,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.num_tl_colors = int(num_tl_colors)

        self.cls_tower = nn.Sequential(
            *[_conv_gn_silu(in_channels, in_channels, 3, norm_groups) for _ in range(num_convs)]
        )
        self.reg_tower = nn.Sequential(
            *[_conv_gn_silu(in_channels, in_channels, 3, norm_groups) for _ in range(num_convs)]
        )

        self.cls_logits = nn.Conv2d(in_channels, num_classes, kernel_size=3, padding=1)
        self.box_reg = nn.Conv2d(in_channels, 4, kernel_size=3, padding=1)
        self.centerness = nn.Conv2d(in_channels, 1, kernel_size=3, padding=1)
        self.tl_color_logits = nn.Conv2d(in_channels, num_tl_colors, kernel_size=3, padding=1)
        self.scales = nn.Parameter(torch.ones(3, dtype=torch.float32))

        bias_init = -math.log((1.0 - prior_prob) / prior_prob)
        nn.init.constant_(self.cls_logits.bias, bias_init)

    def forward(self, det_features: Sequence[torch.Tensor]) -> dict[str, list[torch.Tensor]]:
        cls_outs: list[torch.Tensor] = []
        box_outs: list[torch.Tensor] = []
        ctr_outs: list[torch.Tensor] = []
        tl_outs: list[torch.Tensor] = []

        for lvl, feat in enumerate(det_features):
            cls_feat = self.cls_tower(feat)
            reg_feat = self.reg_tower(feat)

            cls_outs.append(self.cls_logits(cls_feat))
            box_outs.append(F.softplus(self.box_reg(reg_feat)) * self.scales[lvl].clamp(min=0.1))
            ctr_outs.append(self.centerness(reg_feat))
            tl_outs.append(self.tl_color_logits(cls_feat))

        return {
            "cls_logits": cls_outs,
            "box_reg": box_outs,
            "centerness": ctr_outs,
            "tl_color_logits": tl_outs,
        }


@torch.no_grad()
def decode_detections(
    det_out: dict[str, list[torch.Tensor]],
    strides: Sequence[int] = (8, 16, 32),
    score_thresh: float = 0.25,
    nms_thresh: float = 0.5,
    max_detections: int = 100,
    image_hw: tuple[int, int] = (384, 640),
) -> list[dict[str, torch.Tensor]]:
    """Decode multi-level FCOS outputs into per-image ``xyxy`` boxes, labels, scores, and TL colors."""
    batch_size = det_out["cls_logits"][0].shape[0]
    img_h, img_w = int(image_hw[0]), int(image_hw[1])
    device = det_out["cls_logits"][0].device

    per_img_boxes: list[list[torch.Tensor]] = [[] for _ in range(batch_size)]
    per_img_scores: list[list[torch.Tensor]] = [[] for _ in range(batch_size)]
    per_img_labels: list[list[torch.Tensor]] = [[] for _ in range(batch_size)]
    per_img_tl: list[list[torch.Tensor]] = [[] for _ in range(batch_size)]

    for lvl, stride in enumerate(strides):
        cls_lvl = det_out["cls_logits"][lvl].float()
        box_lvl = det_out["box_reg"][lvl].float()
        ctr_lvl = det_out["centerness"][lvl].float()
        tl_lvl = det_out["tl_color_logits"][lvl]

        _, num_cls, h_l, w_l = cls_lvl.shape
        shifts_x = (torch.arange(w_l, device=device, dtype=torch.float32) + 0.5) * stride
        shifts_y = (torch.arange(h_l, device=device, dtype=torch.float32) + 0.5) * stride
        grid_y, grid_x = torch.meshgrid(shifts_y, shifts_x, indexing="ij")
        grid_x = grid_x.reshape(-1)
        grid_y = grid_y.reshape(-1)

        cls_probs = torch.sigmoid(cls_lvl).permute(0, 2, 3, 1).reshape(batch_size, -1, num_cls)
        ctr_probs = torch.sigmoid(ctr_lvl).permute(0, 2, 3, 1).reshape(batch_size, -1, 1)
        scores_all = torch.sqrt((cls_probs * ctr_probs).clamp(min=0.0))

        ltrb = box_lvl.permute(0, 2, 3, 1).reshape(batch_size, -1, 4) * float(stride)
        tl_pred = tl_lvl.permute(0, 2, 3, 1).reshape(batch_size, -1, tl_lvl.shape[1]).argmax(dim=-1)

        for b in range(batch_size):
            keep_mask = scores_all[b] >= score_thresh
            loc_idx, cls_idx = torch.nonzero(keep_mask, as_tuple=True)
            if loc_idx.numel() == 0:
                continue

            sel_scores = scores_all[b, loc_idx, cls_idx]
            sel_ltrb = ltrb[b, loc_idx]
            cx = grid_x[loc_idx]
            cy = grid_y[loc_idx]

            x1 = (cx - sel_ltrb[:, 0]).clamp(0.0, float(img_w))
            y1 = (cy - sel_ltrb[:, 1]).clamp(0.0, float(img_h))
            x2 = (cx + sel_ltrb[:, 2]).clamp(0.0, float(img_w))
            y2 = (cy + sel_ltrb[:, 3]).clamp(0.0, float(img_h))
            boxes = torch.stack([x1, y1, x2, y2], dim=-1)

            per_img_boxes[b].append(boxes)
            per_img_scores[b].append(sel_scores)
            per_img_labels[b].append(cls_idx)
            per_img_tl[b].append(tl_pred[b, loc_idx])

    results: list[dict[str, torch.Tensor]] = []
    for b in range(batch_size):
        if not per_img_boxes[b]:
            results.append(
                {
                    "boxes": torch.zeros((0, 4), device=device, dtype=torch.float32),
                    "scores": torch.zeros((0,), device=device, dtype=torch.float32),
                    "labels": torch.zeros((0,), device=device, dtype=torch.int64),
                    "tl_colors": torch.zeros((0,), device=device, dtype=torch.int64),
                }
            )
            continue

        boxes = torch.cat(per_img_boxes[b], dim=0)
        scores = torch.cat(per_img_scores[b], dim=0)
        labels = torch.cat(per_img_labels[b], dim=0)
        tl_colors = torch.cat(per_img_tl[b], dim=0)

        keep = batched_nms(boxes, scores, labels, iou_threshold=nms_thresh)
        keep = keep[:max_detections]
        results.append(
            {
                "boxes": boxes[keep],
                "scores": scores[keep],
                "labels": labels[keep],
                "tl_colors": tl_colors[keep],
            }
        )
    return results

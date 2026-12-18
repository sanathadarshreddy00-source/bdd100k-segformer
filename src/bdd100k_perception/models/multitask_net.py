"""Unified 4-head multi-task driving perception network."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from bdd100k_perception.models.fpn import FPNNeck
from bdd100k_perception.models.heads import AnchorFreeDetHead, DenseFPNHead


class MultiTaskDrivingNet(nn.Module):
    """Shared backbone + FPN neck feeding 4 BDD100K task heads in one forward pass."""

    def __init__(
        self,
        backbone: nn.Module,
        fpn_channels: int = 256,
        num_seg_classes: int = 19,
        num_drivable_classes: int = 3,
        num_lane_classes: int = 4,
        num_det_classes: int = 10,
        num_tl_colors: int = 4,
        det_tower_convs: int = 2,
        lane_upsample_2x: bool = False,
        norm_groups: int = 32,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.neck = FPNNeck(
            in_channels=backbone.out_channels,
            out_channels=fpn_channels,
            norm_groups=norm_groups,
        )
        self.seg_head = DenseFPNHead(
            in_channels=fpn_channels,
            num_classes=num_seg_classes,
            norm_groups=norm_groups,
        )
        self.drivable_head = DenseFPNHead(
            in_channels=fpn_channels,
            num_classes=num_drivable_classes,
            norm_groups=norm_groups,
        )
        self.lane_head = DenseFPNHead(
            in_channels=fpn_channels,
            num_classes=num_lane_classes,
            norm_groups=norm_groups,
            upsample_2x=lane_upsample_2x,
        )
        self.det_head = AnchorFreeDetHead(
            in_channels=fpn_channels,
            num_classes=num_det_classes,
            num_tl_colors=num_tl_colors,
            num_convs=det_tower_convs,
            norm_groups=norm_groups,
        )

    def forward(
        self,
        images: torch.Tensor,
        output_size: tuple[int, int] | None = None,
    ) -> dict[str, object]:
        target_hw = tuple(output_size) if output_size is not None else tuple(images.shape[-2:])
        feats = self.backbone(images)
        pyramid = self.neck(feats)  # [P2, P3, P4, P5]

        seg_logits = F.interpolate(
            self.seg_head(pyramid), size=target_hw, mode="bilinear", align_corners=False
        )
        drivable_logits = F.interpolate(
            self.drivable_head(pyramid), size=target_hw, mode="bilinear", align_corners=False
        )
        lane_logits = F.interpolate(
            self.lane_head(pyramid), size=target_hw, mode="bilinear", align_corners=False
        )
        det_out = self.det_head(pyramid[1:])  # [P3, P4, P5] -> strides [8, 16, 32]

        return {
            "seg": seg_logits,
            "drivable": drivable_logits,
            "lane": lane_logits,
            "det": det_out,
        }

    def named_parameters_grouped(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Explicitly split trainable parameters into backbone and neck+head groups."""
        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_modules = (
            self.neck,
            self.seg_head,
            self.drivable_head,
            self.lane_head,
            self.det_head,
        )
        head_params = [
            p
            for mod in head_modules
            for p in mod.parameters()
            if p.requires_grad
        ]
        if not backbone_params or not head_params:
            raise RuntimeError(
                f"Empty parameter group detected: backbone={len(backbone_params)}, "
                f"head={len(head_params)}"
            )
        return backbone_params, head_params

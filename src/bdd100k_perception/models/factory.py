"""Canonical model factory ensuring one contract across train, eval, and export."""
from __future__ import annotations

from bdd100k_perception.config import TaxonomyConfig
from bdd100k_perception.models.backbone import build_backbone
from bdd100k_perception.models.multitask_net import MultiTaskDrivingNet


def build_model(cfg: dict, taxonomy: TaxonomyConfig) -> MultiTaskDrivingNet:
    """Build ``MultiTaskDrivingNet`` from Stage 1 config and canonical taxonomy."""
    mcfg = cfg["model"]
    backbone = build_backbone(
        name=mcfg.get("backbone", "convnext_tiny"),
        pretrained=bool(mcfg.get("pretrained", True)),
    )
    return MultiTaskDrivingNet(
        backbone=backbone,
        fpn_channels=int(mcfg.get("fpn_channels", 256)),
        num_seg_classes=len(taxonomy.seg_classes),
        num_drivable_classes=len(taxonomy.drivable_classes),
        num_lane_classes=len(taxonomy.lane_group_classes),
        num_det_classes=len(taxonomy.detection_classes),
        num_tl_colors=len(taxonomy.traffic_light_colors),
        det_tower_convs=int(mcfg.get("det_tower_convs", 2)),
        lane_upsample_2x=bool(mcfg.get("lane_upsample_2x", False)),
        norm_groups=int(mcfg.get("norm_groups", 32)),
    )

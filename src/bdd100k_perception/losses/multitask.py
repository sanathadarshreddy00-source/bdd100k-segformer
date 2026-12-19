"""Heterogeneous masked multi-task loss with clamped Kendall uncertainty weighting."""
from __future__ import annotations

import torch
import torch.nn as nn

from bdd100k_perception.config import TaxonomyConfig
from bdd100k_perception.losses.detection import FCOSDetectionLoss
from bdd100k_perception.losses.segmentation import DrivableLoss, LaneLoss, SegLoss


class MultiTaskLoss(nn.Module):
    """Combines det, drivable, lane, and semantic seg losses with strict sample masking."""

    TASKS = ("det", "drivable", "lane", "seg")

    def __init__(self, cfg: dict, taxonomy: TaxonomyConfig) -> None:
        super().__init__()
        lcfg = cfg["loss"]
        self.weighting = str(lcfg.get("weighting", "kendall"))
        if self.weighting not in ("kendall", "fixed"):
            raise ValueError(f"Unsupported loss weighting {self.weighting!r}")

        clamp_bounds = lcfg.get("log_var_clamp", [-4.0, 4.0])
        self.clamp_min = float(clamp_bounds[0])
        self.clamp_max = float(clamp_bounds[1])
        self.fixed_weights = {
            k: float(lcfg.get("fixed_weights", {}).get(k, 1.0)) for k in self.TASKS
        }

        det_map = taxonomy.detection_class_to_id
        self.det_loss = FCOSDetectionLoss(
            num_classes=len(taxonomy.detection_classes),
            tl_class_id=det_map["traffic light"],
            scale_ranges=lcfg.get("fcos_scale_ranges", ((0, 64), (64, 160), (160, 10000))),
            center_radius=float(lcfg.get("fcos_center_radius", 1.5)),
            focal_alpha=float(lcfg.get("focal_alpha", 0.25)),
            focal_gamma=float(lcfg.get("focal_gamma", 2.0)),
            tl_loss_weight=float(lcfg.get("tl_loss_weight", 0.5)),
            box_loss_weight=float(lcfg.get("box_loss_weight", 1.0)),
        )
        self.drivable_loss = DrivableLoss(num_classes=len(taxonomy.drivable_classes))
        self.lane_loss = LaneLoss(
            num_classes=len(taxonomy.lane_group_classes),
            gamma=float(lcfg.get("focal_gamma", 2.0)),
        )
        self.seg_loss = SegLoss(
            num_classes=len(taxonomy.seg_classes),
            ignore_index=taxonomy.seg_ignore_index,
        )

        if self.weighting == "kendall":
            self.log_vars = nn.ParameterDict(
                {k: nn.Parameter(torch.zeros((), dtype=torch.float32)) for k in self.TASKS}
            )
        else:
            self.log_vars = None

    def forward(self, outputs: dict, batch: dict) -> dict:
        device = outputs["seg"].device
        raw_losses: dict[str, torch.Tensor] = {}
        active: dict[str, bool] = {}

        # Dense tasks: filter strictly to valid samples so absent tasks emit zero gradient.
        dense_specs = (
            ("seg", self.seg_loss, outputs["seg"], batch["seg_mask"], batch["has_seg"]),
            ("drivable", self.drivable_loss, outputs["drivable"], batch["drivable_mask"], batch["has_drivable"]),
            ("lane", self.lane_loss, outputs["lane"], batch["lane_mask"], batch["has_lane"]),
        )
        for name, loss_fn, logits, targets, valid_flags in dense_specs:
            idx = torch.nonzero(valid_flags.to(device=device), as_tuple=True)[0]
            if idx.numel() == 0:
                active[name] = False
                raw_losses[name] = logits.sum() * 0.0
            else:
                active[name] = True
                t_idx = idx if targets.device == device else idx.to(device=targets.device)
                raw_losses[name] = loss_fn(
                    logits[idx], targets[t_idx].to(device=device, non_blocking=True).long()
                )

        # Sparse detection task: slice per-level output tensors & annotation lists.
        det_idx = torch.nonzero(batch["has_det"].to(device=device), as_tuple=True)[0]
        if det_idx.numel() == 0:
            active["det"] = False
            det_zero = outputs["det"]["cls_logits"][0].sum() * 0.0
            det_dict = {
                "loss": det_zero,
                "cls_loss": det_zero,
                "box_loss": det_zero,
                "centerness_loss": det_zero,
                "tl_loss": det_zero,
            }
        else:
            active["det"] = True
            det_idx_list = det_idx.tolist()
            det_sub = {
                k: [lvl[det_idx] for lvl in v] for k, v in outputs["det"].items()
            }
            boxes_sub = [batch["boxes"][i] for i in det_idx_list]
            labels_sub = [batch["box_labels"][i] for i in det_idx_list]
            tl_sub = [batch["tl_colors"][i] for i in det_idx_list]
            det_dict = self.det_loss(det_sub, boxes_sub, labels_sub, tl_sub)

        raw_losses["det"] = det_dict["loss"]

        total = torch.zeros((), dtype=torch.float32, device=device)
        for k in self.TASKS:
            if not active[k]:
                continue
            if self.log_vars is not None:
                s = self.log_vars[k].clamp(min=self.clamp_min, max=self.clamp_max)
                total = total + 0.5 * torch.exp(-s) * raw_losses[k] + 0.5 * s
            else:
                total = total + self.fixed_weights[k] * raw_losses[k]

        log_vars_snapshot = (
            {
                k: float(self.log_vars[k].clamp(min=self.clamp_min, max=self.clamp_max).detach())
                for k in self.TASKS
            }
            if self.log_vars is not None
            else {}
        )

        return {
            "total": total,
            "det": raw_losses["det"],
            "drivable": raw_losses["drivable"],
            "lane": raw_losses["lane"],
            "seg": raw_losses["seg"],
            "det_cls": det_dict["cls_loss"],
            "det_box": det_dict["box_loss"],
            "det_centerness": det_dict["centerness_loss"],
            "det_tl": det_dict["tl_loss"],
            "active": active,
            "log_vars": log_vars_snapshot,
        }

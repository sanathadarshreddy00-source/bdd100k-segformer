"""Native-resolution, domain-sliced multi-task evaluation engine."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

from bdd100k_perception.config import TaxonomyConfig
from bdd100k_perception.eval.detection_metrics import DetectionEvaluator
from bdd100k_perception.eval.metrics import metrics_from_confusion_matrix
from bdd100k_perception.models.heads import decode_detections


def _progress_iter(iterable, *, total: int | None, desc: str, enabled: bool):
    if enabled and tqdm is not None:
        return tqdm(iterable, total=total, desc=desc, leave=False)
    return iterable


def update_confusion_matrix_torch(
    conf_mat: torch.Tensor,
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    ignore_index: int = 255,
) -> None:
    """Accumulate confusion counts directly on ``conf_mat.device`` via ``torch.bincount``."""
    if preds.shape != targets.shape:
        raise ValueError(
            f"Shape mismatch: preds {tuple(preds.shape)} vs targets {tuple(targets.shape)}"
        )
    p = preds.reshape(-1)
    t = targets.reshape(-1)
    valid = (
        (t != ignore_index)
        & (t >= 0)
        & (t < num_classes)
        & (p >= 0)
        & (p < num_classes)
    )
    if not torch.any(valid):
        return
    indices = t[valid].to(torch.int64) * num_classes + p[valid].to(torch.int64)
    counts = torch.bincount(indices, minlength=num_classes * num_classes)
    conf_mat.add_(counts.reshape(num_classes, num_classes))


def _resolve_eval_amp(
    device: torch.device,
    use_amp: bool,
    precision: str | None,
) -> tuple[bool, torch.dtype]:
    if device.type != "cuda":
        return False, torch.float32
    mode = precision or ("fp16" if use_amp else "fp32")
    if mode == "fp32":
        return False, torch.float32
    if mode == "bf16":
        if getattr(torch.cuda, "is_bf16_supported", lambda: False)():
            return True, torch.bfloat16
        return True, torch.float16
    if mode == "fp16":
        return True, torch.float16
    raise ValueError(f"Unsupported evaluation precision {mode!r}")


def sanitize_metrics_for_json(obj: Any) -> Any:
    """Recursively convert ``NaN``/``Inf`` floats to ``None`` for strict JSON output."""
    if isinstance(obj, dict):
        return {str(k): sanitize_metrics_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_metrics_for_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_metrics_for_json(obj.tolist())
    return obj


def _fg_miou(iou_per_class: np.ndarray) -> float:
    fg = iou_per_class[1:]
    return float(np.nanmean(fg)) if np.any(~np.isnan(fg)) else float("nan")


def _new_domain_bucket(device: torch.device) -> dict:
    return {
        "n_images": 0,
        "n_seg": 0,
        "n_drivable": 0,
        "n_lane": 0,
        "n_det": 0,
        "seg_cm": torch.zeros((19, 19), dtype=torch.int64, device=device),
        "drivable_cm": torch.zeros((3, 3), dtype=torch.int64, device=device),
        "lane_cm": torch.zeros((4, 4), dtype=torch.int64, device=device),
    }


@torch.no_grad()
def evaluate_multitask(
    model,
    loader,
    taxonomy: TaxonomyConfig,
    device: torch.device,
    *,
    native_resolution: bool = True,
    score_thresh: float = 0.25,
    nms_thresh: float = 0.5,
    max_detections: int = 100,
    max_batches: int | None = None,
    use_amp: bool = True,
    precision: str | None = None,
    channels_last: bool = False,
    show_progress: bool = False,
) -> dict:
    """Evaluate all 4 BDD100K tasks with GPU-resident confusion matrices & domain slices."""
    model.eval()

    n_seg = len(taxonomy.seg_classes)
    n_drv = len(taxonomy.drivable_classes)
    n_lane = len(taxonomy.lane_group_classes)
    n_det = len(taxonomy.detection_classes)

    seg_cm = torch.zeros((n_seg, n_seg), dtype=torch.int64, device=device)
    drv_cm = torch.zeros((n_drv, n_drv), dtype=torch.int64, device=device)
    lane_cm = torch.zeros((n_lane, n_lane), dtype=torch.int64, device=device)
    det_eval = DetectionEvaluator(
        num_classes=n_det,
        class_names=taxonomy.detection_classes,
        tl_class_id=taxonomy.detection_class_to_id["traffic light"],
    )

    domain_axes = ("timeofday", "weather", "scene")
    domain_buckets: dict[str, dict[str, dict]] = {ax: {} for ax in domain_axes}
    n_images_total = 0

    amp_enabled, amp_dtype = _resolve_eval_amp(device, use_amp=use_amp, precision=precision)
    use_cl = bool(channels_last and device.type == "cuda")
    try:
        total_batches = len(loader)
        if max_batches is not None:
            total_batches = min(total_batches, max_batches)
    except TypeError:
        total_batches = max_batches

    dense_task_specs = (
        ("seg", "has_seg", "seg_mask", n_seg, taxonomy.seg_ignore_index, seg_cm, "seg_cm", "n_seg"),
        ("drivable", "has_drivable", "drivable_mask", n_drv, 255, drv_cm, "drivable_cm", "n_drivable"),
        ("lane", "has_lane", "lane_mask", n_lane, 255, lane_cm, "lane_cm", "n_lane"),
    )

    for step_idx, batch in enumerate(
        _progress_iter(loader, total=total_batches, desc="Eval", enabled=show_progress)
    ):
        if max_batches is not None and step_idx >= max_batches:
            break

        if use_cl:
            images = batch["image"].to(device, memory_format=torch.channels_last, non_blocking=True)
        else:
            images = batch["image"].to(device, non_blocking=True)
        in_h, in_w = images.shape[-2:]
        use_native = bool(native_resolution and "native" in batch)
        uniform_native = bool(use_native and len(set(batch["orig_sizes"])) == 1)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            if uniform_native:
                outputs = model(images, output_size=batch["orig_sizes"][0])
            else:
                outputs = model(images)

        det_preds_in = decode_detections(
            outputs["det"],
            score_thresh=score_thresh,
            nms_thresh=nms_thresh,
            max_detections=max_detections,
            image_hw=(in_h, in_w),
        )

        batch_size = images.shape[0]
        n_images_total += batch_size

        # Fast path: compute argmax once across the batch when logits already match target shape.
        pre_preds: dict[str, torch.Tensor | None] = {}
        for task_key, _, _, _, _, _, _, _ in dense_task_specs:
            if not use_native or uniform_native:
                pre_preds[task_key] = outputs[task_key].argmax(dim=1)
            else:
                pre_preds[task_key] = None

        det_preds_for_eval: list[dict] = []
        det_tgts_for_eval: list[dict] = []

        for i in range(batch_size):
            dom = batch["domains"][i]
            orig_h, orig_w = batch["orig_sizes"][i]

            for ax in domain_axes:
                val = str(dom.get(ax, "undefined"))
                if val not in domain_buckets[ax]:
                    domain_buckets[ax][val] = _new_domain_bucket(device)
                domain_buckets[ax][val]["n_images"] += 1

            for task_key, flag_key, mask_key, n_cls, ign_idx, glob_cm, bkt_cm_key, bkt_cnt_key in dense_task_specs:
                if not bool(batch[flag_key][i]):
                    continue
                tgt_t = (
                    batch["native"][i][mask_key] if use_native else batch[mask_key][i]
                ).to(device, non_blocking=True)

                batch_pred = pre_preds[task_key]
                if batch_pred is not None and batch_pred.shape[-2:] == tgt_t.shape[-2:]:
                    pred_t = batch_pred[i]
                else:
                    logits_i = outputs[task_key][i : i + 1]
                    if logits_i.shape[-2:] != tgt_t.shape[-2:]:
                        logits_i = F.interpolate(
                            logits_i, size=tgt_t.shape[-2:], mode="bilinear", align_corners=False
                        )
                    pred_t = logits_i.argmax(dim=1).squeeze(0)

                update_confusion_matrix_torch(glob_cm, pred_t, tgt_t, n_cls, ign_idx)
                for ax in domain_axes:
                    bkt = domain_buckets[ax][str(dom.get(ax, "undefined"))]
                    bkt[bkt_cnt_key] += 1
                    update_confusion_matrix_torch(bkt[bkt_cm_key], pred_t, tgt_t, n_cls, ign_idx)

            if bool(batch["has_det"][i]):
                pred_i = det_preds_in[i]
                boxes_p = pred_i["boxes"].clone()
                if use_native and boxes_p.numel() > 0:
                    sx = float(orig_w) / float(in_w)
                    sy = float(orig_h) / float(in_h)
                    boxes_p[:, [0, 2]] *= sx
                    boxes_p[:, [1, 3]] *= sy

                det_preds_for_eval.append(
                    {
                        "boxes": boxes_p,
                        "scores": pred_i["scores"],
                        "labels": pred_i["labels"],
                        "tl_colors": pred_i["tl_colors"],
                    }
                )
                tgt_src = batch["native"][i] if use_native else {
                    "boxes": batch["boxes"][i],
                    "box_labels": batch["box_labels"][i],
                    "tl_colors": batch["tl_colors"][i],
                }
                det_tgts_for_eval.append(
                    {
                        "boxes": tgt_src["boxes"],
                        "labels": tgt_src["box_labels"],
                        "tl_colors": tgt_src["tl_colors"],
                    }
                )
                for ax in domain_axes:
                    domain_buckets[ax][str(dom.get(ax, "undefined"))]["n_det"] += 1

        if det_preds_for_eval:
            det_eval.update(det_preds_for_eval, det_tgts_for_eval)

    seg_m = metrics_from_confusion_matrix(seg_cm.cpu().numpy())
    drv_m = metrics_from_confusion_matrix(drv_cm.cpu().numpy())
    lane_m = metrics_from_confusion_matrix(lane_cm.cpu().numpy())
    det_m = det_eval.compute()

    lane_fg_miou = _fg_miou(lane_m["iou_per_class"])
    drv_fg_miou = _fg_miou(drv_m["iou_per_class"])

    components = [
        v
        for v in (seg_m["miou"], drv_m["miou"], lane_fg_miou, det_m["map50"])
        if not math.isnan(v)
    ]
    composite_score = float(np.mean(components)) if components else 0.0

    domains_summary: dict[str, dict[str, dict]] = {}
    for ax, buckets in domain_buckets.items():
        domains_summary[ax] = {}
        for slice_name, bkt in sorted(buckets.items()):
            s_res = metrics_from_confusion_matrix(bkt["seg_cm"].cpu().numpy())
            d_res = metrics_from_confusion_matrix(bkt["drivable_cm"].cpu().numpy())
            l_res = metrics_from_confusion_matrix(bkt["lane_cm"].cpu().numpy())
            domains_summary[ax][slice_name] = {
                "n_images": int(bkt["n_images"]),
                "n_seg": int(bkt["n_seg"]),
                "n_drivable": int(bkt["n_drivable"]),
                "n_lane": int(bkt["n_lane"]),
                "n_det": int(bkt["n_det"]),
                "seg_miou": float(s_res["miou"]),
                "drivable_miou": float(d_res["miou"]),
                "lane_fg_miou": _fg_miou(l_res["iou_per_class"]),
            }

    return {
        "n_images": int(n_images_total),
        "native_resolution": bool(native_resolution),
        "composite_score": composite_score,
        "seg": {
            "miou": float(seg_m["miou"]),
            "pixel_acc": float(seg_m["pixel_acc"]),
            "mean_acc": float(seg_m["mean_acc"]),
            "iou_per_class": {
                name: float(seg_m["iou_per_class"][idx])
                for idx, name in enumerate(taxonomy.seg_classes)
            },
        },
        "drivable": {
            "miou": float(drv_m["miou"]),
            "fg_miou": drv_fg_miou,
            "pixel_acc": float(drv_m["pixel_acc"]),
            "iou_per_class": {
                name: float(drv_m["iou_per_class"][idx])
                for idx, name in enumerate(taxonomy.drivable_classes)
            },
        },
        "lane": {
            "miou": float(lane_m["miou"]),
            "fg_miou": lane_fg_miou,
            "pixel_acc": float(lane_m["pixel_acc"]),
            "iou_per_class": {
                name: float(lane_m["iou_per_class"][idx])
                for idx, name in enumerate(taxonomy.lane_group_classes)
            },
        },
        "det": det_m,
        "domains": domains_summary,
    }


def _fmt_pct(val: float | None) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "N/A"
    return f"{val * 100:.2f}%"


def format_eval_markdown(results: dict, taxonomy: TaxonomyConfig | None = None) -> str:
    """Format multi-task evaluation metrics, per-class tables, and domain slices."""
    lines = [
        "# Multi-Task Evaluation Report",
        "",
        f"- Images evaluated: **{results['n_images']}** (native resolution: `{results['native_resolution']}`)",
        f"- Composite score (mean of active task headline metrics): **{_fmt_pct(results['composite_score'])}**",
        "",
        "## Headline Metrics",
        "",
        "| Task | Metric | Score |",
        "|---|---|---:|",
        f"| Semantic Seg (19 cls) | mIoU | {_fmt_pct(results['seg']['miou'])} |",
        f"| Semantic Seg (19 cls) | Pixel Acc | {_fmt_pct(results['seg']['pixel_acc'])} |",
        f"| Drivable Area (3 cls) | mIoU | {_fmt_pct(results['drivable']['miou'])} |",
        f"| Lane Markings (3 fg cls) | fg-mIoU | {_fmt_pct(results['lane']['fg_miou'])} |",
        f"| 2D Detection (10 cls) | mAP@0.50 | {_fmt_pct(results['det']['map50'])} |",
        f"| 2D Detection (10 cls) | mAP@0.75 | {_fmt_pct(results['det']['map75'])} |",
        f"| Traffic Light Color | Accuracy (IoU>=0.50, n={results['det']['tl_matched_count']}) | {_fmt_pct(results['det']['tl_color_acc'])} |",
        "",
        "## Semantic Segmentation Per-Class IoU",
        "",
        "| Class | IoU | Flag |",
        "|---|---:|---|",
    ]
    for cls_name, iou in results["seg"]["iou_per_class"].items():
        flag = ""
        if iou is None or math.isnan(iou):
            flag = "absent in slice"
        elif iou == 0.0:
            flag = "0% IoU"
        lines.append(f"| `{cls_name}` | {_fmt_pct(iou)} | {flag} |")

    lines += [
        "",
        "## Drivable Area & Lane Per-Class IoU",
        "",
        "| Task | Class | IoU |",
        "|---|---|---:|",
    ]
    for cls_name, iou in results["drivable"]["iou_per_class"].items():
        lines.append(f"| Drivable | `{cls_name}` | {_fmt_pct(iou)} |")
    for cls_name, iou in results["lane"]["iou_per_class"].items():
        lines.append(f"| Lane | `{cls_name}` | {_fmt_pct(iou)} |")

    lines += [
        "",
        "## 2D Detection Per-Class AP@0.50",
        "",
        "| Class | GT Boxes | AP@0.50 |",
        "|---|---:|---:|",
    ]
    for cls_name, ap in results["det"]["ap50_per_class"].items():
        gt_n = results["det"]["gt_count_per_class"].get(cls_name, 0)
        lines.append(f"| `{cls_name}` | {gt_n:,} | {_fmt_pct(ap)} |")

    for ax in ("timeofday", "weather", "scene"):
        slices = results["domains"].get(ax, {})
        if not slices:
            continue
        lines += [
            "",
            f"## Domain Slice: `{ax}`",
            "",
            "| Value | Images | Drivable mIoU | Lane fg-mIoU | Seg mIoU |",
            "|---|---:|---:|---:|---:|",
        ]
        for val_name, s in slices.items():
            lines.append(
                f"| `{val_name}` | {s['n_images']:,} | {_fmt_pct(s['drivable_miou'])} | "
                f"{_fmt_pct(s['lane_fg_miou'])} | {_fmt_pct(s['seg_miou'])} |"
            )

    lines.append("")
    return "\n".join(lines)

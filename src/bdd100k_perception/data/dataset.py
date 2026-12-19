"""SQLite-backed PyTorch Dataset and collate_fn for heterogeneous BDD100K tasks."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from bdd100k_perception.config import DatasetPaths, TaxonomyConfig
from bdd100k_perception.data.rasterize import rasterize_drivable, rasterize_lanes
from bdd100k_perception.data.transforms import MultiTaskTransform

_ALLOWED_SPLIT_COLS = frozenset({"multitask_split", "split_100k", "split_10k_seg"})


@dataclass(frozen=True)
class _SampleMeta:
    stem: str
    img_100k_relpath: str | None
    img_10k_seg_relpath: str | None
    mask_10k_seg_relpath: str | None
    has_100k_labels: bool
    has_det: bool
    has_drivable: bool
    has_lane: bool
    has_seg: bool
    weather: str
    scene: str
    timeofday: str


class BDD100KMultiTaskDataset(Dataset):
    """Heterogeneous multi-task BDD100K dataset backed by ``bdd100k.sqlite``."""

    def __init__(
        self,
        paths: DatasetPaths,
        taxonomy: TaxonomyConfig,
        split: str = "train",
        split_column: str = "multitask_split",
        transform: MultiTaskTransform | None = None,
        lane_thickness: int = 8,
        bezier_steps: int = 12,
        return_native_masks: bool = False,
        rasterize_hw: tuple[int, int] | None = None,
        db_path: Path | None = None,
        limit: int | None = None,
        order: str = "stem",
    ) -> None:
        if split_column not in _ALLOWED_SPLIT_COLS:
            raise ValueError(f"Unsupported split_column {split_column!r}")
        if order not in ("stem", "interleaved"):
            raise ValueError(f"Unsupported order {order!r}; choose 'stem' or 'interleaved'")

        self.paths = paths
        self.taxonomy = taxonomy
        self.split = split
        self.split_column = split_column
        self.transform = transform
        self.lane_thickness = int(lane_thickness)
        self.bezier_steps = int(bezier_steps)
        self.return_native_masks = bool(return_native_masks)
        self.rasterize_hw = (
            (int(rasterize_hw[0]), int(rasterize_hw[1]))
            if rasterize_hw is not None
            else None
        )
        self.order = order
        self.db_path = (db_path or paths.index_db).resolve()

        self._det_map = taxonomy.detection_class_to_id
        self._tl_map = taxonomy.tl_color_to_id
        self._lane_map = taxonomy.lane_type_to_group_id
        self._conn: sqlite3.Connection | None = None

        query = f"""
            SELECT stem, img_100k_relpath, img_10k_seg_relpath, mask_10k_seg_relpath,
                   has_100k_labels, has_det, has_drivable, has_lane, has_seg,
                   COALESCE(weather, 'undefined'),
                   COALESCE(scene, 'undefined'),
                   COALESCE(timeofday, 'undefined')
            FROM images
            WHERE {split_column} = ?
              AND (has_100k_labels = 1 OR has_seg = 1)
            ORDER BY stem
        """
        params: list = [split]
        if limit is not None and order == "stem":
            query += " LIMIT ?"
            params.append(int(limit))

        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        try:
            rows = conn.execute(query, params).fetchall()
        finally:
            conn.close()

        samples = [
            _SampleMeta(
                stem=r[0],
                img_100k_relpath=r[1],
                img_10k_seg_relpath=r[2],
                mask_10k_seg_relpath=r[3],
                has_100k_labels=bool(r[4]),
                has_det=bool(r[5]),
                has_drivable=bool(r[6]),
                has_lane=bool(r[7]),
                has_seg=bool(r[8]),
                weather=str(r[9]),
                scene=str(r[10]),
                timeofday=str(r[11]),
            )
            for r in rows
        ]
        if order == "interleaved" and len(samples) > 1:
            perm = np.random.default_rng(0).permutation(len(samples))
            samples = [samples[int(i)] for i in perm]
        if limit is not None and order == "interleaved":
            samples = samples[: int(limit)]

        self.samples = samples
        self.has_seg_flags = [s.has_seg for s in self.samples]
        self.has_100k_flags = [s.has_100k_labels for s in self.samples]

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        return self._conn

    def __del__(self) -> None:
        if getattr(self, "_conn", None) is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def __len__(self) -> int:
        return len(self.samples)

    def _resolve_image_path(self, meta: _SampleMeta) -> Path:
        if meta.img_100k_relpath:
            p = self.paths.images_100k_root / meta.img_100k_relpath
            if p.is_file():
                return p
        if meta.img_10k_seg_relpath:
            p = self.paths.seg_10k_root / meta.img_10k_seg_relpath
            if p.is_file():
                return p
        raise FileNotFoundError(f"No image file found for stem {meta.stem!r}")

    def __getitem__(self, idx: int) -> dict:
        meta = self.samples[idx]
        img_path = self._resolve_image_path(meta)
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(f"Failed to read image: {img_path}")
        image = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = image.shape[:2]

        if meta.has_seg and meta.mask_10k_seg_relpath:
            mask_path = self.paths.seg_10k_root / meta.mask_10k_seg_relpath
            seg_mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            if seg_mask is None:
                raise FileNotFoundError(f"Failed to read seg mask: {mask_path}")
            if seg_mask.ndim == 3:
                seg_mask = seg_mask[:, :, 0]
        else:
            seg_mask = np.full(
                (orig_h, orig_w), self.taxonomy.seg_ignore_index, dtype=np.uint8
            )

        if self.rasterize_hw is not None and not self.return_native_masks:
            rast_h, rast_w = self.rasterize_hw
            rast_scale_xy = (float(rast_w) / float(orig_w), float(rast_h) / float(orig_h))
        else:
            rast_h, rast_w = orig_h, orig_w
            rast_scale_xy = (1.0, 1.0)

        if meta.has_100k_labels:
            row = self._get_conn().execute(
                "SELECT boxes_json, drivable_json, lanes_json FROM annotations_100k WHERE stem = ?",
                (meta.stem,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Missing annotations_100k row for stem {meta.stem!r}")
            boxes_raw = json.loads(row[0])
            drivable_raw = json.loads(row[1])
            lanes_raw = json.loads(row[2])

            drivable_mask = (
                rasterize_drivable(
                    drivable_raw,
                    width=rast_w,
                    height=rast_h,
                    steps_per_curve=self.bezier_steps,
                    scale_xy=rast_scale_xy,
                )
                if drivable_raw
                else np.zeros((rast_h, rast_w), dtype=np.uint8)
            )
            lane_mask = (
                rasterize_lanes(
                    lanes_raw,
                    lane_type_to_group_id=self._lane_map,
                    width=rast_w,
                    height=rast_h,
                    thickness=self.lane_thickness,
                    steps_per_curve=self.bezier_steps,
                    scale_xy=rast_scale_xy,
                )
                if lanes_raw
                else np.zeros((rast_h, rast_w), dtype=np.uint8)
            )

            if boxes_raw:
                boxes = np.array(
                    [[b["x1"], b["y1"], b["x2"], b["y2"]] for b in boxes_raw],
                    dtype=np.float32,
                )
                box_labels = np.array(
                    [self._det_map[b["category"]] for b in boxes_raw], dtype=np.int64
                )
                tl_colors = np.array(
                    [self._tl_map.get(b["traffic_light_color"], 0) for b in boxes_raw],
                    dtype=np.int64,
                )
            else:
                boxes = np.zeros((0, 4), dtype=np.float32)
                box_labels = np.zeros((0,), dtype=np.int64)
                tl_colors = np.zeros((0,), dtype=np.int64)
        else:
            drivable_mask = np.zeros((rast_h, rast_w), dtype=np.uint8)
            lane_mask = np.zeros((rast_h, rast_w), dtype=np.uint8)
            boxes = np.zeros((0, 4), dtype=np.float32)
            box_labels = np.zeros((0,), dtype=np.int64)
            tl_colors = np.zeros((0,), dtype=np.int64)

        native_payload = None
        if self.return_native_masks:
            native_payload = {
                "seg_mask": torch.from_numpy(seg_mask.copy()).to(torch.uint8),
                "drivable_mask": torch.from_numpy(drivable_mask.copy()).to(torch.uint8),
                "lane_mask": torch.from_numpy(lane_mask.copy()).to(torch.uint8),
                "boxes": torch.from_numpy(boxes.copy()).float(),
                "box_labels": torch.from_numpy(box_labels.copy()).long(),
                "tl_colors": torch.from_numpy(tl_colors.copy()).long(),
            }

        if self.transform is not None:
            out = self.transform(
                image=image,
                seg_mask=seg_mask,
                drivable_mask=drivable_mask,
                lane_mask=lane_mask,
                boxes=boxes,
                box_labels=box_labels,
                tl_colors=tl_colors,
            )
        else:
            out = {
                "image": torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0,
                "seg_mask": torch.from_numpy(seg_mask).to(torch.uint8),
                "drivable_mask": torch.from_numpy(drivable_mask).to(torch.uint8),
                "lane_mask": torch.from_numpy(lane_mask).to(torch.uint8),
                "boxes": torch.from_numpy(boxes).float(),
                "box_labels": torch.from_numpy(box_labels).long(),
                "tl_colors": torch.from_numpy(tl_colors).long(),
            }

        # Note: images with has_100k_labels=1 and zero boxes/polys still carry valid negative supervision.
        out["has_det"] = meta.has_100k_labels
        out["has_drivable"] = meta.has_100k_labels
        out["has_lane"] = meta.has_100k_labels
        out["has_seg"] = meta.has_seg
        out["stem"] = meta.stem
        out["domain"] = {
            "weather": meta.weather,
            "scene": meta.scene,
            "timeofday": meta.timeofday,
        }
        out["orig_size"] = (orig_h, orig_w)
        if native_payload is not None:
            out["native"] = native_payload
        return out


def multitask_collate_fn(batch: list[dict]) -> dict:
    """Collate fixed-shape image/mask tensors and variable-length detection lists."""
    collated = {
        "image": torch.stack([b["image"] for b in batch], dim=0),
        "seg_mask": torch.stack([b["seg_mask"] for b in batch], dim=0),
        "drivable_mask": torch.stack([b["drivable_mask"] for b in batch], dim=0),
        "lane_mask": torch.stack([b["lane_mask"] for b in batch], dim=0),
        "has_det": torch.tensor([b["has_det"] for b in batch], dtype=torch.bool),
        "has_drivable": torch.tensor([b["has_drivable"] for b in batch], dtype=torch.bool),
        "has_lane": torch.tensor([b["has_lane"] for b in batch], dtype=torch.bool),
        "has_seg": torch.tensor([b["has_seg"] for b in batch], dtype=torch.bool),
        "boxes": [b["boxes"] for b in batch],
        "box_labels": [b["box_labels"] for b in batch],
        "tl_colors": [b["tl_colors"] for b in batch],
        "stems": [b["stem"] for b in batch],
        "domains": [b["domain"] for b in batch],
        "orig_sizes": [b["orig_size"] for b in batch],
    }
    if "native" in batch[0]:
        collated["native"] = [b["native"] for b in batch]
    return collated

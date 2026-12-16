"""Unified SQLite index builder for BDD100K (100K multi-task + 10K semantic seg)."""
from __future__ import annotations

import json
import sqlite3
import struct
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from bdd100k_perception.config import DatasetPaths
from bdd100k_perception.data.geometry import validate_and_clip_box2d
from bdd100k_perception.data.splits import assign_multitask_split, verify_no_split_leakage

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_SCHEMA_VERSION = "1"


def iter_json_array(json_path: Path, chunk_size: int = 4 * 1024 * 1024) -> Iterator[dict]:
    """Stream objects from a top-level JSON array without loading the file into RAM."""
    decoder = json.JSONDecoder()
    with Path(json_path).open("r", encoding="utf-8-sig") as f:
        buf = f.read(chunk_size)
        pos = 0
        eof = False

        while True:
            while pos < len(buf) and buf[pos].isspace():
                pos += 1
            if pos < len(buf):
                break
            chunk = f.read(chunk_size)
            if not chunk:
                raise ValueError(f"Empty JSON file: {json_path}")
            buf = chunk
            pos = 0

        if buf[pos] != "[":
            raise ValueError(f"Expected '[' at start of {json_path}, got {buf[pos]!r}")
        pos += 1

        while True:
            while True:
                while pos < len(buf) and (buf[pos].isspace() or buf[pos] == ","):
                    pos += 1
                if pos < len(buf):
                    break
                if eof:
                    raise ValueError(f"Unterminated JSON array in {json_path}")
                chunk = f.read(chunk_size)
                if not chunk:
                    eof = True
                else:
                    buf = chunk
                    pos = 0

            if buf[pos] == "]":
                return

            try:
                obj, next_pos = decoder.raw_decode(buf, pos)
            except json.JSONDecodeError:
                if eof:
                    raise
                buf = buf[pos:]
                pos = 0
                chunk = f.read(chunk_size)
                if not chunk:
                    eof = True
                else:
                    buf += chunk
                continue

            yield obj
            pos = next_pos


def read_png_dimensions(path: Path) -> tuple[int, int] | None:
    """Read ``(width, height)`` from a PNG IHDR header without external libraries."""
    try:
        with Path(path).open("rb") as f:
            header = f.read(24)
    except OSError:
        return None

    if len(header) < 24 or header[:8] != _PNG_SIGNATURE or header[12:16] != b"IHDR":
        return None
    width, height = struct.unpack(">II", header[16:24])
    if width <= 0 or height <= 0:
        return None
    return (width, height)


def scan_100k_images(images_100k_root: Path) -> dict[str, tuple[str, str, str]]:
    """Scan ``100k/{train,val,test}`` and return ``{stem: (split, relpath, bucket)}``."""
    records: dict[str, tuple[str, str, str]] = {}
    for split in ("train", "val", "test"):
        split_dir = images_100k_root / split
        if not split_dir.is_dir():
            continue
        for img_path in sorted(split_dir.rglob("*.jpg")):
            stem = img_path.stem
            if stem in records:
                prev_split, prev_rel, _ = records[stem]
                raise ValueError(
                    f"Duplicate 100k stem {stem!r}: {prev_split}/{prev_rel} vs "
                    f"{split}/{img_path.relative_to(images_100k_root).as_posix()}"
                )
            rel_to_root = img_path.relative_to(images_100k_root).as_posix()
            rel_parts = img_path.relative_to(split_dir).parts
            bucket = "root" if len(rel_parts) == 1 else rel_parts[0]
            records[stem] = (split, rel_to_root, bucket)
    return records


def scan_10k_seg(
    seg_10k_root: Path,
    mask_suffix: str = "_train_id.png",
    verify_mask_headers: bool = True,
) -> tuple[dict[str, tuple[str, str, str | None]], dict[str, int]]:
    """Scan ``seg/{images,labels}/{train,val,test}`` and verify image/mask alignment."""
    records: dict[str, tuple[str, str, str | None]] = {}
    stats = {
        "missing_masks": 0,
        "orphan_masks": 0,
        "invalid_mask_headers": 0,
    }

    for split in ("train", "val", "test"):
        img_dir = seg_10k_root / "images" / split
        if not img_dir.is_dir():
            continue

        images = {p.stem: p for p in sorted(img_dir.glob("*.jpg"))}
        mask_dir = seg_10k_root / "labels" / split
        masks: dict[str, Path] = {}
        if split in ("train", "val"):
            if not mask_dir.is_dir():
                raise FileNotFoundError(f"Missing semantic mask directory: {mask_dir}")
            for mp in sorted(mask_dir.glob(f"*{mask_suffix}")):
                m_stem = mp.name[: -len(mask_suffix)]
                masks[m_stem] = mp

            missing = set(images) - set(masks)
            orphans = set(masks) - set(images)
            stats["missing_masks"] += len(missing)
            stats["orphan_masks"] += len(orphans)
            if missing:
                sample = sorted(missing)[:5]
                raise ValueError(f"{split} seg split missing {len(missing)} masks, e.g. {sample}")
            if orphans:
                sample = sorted(orphans)[:5]
                raise ValueError(f"{split} seg split has {len(orphans)} orphan masks, e.g. {sample}")

        for stem, img_path in images.items():
            img_rel = img_path.relative_to(seg_10k_root).as_posix()
            mask_rel: str | None = None
            if split in ("train", "val"):
                mask_path = masks[stem]
                if verify_mask_headers and read_png_dimensions(mask_path) is None:
                    stats["invalid_mask_headers"] += 1
                    raise ValueError(f"Invalid PNG mask header: {mask_path}")
                mask_rel = mask_path.relative_to(seg_10k_root).as_posix()

            if stem in records:
                raise ValueError(f"Duplicate 10k-seg stem {stem!r}")
            records[stem] = (split, img_rel, mask_rel)

    return records, stats


def _extract_100k_record(item: dict) -> tuple[str, dict, list[dict], list[dict], list[dict], int]:
    """Parse one 100K JSON image entry into normalized task payloads."""
    stem = Path(item["name"]).stem
    attrs = item.get("attributes") or {}
    domain = {
        "weather": attrs.get("weather") or "undefined",
        "scene": attrs.get("scene") or "undefined",
        "timeofday": attrs.get("timeofday") or "undefined",
    }

    boxes: list[dict] = []
    drivable: list[dict] = []
    lanes: list[dict] = []
    dropped_boxes = 0

    for label in item.get("labels") or []:
        cat = label.get("category")
        l_attrs = label.get("attributes") or {}

        if "box2d" in label:
            b = label["box2d"]
            clipped = validate_and_clip_box2d(b["x1"], b["y1"], b["x2"], b["y2"])
            if clipped is None:
                dropped_boxes += 1
                continue
            boxes.append(
                {
                    "category": cat,
                    "x1": round(clipped[0], 3),
                    "y1": round(clipped[1], 3),
                    "x2": round(clipped[2], 3),
                    "y2": round(clipped[3], 3),
                    "occluded": bool(l_attrs.get("occluded", False)),
                    "truncated": bool(l_attrs.get("truncated", False)),
                    "traffic_light_color": str(l_attrs.get("trafficLightColor") or "none"),
                }
            )
        elif "poly2d" in label:
            polys = [
                {
                    "vertices": p["vertices"],
                    "types": p["types"],
                    "closed": bool(p["closed"]),
                }
                for p in (label.get("poly2d") or [])
            ]
            if cat == "drivable area":
                drivable.append(
                    {
                        "area_type": str(l_attrs.get("areaType") or "direct"),
                        "poly2d": polys,
                    }
                )
            elif cat == "lane":
                lanes.append(
                    {
                        "lane_type": str(l_attrs.get("laneType") or "single other"),
                        "lane_style": str(l_attrs.get("laneStyle") or "solid"),
                        "lane_direction": str(l_attrs.get("laneDirection") or "parallel"),
                        "poly2d": polys,
                    }
                )

    return stem, domain, boxes, drivable, lanes, dropped_boxes


def _create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE images (
            stem TEXT PRIMARY KEY,
            split_100k TEXT,
            split_10k_seg TEXT,
            multitask_split TEXT NOT NULL,
            img_100k_relpath TEXT,
            img_100k_bucket TEXT,
            img_10k_seg_relpath TEXT,
            mask_10k_seg_relpath TEXT,
            weather TEXT,
            scene TEXT,
            timeofday TEXT,
            has_100k_labels INTEGER NOT NULL DEFAULT 0,
            has_det INTEGER NOT NULL DEFAULT 0,
            has_drivable INTEGER NOT NULL DEFAULT 0,
            has_lane INTEGER NOT NULL DEFAULT 0,
            has_seg INTEGER NOT NULL DEFAULT 0,
            n_boxes INTEGER NOT NULL DEFAULT 0,
            n_drivable INTEGER NOT NULL DEFAULT 0,
            n_lanes INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE annotations_100k (
            stem TEXT PRIMARY KEY REFERENCES images(stem),
            boxes_json TEXT NOT NULL,
            drivable_json TEXT NOT NULL,
            lanes_json TEXT NOT NULL
        );

        CREATE TABLE metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """
    )


def _create_indexes(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE INDEX idx_images_split_100k ON images(split_100k);
        CREATE INDEX idx_images_split_10k_seg ON images(split_10k_seg);
        CREATE INDEX idx_images_multitask_split ON images(multitask_split);
        CREATE INDEX idx_images_domains ON images(timeofday, weather, scene);
        CREATE INDEX idx_images_tasks ON images(has_seg, has_100k_labels, has_det, has_drivable, has_lane);
        """
    )


def build_unified_index(
    paths: DatasetPaths,
    db_path: Path | None = None,
    verify_mask_headers: bool = True,
    mask_suffix: str = "_train_id.png",
) -> dict:
    """Build an atomic SQLite index uniting 100K images/JSON labels and 10K seg masks."""
    t0 = time.perf_counter()
    target_db = (db_path or paths.index_db).resolve()
    target_db.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = target_db.with_suffix(".sqlite.tmp")
    if tmp_db.exists():
        tmp_db.unlink()

    images_100k = scan_100k_images(paths.images_100k_root)
    seg_10k, seg_stats = scan_10k_seg(
        paths.seg_10k_root,
        mask_suffix=mask_suffix,
        verify_mask_headers=verify_mask_headers,
    )

    all_stems = sorted(set(images_100k) | set(seg_10k))

    conn = sqlite3.connect(str(tmp_db))
    try:
        conn.execute("PRAGMA journal_mode = OFF;")
        conn.execute("PRAGMA synchronous = OFF;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        _create_schema(conn)

        image_rows = []
        for stem in all_stems:
            entry_100k = images_100k.get(stem)
            entry_seg = seg_10k.get(stem)
            split_100k = entry_100k[0] if entry_100k else None
            split_seg = entry_seg[0] if entry_seg else None
            mt_split = assign_multitask_split(split_100k, split_seg)
            has_seg_mask = 1 if (entry_seg is not None and entry_seg[2] is not None) else 0

            image_rows.append(
                (
                    stem,
                    split_100k,
                    split_seg,
                    mt_split,
                    entry_100k[1] if entry_100k else None,
                    entry_100k[2] if entry_100k else None,
                    entry_seg[1] if entry_seg else None,
                    entry_seg[2] if entry_seg else None,
                    has_seg_mask,
                )
            )

        with conn:
            conn.executemany(
                """
                INSERT INTO images (
                    stem, split_100k, split_10k_seg, multitask_split,
                    img_100k_relpath, img_100k_bucket,
                    img_10k_seg_relpath, mask_10k_seg_relpath, has_seg
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                image_rows,
            )

        known_stems = set(all_stems)
        json_stats = {
            "train_json_records": 0,
            "val_json_records": 0,
            "unmatched_json_records": 0,
            "dropped_degenerate_boxes": 0,
        }

        for json_split, json_path in (
            ("train", paths.labels_100k_train),
            ("val", paths.labels_100k_val),
        ):
            if not json_path.is_file():
                continue

            ann_batch: list[tuple[str, str, str, str]] = []
            img_updates: list[tuple] = []

            def _flush() -> None:
                if not ann_batch:
                    return
                with conn:
                    conn.executemany(
                        """
                        INSERT INTO annotations_100k (
                            stem, boxes_json, drivable_json, lanes_json
                        ) VALUES (?, ?, ?, ?)
                        """,
                        ann_batch,
                    )
                    conn.executemany(
                        """
                        UPDATE images
                        SET weather = ?, scene = ?, timeofday = ?,
                            has_100k_labels = 1,
                            has_det = ?, has_drivable = ?, has_lane = ?,
                            n_boxes = ?, n_drivable = ?, n_lanes = ?
                        WHERE stem = ?
                        """,
                        img_updates,
                    )
                ann_batch.clear()
                img_updates.clear()

            for item in iter_json_array(json_path):
                json_stats[f"{json_split}_json_records"] += 1
                stem, domain, boxes, drivable, lanes, dropped = _extract_100k_record(item)
                json_stats["dropped_degenerate_boxes"] += dropped
                if stem not in known_stems:
                    json_stats["unmatched_json_records"] += 1
                    continue

                ann_batch.append(
                    (
                        stem,
                        json.dumps(boxes, separators=(",", ":")),
                        json.dumps(drivable, separators=(",", ":")),
                        json.dumps(lanes, separators=(",", ":")),
                    )
                )
                img_updates.append(
                    (
                        domain["weather"],
                        domain["scene"],
                        domain["timeofday"],
                        1 if boxes else 0,
                        1 if drivable else 0,
                        1 if lanes else 0,
                        len(boxes),
                        len(drivable),
                        len(lanes),
                        stem,
                    )
                )
                if len(ann_batch) >= 2000:
                    _flush()

            _flush()

        _create_indexes(conn)
        leakage = verify_no_split_leakage(conn)

        elapsed = round(time.perf_counter() - t0, 2)
        summary = {
            "schema_version": _SCHEMA_VERSION,
            "built_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_sec": elapsed,
            "total_unique_stems": len(all_stems),
            "images_100k_count": len(images_100k),
            "seg_10k_count": len(seg_10k),
            "seg_stats": seg_stats,
            "json_stats": json_stats,
            "leakage": leakage,
        }
        with conn:
            conn.executemany(
                "INSERT INTO metadata (key, value) VALUES (?, ?)",
                [(k, json.dumps(v) if not isinstance(v, str) else v) for k, v in summary.items()],
            )
    except Exception:
        conn.close()
        if tmp_db.exists():
            tmp_db.unlink()
        raise
    else:
        conn.close()

    tmp_db.replace(target_db)
    summary["db_path"] = str(target_db)
    return summary

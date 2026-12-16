"""Unit tests for streaming JSON parsing, unified SQLite indexing, and anti-leakage splits."""
from __future__ import annotations

import json
import sqlite3
import struct
import zlib
from pathlib import Path

from bdd100k_perception.config import DatasetPaths
from bdd100k_perception.data.indexing import build_unified_index, iter_json_array
from bdd100k_perception.data.splits import assign_multitask_split, verify_no_split_leakage


def _write_minimal_png(path: Path, width: int = 8, height: int = 6) -> None:
    """Write a valid grayscale PNG file using only stdlib zlib + struct."""
    path.parent.mkdir(parents=True, exist_ok=True)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    raw_rows = b"".join(b"\x00" + (b"\x00" * width) for _ in range(height))
    idat = zlib.compress(raw_rows)
    png_bytes = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    path.write_bytes(png_bytes)


def _touch_jpg(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\xff\xd8\xff\xd9")


def test_iter_json_array_handles_small_chunk_boundaries(tmp_path: Path):
    items = [
        {"name": f"img_{i}.jpg", "attributes": {"weather": "clear"}, "labels": [{"id": i, "text": "x" * 25}]}
        for i in range(15)
    ]
    json_path = tmp_path / "sample.json"
    json_path.write_text(json.dumps(items, indent=2), encoding="utf-8")

    streamed = list(iter_json_array(json_path, chunk_size=64))
    assert streamed == items


def test_assign_multitask_split_prevents_val_and_test_leakage():
    assert assign_multitask_split("val", "train") == "val"
    assert assign_multitask_split("train", "val") == "val"
    assert assign_multitask_split("train", "train") == "train"
    assert assign_multitask_split("train", None) == "train"
    assert assign_multitask_split(None, "train") == "train"
    assert assign_multitask_split("test", None) == "test"
    assert assign_multitask_split(None, "test") == "test"


def test_build_unified_index_and_leakage_protection(tmp_path: Path):
    img_100k = tmp_path / "100k"
    lbl_100k = tmp_path / "labels"
    seg_10k = tmp_path / "seg"
    lbl_100k.mkdir(parents=True)

    # Stems:
    # - stem_all4: in 100k/train/trainA AND seg/train (all 4 tasks)
    # - stem_leak: in 100k/val AND seg/train (must be forced to multitask_split='val')
    # - stem_night: in 100k/train/trainB only
    # - stem_seg_val: in seg/val only
    # - stem_test: in 100k/test/testA only
    _touch_jpg(img_100k / "train" / "trainA" / "stem_all4.jpg")
    _touch_jpg(img_100k / "train" / "trainB" / "stem_night.jpg")
    _touch_jpg(img_100k / "val" / "stem_leak.jpg")
    _touch_jpg(img_100k / "test" / "testA" / "stem_test.jpg")

    _touch_jpg(seg_10k / "images" / "train" / "stem_all4.jpg")
    _write_minimal_png(seg_10k / "labels" / "train" / "stem_all4_train_id.png")
    _touch_jpg(seg_10k / "images" / "train" / "stem_leak.jpg")
    _write_minimal_png(seg_10k / "labels" / "train" / "stem_leak_train_id.png")
    _touch_jpg(seg_10k / "images" / "val" / "stem_seg_val.jpg")
    _write_minimal_png(seg_10k / "labels" / "val" / "stem_seg_val_train_id.png")

    train_records = [
        {
            "name": "stem_all4.jpg",
            "attributes": {"weather": "clear", "scene": "city street", "timeofday": "daytime"},
            "labels": [
                {
                    "category": "car",
                    "attributes": {"occluded": False, "truncated": False, "trafficLightColor": "none"},
                    "box2d": {"x1": 10.0, "y1": 20.0, "x2": 100.0, "y2": 200.0},
                },
                {
                    "category": "drivable area",
                    "attributes": {"areaType": "direct"},
                    "poly2d": [{"vertices": [[0, 0], [10, 0], [10, 10], [0, 0]], "types": "LLLL", "closed": True}],
                },
                {
                    "category": "lane",
                    "attributes": {"laneType": "single white", "laneStyle": "solid", "laneDirection": "parallel"},
                    "poly2d": [{"vertices": [[5, 5], [50, 50]], "types": "LL", "closed": False}],
                },
            ],
        },
        {
            "name": "stem_night.jpg",
            "attributes": {"weather": "rainy", "scene": "highway", "timeofday": "night"},
            "labels": [
                {
                    "category": "traffic light",
                    "attributes": {"occluded": False, "truncated": False, "trafficLightColor": "red"},
                    "box2d": {"x1": -5.0, "y1": 5.0, "x2": 25.0, "y2": 45.0},
                },
            ],
        },
    ]
    val_records = [
        {
            "name": "stem_leak.jpg",
            "attributes": {"weather": "overcast", "scene": "residential", "timeofday": "dawn/dusk"},
            "labels": [
                {
                    "category": "person",
                    "attributes": {"occluded": True, "truncated": False, "trafficLightColor": "none"},
                    "box2d": {"x1": 30.0, "y1": 40.0, "x2": 60.0, "y2": 120.0},
                }
            ],
        }
    ]
    (lbl_100k / "bdd100k_labels_images_train.json").write_text(json.dumps(train_records), encoding="utf-8")
    (lbl_100k / "bdd100k_labels_images_val.json").write_text(json.dumps(val_records), encoding="utf-8")

    db_path = tmp_path / "index" / "bdd100k.sqlite"
    ds_paths = DatasetPaths(
        project_root=tmp_path,
        images_100k_root=img_100k,
        labels_100k_dir=lbl_100k,
        labels_100k_train=lbl_100k / "bdd100k_labels_images_train.json",
        labels_100k_val=lbl_100k / "bdd100k_labels_images_val.json",
        seg_10k_root=seg_10k,
        index_db=db_path,
        reports_dir=tmp_path / "reports",
        runs_dir=tmp_path / "runs",
    )

    summary = build_unified_index(ds_paths)
    assert summary["total_unique_stems"] == 5
    assert summary["leakage"]["val_in_train"] == 0
    assert summary["leakage"]["test_in_train"] == 0

    conn = sqlite3.connect(str(db_path))
    try:
        leakage = verify_no_split_leakage(conn)
        assert leakage["val_in_train"] == 0

        rows = {
            r[0]: r[1:]
            for r in conn.execute(
                """
                SELECT stem, split_100k, split_10k_seg, multitask_split,
                       img_100k_bucket, weather, has_det, has_drivable, has_lane, has_seg
                FROM images
                """
            ).fetchall()
        }
        assert rows["stem_all4"] == ("train", "train", "train", "trainA", "clear", 1, 1, 1, 1)
        assert rows["stem_leak"] == ("val", "train", "val", "root", "overcast", 1, 0, 0, 1)
        assert rows["stem_night"] == ("train", None, "train", "trainB", "rainy", 1, 0, 0, 0)
        assert rows["stem_seg_val"] == (None, "val", "val", None, None, 0, 0, 0, 1)
        assert rows["stem_test"] == ("test", None, "test", "testA", None, 0, 0, 0, 0)

        night_boxes = json.loads(
            conn.execute("SELECT boxes_json FROM annotations_100k WHERE stem='stem_night'").fetchone()[0]
        )
        assert night_boxes[0]["x1"] == 0.0
        assert night_boxes[0]["traffic_light_color"] == "red"
    finally:
        conn.close()

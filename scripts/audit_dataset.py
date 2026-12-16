"""Audit the unified BDD100K SQLite index and emit JSON/Markdown reports."""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from bdd100k_perception.config import load_paths, load_taxonomy
from bdd100k_perception.data.geometry import sample_poly2d
from bdd100k_perception.data.splits import verify_no_split_leakage


def _query_counts(conn: sqlite3.Connection, sql: str) -> list[tuple]:
    return conn.execute(sql).fetchall()


def _aggregate_annotations(conn: sqlite3.Connection) -> tuple[dict, dict]:
    """Compute per-split annotation statistics and validate val poly2d Bezier parsing."""
    by_split: dict[str, dict] = {}
    for split in ("train", "val"):
        by_split[split] = {
            "images_with_100k_labels": 0,
            "box_categories": Counter(),
            "box_occluded": 0,
            "box_truncated": 0,
            "box_total": 0,
            "traffic_light_colors": Counter(),
            "drivable_area_types": Counter(),
            "lane_types": Counter(),
            "lane_styles": Counter(),
            "lane_directions": Counter(),
        }

    poly_validation = {
        "val_polygons_checked": 0,
        "val_parse_errors": 0,
        "val_sampled_points_total": 0,
    }

    cursor = conn.execute(
        """
        SELECT i.split_100k, a.boxes_json, a.drivable_json, a.lanes_json
        FROM annotations_100k a
        JOIN images i ON i.stem = a.stem
        WHERE i.split_100k IN ('train', 'val')
        """
    )

    for split_100k, boxes_raw, drv_raw, lanes_raw in cursor:
        bucket = by_split[split_100k]
        bucket["images_with_100k_labels"] += 1

        boxes = json.loads(boxes_raw)
        for b in boxes:
            bucket["box_total"] += 1
            bucket["box_categories"][b["category"]] += 1
            if b["occluded"]:
                bucket["box_occluded"] += 1
            if b["truncated"]:
                bucket["box_truncated"] += 1
            if b["category"] == "traffic light":
                bucket["traffic_light_colors"][b["traffic_light_color"]] += 1

        drivable = json.loads(drv_raw)
        for d in drivable:
            bucket["drivable_area_types"][d["area_type"]] += 1
            if split_100k == "val":
                for p in d["poly2d"]:
                    poly_validation["val_polygons_checked"] += 1
                    try:
                        pts = sample_poly2d(p["vertices"], p["types"], p["closed"])
                        poly_validation["val_sampled_points_total"] += int(pts.shape[0])
                    except Exception:
                        poly_validation["val_parse_errors"] += 1

        lanes = json.loads(lanes_raw)
        for ln in lanes:
            bucket["lane_types"][ln["lane_type"]] += 1
            bucket["lane_styles"][ln["lane_style"]] += 1
            bucket["lane_directions"][ln["lane_direction"]] += 1
            if split_100k == "val":
                for p in ln["poly2d"]:
                    poly_validation["val_polygons_checked"] += 1
                    try:
                        pts = sample_poly2d(p["vertices"], p["types"], p["closed"])
                        poly_validation["val_sampled_points_total"] += int(pts.shape[0])
                    except Exception:
                        poly_validation["val_parse_errors"] += 1

    # Convert Counters to plain sorted dicts for JSON serialization
    serializable: dict[str, dict] = {}
    for split, stats in by_split.items():
        serializable[split] = {
            k: (dict(v.most_common()) if isinstance(v, Counter) else v)
            for k, v in stats.items()
        }
    return serializable, poly_validation


def run_audit(db_path: Path, reports_dir: Path) -> dict:
    """Run all Stage 0 integrity, split, domain, and annotation audits."""
    if not db_path.is_file():
        raise FileNotFoundError(
            f"Index database not found: {db_path}. Run scripts/build_index.py first."
        )

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        leakage = verify_no_split_leakage(conn)

        split_counts = {
            "total_stems": conn.execute("SELECT COUNT(*) FROM images").fetchone()[0],
            "by_multitask_split": dict(
                _query_counts(
                    conn,
                    "SELECT multitask_split, COUNT(*) FROM images GROUP BY multitask_split",
                )
            ),
            "by_split_100k": dict(
                _query_counts(
                    conn,
                    "SELECT COALESCE(split_100k, 'none'), COUNT(*) FROM images GROUP BY split_100k",
                )
            ),
            "by_split_10k_seg": dict(
                _query_counts(
                    conn,
                    "SELECT COALESCE(split_10k_seg, 'none'), COUNT(*) FROM images GROUP BY split_10k_seg",
                )
            ),
        }

        task_rows = _query_counts(
            conn,
            """
            SELECT multitask_split,
                   COUNT(*) AS total,
                   SUM(has_det),
                   SUM(has_drivable),
                   SUM(has_lane),
                   SUM(has_seg),
                   SUM(CASE WHEN (has_det + has_drivable + has_lane + has_seg) = 4 THEN 1 ELSE 0 END)
            FROM images
            GROUP BY multitask_split
            """,
        )
        task_coverage = {
            r[0]: {
                "total_images": int(r[1]),
                "has_det": int(r[2]),
                "has_drivable": int(r[3]),
                "has_lane": int(r[4]),
                "has_seg": int(r[5]),
                "all_four_tasks": int(r[6]),
            }
            for r in task_rows
        }

        domains: dict[str, dict[str, dict[str, int]]] = {}
        for split in ("train", "val"):
            domains[split] = {}
            for attr in ("timeofday", "weather", "scene"):
                rows = _query_counts(
                    conn,
                    f"""
                    SELECT COALESCE({attr}, 'unlabeled'), COUNT(*)
                    FROM images
                    WHERE split_100k = '{split}'
                    GROUP BY {attr}
                    ORDER BY COUNT(*) DESC
                    """,
                )
                domains[split][attr] = {str(k): int(v) for k, v in rows}

        crosstab_rows = _query_counts(
            conn,
            """
            SELECT COALESCE(timeofday, 'unlabeled'),
                   COALESCE(weather, 'unlabeled'),
                   COUNT(*)
            FROM images
            WHERE split_100k = 'val'
            GROUP BY timeofday, weather
            ORDER BY COUNT(*) DESC
            """,
        )
        val_time_weather: dict[str, dict[str, int]] = defaultdict(dict)
        for tod, wth, cnt in crosstab_rows:
            val_time_weather[str(tod)][str(wth)] = int(cnt)

        annotations, poly_validation = _aggregate_annotations(conn)
    finally:
        conn.close()

    if poly_validation["val_parse_errors"] != 0:
        raise AssertionError(
            f"poly2d Bezier parse errors on 100k val: {poly_validation['val_parse_errors']}"
        )

    taxonomy = load_taxonomy(project_root=_ROOT)
    unknown_det = (
        set(annotations["train"]["box_categories"]) | set(annotations["val"]["box_categories"])
    ) - set(taxonomy.detection_classes)
    if unknown_det:
        raise AssertionError(f"Unexpected detection classes outside taxonomy.toml: {unknown_det}")

    report = {
        "db_path": str(db_path),
        "split_counts": split_counts,
        "leakage": leakage,
        "task_coverage": task_coverage,
        "domains_100k": domains,
        "val_timeofday_x_weather": dict(val_time_weather),
        "annotations_100k": annotations,
        "poly2d_validation": poly_validation,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    json_out = reports_dir / "stage0_dataset_audit.json"
    md_out = reports_dir / "stage0_dataset_audit.md"
    json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_out.write_text(_render_markdown(report), encoding="utf-8")
    return report


def _render_markdown(report: dict) -> str:
    sc = report["split_counts"]
    tc = report["task_coverage"]
    pv = report["poly2d_validation"]
    ann_tr = report["annotations_100k"]["train"]
    ann_va = report["annotations_100k"]["val"]

    lines = [
        "# Stage 0 Dataset Audit — Unified BDD100K Index",
        "",
        "## 1. Split Totals & Anti-Leakage Check",
        "",
        f"- Total unique image stems indexed: **{sc['total_stems']:,}**",
        f"- Leakage check (`val` or `test` in `multitask_split='train'`): "
        f"**val_in_train={report['leakage']['val_in_train']}**, "
        f"**test_in_train={report['leakage']['test_in_train']}**",
        "",
        "| `multitask_split` | Total | Det (`box2d`) | Drivable (`poly2d`) | Lanes (`poly2d`) | Seg (`_train_id.png`) | All 4 Tasks |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sp in ("train", "val", "test"):
        if sp in tc:
            r = tc[sp]
            lines.append(
                f"| `{sp}` | {r['total_images']:,} | {r['has_det']:,} | "
                f"{r['has_drivable']:,} | {r['has_lane']:,} | {r['has_seg']:,} | {r['all_four_tasks']:,} |"
            )

    lines += [
        "",
        "### Cross-Split Overlap Matrix",
        "",
        "| `split_100k` | `split_10k_seg` | Assigned `multitask_split` | Images |",
        "|---|---|---|---:|",
    ]
    for row in report["leakage"]["cross_split_matrix"]:
        lines.append(
            f"| `{row['split_100k']}` | `{row['split_10k_seg']}` | `{row['multitask_split']}` | {row['count']:,} |"
        )

    lines += [
        "",
        "## 2. Poly2D Bezier Geometry Validation (`100k_val`)",
        "",
        f"- Polygons / polylines parsed: **{pv['val_polygons_checked']:,}**",
        f"- Parse errors: **{pv['val_parse_errors']}**",
        f"- Total sampled polyline/polygon vertices: **{pv['val_sampled_points_total']:,}**",
        "",
        "## 3. 100K Annotation Summary (`train` vs `val`)",
        "",
        f"- Images with 100K JSON labels: train **{ann_tr['images_with_100k_labels']:,}**, val **{ann_va['images_with_100k_labels']:,}**",
        f"- Total 2D boxes: train **{ann_tr['box_total']:,}**, val **{ann_va['box_total']:,}**",
        "",
        "| Detection Class | Train Boxes | Val Boxes |",
        "|---|---:|---:|",
    ]
    for cat, val_cnt in ann_va["box_categories"].items():
        tr_cnt = ann_tr["box_categories"].get(cat, 0)
        lines.append(f"| `{cat}` | {tr_cnt:,} | {val_cnt:,} |")

    lines += [
        "",
        "### Drivable Area & Lane Counts",
        "",
        "| Attribute | Train | Val |",
        "|---|---:|---:|",
    ]
    for area_type in sorted(set(ann_tr["drivable_area_types"]) | set(ann_va["drivable_area_types"])):
        lines.append(
            f"| Drivable `{area_type}` | {ann_tr['drivable_area_types'].get(area_type, 0):,} | "
            f"{ann_va['drivable_area_types'].get(area_type, 0):,} |"
        )
    for ltype in sorted(set(ann_tr["lane_types"]) | set(ann_va["lane_types"])):
        lines.append(
            f"| Lane `{ltype}` | {ann_tr['lane_types'].get(ltype, 0):,} | "
            f"{ann_va['lane_types'].get(ltype, 0):,} |"
        )

    lines += [
        "",
        "## 4. Domain Shift Coverage (`100k_val`)",
        "",
        "### Time of Day",
        "",
        "| `timeofday` | Train | Val |",
        "|---|---:|---:|",
    ]
    for tod, v_cnt in report["domains_100k"]["val"]["timeofday"].items():
        t_cnt = report["domains_100k"]["train"]["timeofday"].get(tod, 0)
        lines.append(f"| `{tod}` | {t_cnt:,} | {v_cnt:,} |")

    lines += [
        "",
        "### Weather",
        "",
        "| `weather` | Train | Val |",
        "|---|---:|---:|",
    ]
    for wth, v_cnt in report["domains_100k"]["val"]["weather"].items():
        t_cnt = report["domains_100k"]["train"]["weather"].get(wth, 0)
        lines.append(f"| `{wth}` | {t_cnt:,} | {v_cnt:,} |")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the unified BDD100K SQLite index.")
    parser.add_argument("--db", type=Path, default=None, help="Path to bdd100k.sqlite.")
    parser.add_argument("--reports-dir", type=Path, default=None, help="Output directory for audit reports.")
    args = parser.parse_args()

    paths = load_paths(project_root=_ROOT)
    db_path = (args.db or paths.index_db).resolve()
    reports_dir = (args.reports_dir or paths.reports_dir).resolve()

    report = run_audit(db_path=db_path, reports_dir=reports_dir)
    print(f"Audit passed (0 split leaks, {report['poly2d_validation']['val_polygons_checked']:,} val poly2d verified).")
    print(f"Wrote {reports_dir / 'stage0_dataset_audit.md'}")
    print(f"Wrote {reports_dir / 'stage0_dataset_audit.json'}")


if __name__ == "__main__":
    main()

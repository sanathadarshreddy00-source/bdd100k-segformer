"""Build the unified leakage-free BDD100K SQLite index."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from bdd100k_perception.config import load_paths, load_taxonomy
from bdd100k_perception.data.indexing import build_unified_index


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build unified SQLite index for BDD100K (100K + 10K seg)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to paths.toml (defaults to configs/paths.toml).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output SQLite path (overrides artifacts.index_db).",
    )
    parser.add_argument(
        "--skip-mask-header-check",
        action="store_true",
        help="Skip 24-byte PNG IHDR validation on 10K segmentation masks.",
    )
    args = parser.parse_args()

    paths = load_paths(config_path=args.config, project_root=_ROOT)
    taxonomy = load_taxonomy(project_root=_ROOT)

    print("Building unified BDD100K index...")
    print(f"  100K images : {paths.images_100k_root}")
    print(f"  100K labels : {paths.labels_100k_dir}")
    print(f"  10K seg     : {paths.seg_10k_root}")

    summary = build_unified_index(
        paths=paths,
        db_path=args.output,
        verify_mask_headers=not args.skip_mask_header_check,
        mask_suffix=taxonomy.seg_mask_suffix,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

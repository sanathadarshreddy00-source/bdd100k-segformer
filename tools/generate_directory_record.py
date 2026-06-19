"""
Tool: Generate a directory record of the project structure.

Produces:
  DIRECTORY_RECORD_SUMMARY.json   — compact listing (gitignore-aware)
  DIRECTORY_RECORD_FULL.txt       — full recursive tree

Usage:
    python tools/generate_directory_record.py
"""
import sys
import json
import os
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import paths

# Directories to exclude from the records
EXCLUDE_DIRS = {
    "__pycache__", ".git", ".venv", "env", "node_modules",
    "runs", "logs", "splits",
}
EXCLUDE_EXTS = {".pt", ".onnx", ".pyc", ".pth"}


def is_excluded(path: Path) -> bool:
    for part in path.parts:
        if part in EXCLUDE_DIRS:
            return True
    return path.suffix in EXCLUDE_EXTS


def build_tree(root: Path) -> dict:
    tree = {"name": root.name, "type": "dir", "children": []}
    try:
        entries = sorted(root.iterdir(), key=lambda p: (p.is_file(), p.name))
        for entry in entries:
            if is_excluded(entry):
                continue
            if entry.is_dir():
                tree["children"].append(build_tree(entry))
            else:
                tree["children"].append({"name": entry.name, "type": "file"})
    except PermissionError:
        pass
    return tree


def tree_to_lines(node: dict, prefix: str = "", is_last: bool = True) -> list:
    connector = "└── " if is_last else "├── "
    lines = [prefix + connector + node["name"]]
    if node["type"] == "dir":
        children = node.get("children", [])
        extension = "    " if is_last else "│   "
        for i, child in enumerate(children):
            lines.extend(tree_to_lines(child, prefix + extension, i == len(children) - 1))
    return lines


def main():
    print("=" * 55)
    print("TOOL: GENERATE DIRECTORY RECORD")
    print("=" * 55)

    root = paths.PROJECT_ROOT
    tree = build_tree(root)

    # JSON summary
    summary_path = root / "DIRECTORY_RECORD_SUMMARY.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"generated": datetime.now().isoformat(), "tree": tree}, f, indent=2)
    print(f"  Saved: {summary_path}")

    # Text tree
    full_path = root / "DIRECTORY_RECORD_FULL.txt"
    lines = [f"Project directory record — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ""]
    lines.extend(tree_to_lines(tree, prefix="", is_last=True))
    with open(full_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  Saved: {full_path}")

    print("=" * 55)


if __name__ == "__main__":
    main()

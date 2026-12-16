"""Leakage-free unified split assignment and SQL verification."""
from __future__ import annotations

import sqlite3


def assign_multitask_split(
    split_100k: str | None,
    split_10k_seg: str | None,
) -> str:
    """Assign a leakage-free ``multitask_split`` across 100K and 10K-seg splits.

    Priority order guarantees validation and test images never enter training:
      1. Any image appearing in either ``val`` split becomes ``'val'``
         (this pulls the ~454 ``seg_train ∩ 100k_val`` images out of ``'train'``).
      2. Else any image in either ``train`` split becomes ``'train'``.
      3. Else any image in either ``test`` split becomes ``'test'``.
    """
    if split_100k == "val" or split_10k_seg == "val":
        return "val"
    if split_100k == "train" or split_10k_seg == "train":
        return "train"
    if split_100k == "test" or split_10k_seg == "test":
        return "test"
    raise ValueError(
        f"Cannot assign multitask_split for split_100k={split_100k!r}, "
        f"split_10k_seg={split_10k_seg!r}"
    )


def verify_no_split_leakage(conn: sqlite3.Connection) -> dict:
    """Assert zero train/val/test leakage and return the cross-split overlap breakdown."""
    cur = conn.cursor()

    val_in_train = cur.execute(
        """
        SELECT COUNT(*) FROM images
        WHERE multitask_split = 'train'
          AND (split_100k = 'val' OR split_10k_seg = 'val')
        """
    ).fetchone()[0]

    test_in_train = cur.execute(
        """
        SELECT COUNT(*) FROM images
        WHERE multitask_split = 'train'
          AND (split_100k = 'test' OR split_10k_seg = 'test')
        """
    ).fetchone()[0]

    if val_in_train != 0 or test_in_train != 0:
        raise AssertionError(
            f"Split leakage detected: val_in_train={val_in_train}, "
            f"test_in_train={test_in_train}"
        )

    overlap_rows = cur.execute(
        """
        SELECT COALESCE(split_100k, 'none'),
               COALESCE(split_10k_seg, 'none'),
               multitask_split,
               COUNT(*)
        FROM images
        GROUP BY split_100k, split_10k_seg, multitask_split
        ORDER BY COUNT(*) DESC
        """
    ).fetchall()

    return {
        "val_in_train": int(val_in_train),
        "test_in_train": int(test_in_train),
        "cross_split_matrix": [
            {
                "split_100k": r[0],
                "split_10k_seg": r[1],
                "multitask_split": r[2],
                "count": int(r[3]),
            }
            for r in overlap_rows
        ],
    }

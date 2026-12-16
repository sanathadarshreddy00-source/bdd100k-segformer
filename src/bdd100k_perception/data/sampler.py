"""Task-balanced batch sampler for heterogeneous 100K + 10K-seg training."""
from __future__ import annotations

from typing import Iterator, Sequence

import numpy as np
from torch.utils.data import Sampler


class TaskBalancedBatchSampler(Sampler[list[int]]):
    """Guarantees ``seg_per_batch`` semantic-seg images in every training batch.

    Cycles the smaller 10K semantic-seg pool across one full pass of the larger
    100K-only pool so the semantic segmentation head receives consistent updates
    without starving the 100K heads.
    """

    def __init__(
        self,
        has_seg_flags: Sequence[bool],
        has_100k_flags: Sequence[bool],
        batch_size: int,
        seg_per_batch: int = 2,
        seed: int = 42,
        drop_last: bool = True,
    ) -> None:
        if len(has_seg_flags) != len(has_100k_flags):
            raise ValueError("has_seg_flags and has_100k_flags must have identical length")
        if not (0 < seg_per_batch < batch_size):
            raise ValueError(
                f"Require 0 < seg_per_batch < batch_size, got {seg_per_batch} and {batch_size}"
            )

        self.batch_size = int(batch_size)
        self.seg_per_batch = int(seg_per_batch)
        self.other_per_batch = self.batch_size - self.seg_per_batch
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0

        self.seg_indices = np.array(
            [i for i, flag in enumerate(has_seg_flags) if flag], dtype=np.int64
        )
        non_seg_100k = [
            i for i, (s, k) in enumerate(zip(has_seg_flags, has_100k_flags)) if (not s and k)
        ]
        if not non_seg_100k:
            non_seg_100k = [i for i, k in enumerate(has_100k_flags) if k]

        self.other_indices = np.array(non_seg_100k, dtype=np.int64)
        if len(self.seg_indices) == 0 or len(self.other_indices) == 0:
            raise ValueError(
                f"Both seg ({len(self.seg_indices)}) and 100K ({len(self.other_indices)}) "
                "index pools must be non-empty"
            )

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.other_indices) // self.other_per_batch
        return (len(self.other_indices) + self.other_per_batch - 1) // self.other_per_batch

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        other_perm = rng.permutation(self.other_indices)
        n_batches = len(self)

        seg_chunks = []
        needed_seg = n_batches * self.seg_per_batch
        while sum(len(c) for c in seg_chunks) < needed_seg:
            seg_chunks.append(rng.permutation(self.seg_indices))
        seg_stream = np.concatenate(seg_chunks)[:needed_seg]

        for b in range(n_batches):
            o_start = b * self.other_per_batch
            o_end = o_start + self.other_per_batch
            o_slice = other_perm[o_start:o_end].tolist()
            if len(o_slice) < self.other_per_batch:
                if self.drop_last:
                    break
                pad = rng.choice(
                    self.other_indices,
                    size=self.other_per_batch - len(o_slice),
                    replace=len(self.other_indices) < (self.other_per_batch - len(o_slice)),
                ).tolist()
                o_slice.extend(pad)

            s_start = b * self.seg_per_batch
            s_slice = seg_stream[s_start : s_start + self.seg_per_batch].tolist()
            batch = s_slice + o_slice
            rng.shuffle(batch)
            yield [int(idx) for idx in batch]

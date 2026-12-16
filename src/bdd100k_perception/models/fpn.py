"""Feature Pyramid Network (FPN) neck with GroupNorm for small-batch stability."""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class FPNNeck(nn.Module):
    """Top-down FPN fusing ``[C2, C3, C4, C5]`` into ``[P2, P3, P4, P5]``."""

    def __init__(
        self,
        in_channels: Sequence[int],
        out_channels: int = 256,
        norm_groups: int = 32,
    ) -> None:
        super().__init__()
        if len(in_channels) != 4:
            raise ValueError(f"Expected 4 feature levels [C2..C5], got {len(in_channels)}")

        groups = math.gcd(norm_groups, out_channels)
        self.out_channels = int(out_channels)
        self.lateral_convs = nn.ModuleList(
            [nn.Conv2d(ch, out_channels, kernel_size=1) for ch in in_channels]
        )
        self.smooth_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                    nn.GroupNorm(groups, out_channels),
                    nn.SiLU(inplace=True),
                )
                for _ in in_channels
            ]
        )

    def forward(self, features: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        laterals = [conv(feat) for conv, feat in zip(self.lateral_convs, features)]
        for i in range(len(laterals) - 2, -1, -1):
            upsampled = F.interpolate(
                laterals[i + 1],
                size=laterals[i].shape[-2:],
                mode="nearest",
            )
            laterals[i] = laterals[i] + upsampled

        return [smooth(lat) for smooth, lat in zip(self.smooth_convs, laterals)]

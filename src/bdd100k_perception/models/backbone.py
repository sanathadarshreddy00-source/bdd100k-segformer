"""Modular pyramid backbones returning multi-scale feature maps [C2, C3, C4, C5]."""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class ConvNeXtBackbone(nn.Module):
    """ConvNeXt backbone returning strides [4, 8, 16, 32] feature maps."""

    _VARIANTS = {
        "convnext_tiny": (
            models.convnext_tiny,
            models.ConvNeXt_Tiny_Weights.DEFAULT,
            (96, 192, 384, 768),
        ),
        "convnext_small": (
            models.convnext_small,
            models.ConvNeXt_Small_Weights.DEFAULT,
            (96, 192, 384, 768),
        ),
    }

    def __init__(self, variant: str = "convnext_tiny", pretrained: bool = True) -> None:
        super().__init__()
        if variant not in self._VARIANTS:
            raise ValueError(f"Unsupported ConvNeXt variant {variant!r}")

        builder, default_weights, channels = self._VARIANTS[variant]
        weights = default_weights if pretrained else None
        net = builder(weights=weights)

        # net.features indices: (0,1)->stride 4, (2,3)->stride 8, (4,5)->stride 16, (6,7)->stride 32
        self.stage0 = nn.Sequential(net.features[0], net.features[1])
        self.stage1 = nn.Sequential(net.features[2], net.features[3])
        self.stage2 = nn.Sequential(net.features[4], net.features[5])
        self.stage3 = nn.Sequential(net.features[6], net.features[7])

        self.out_channels = list(channels)
        self.strides = [4, 8, 16, 32]

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        c2 = self.stage0(x)
        c3 = self.stage1(c2)
        c4 = self.stage2(c3)
        c5 = self.stage3(c4)
        return [c2, c3, c4, c5]


class ResNetBackbone(nn.Module):
    """ResNet backbone returning strides [4, 8, 16, 32] feature maps."""

    _VARIANTS = {
        "resnet34": (
            models.resnet34,
            models.ResNet34_Weights.DEFAULT,
            (64, 128, 256, 512),
        ),
        "resnet50": (
            models.resnet50,
            models.ResNet50_Weights.DEFAULT,
            (256, 512, 1024, 2048),
        ),
    }

    def __init__(self, variant: str = "resnet34", pretrained: bool = True) -> None:
        super().__init__()
        if variant not in self._VARIANTS:
            raise ValueError(f"Unsupported ResNet variant {variant!r}")

        builder, default_weights, channels = self._VARIANTS[variant]
        weights = default_weights if pretrained else None
        net = builder(weights=weights)

        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        self.layer4 = net.layer4

        self.out_channels = list(channels)
        self.strides = [4, 8, 16, 32]

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return [c2, c3, c4, c5]


def build_backbone(name: str = "convnext_tiny", pretrained: bool = True) -> nn.Module:
    """Build a multi-scale backbone returning ``[C2, C3, C4, C5]``."""
    if name.startswith("convnext"):
        return ConvNeXtBackbone(variant=name, pretrained=pretrained)
    if name.startswith("resnet"):
        return ResNetBackbone(variant=name, pretrained=pretrained)
    raise ValueError(f"Unknown backbone: {name!r}")

"""Model registry — uniform interface for all segmentation architectures.

Every model returned by build_model() exposes:
  forward(images) -> logits  [N, C, H, W]  at full input resolution
  named_parameters_grouped() -> (backbone_params, decoder_params)

This lets the trainer and optimizer code stay architecture-agnostic.
"""
import torch.nn as nn


# ─────────────────────────────────────────────────────────────
# Wrappers
# ─────────────────────────────────────────────────────────────

class SegFormerWrapper(nn.Module):
    """Wraps HuggingFace SegFormerForSemanticSegmentation.

    Upsamples the 1/4-resolution logits to full input resolution
    so the output contract matches all other models.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        from src.models.segformer import segformer_forward
        return segformer_forward(self.model, images, tuple(images.shape[-2:]))

    def named_parameters_grouped(self):
        """Split parameters into backbone (encoder) and decoder groups."""
        backbone, decoder = [], []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "segformer.encoder" in name:
                backbone.append(param)
            else:
                decoder.append(param)
        return backbone, decoder


class UNetWrapper(nn.Module):
    """Wraps a segmentation_models_pytorch UNet.

    The smp model already outputs full-resolution logits, so forward()
    is a direct pass-through.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        return self.model(images)

    def named_parameters_grouped(self):
        """Split parameters into encoder (backbone) and decoder groups."""
        backbone, decoder = [], []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "encoder" in name:
                backbone.append(param)
            else:
                decoder.append(param)
        return backbone, decoder


# ─────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────

def build_model(architecture: str, cfg: dict) -> nn.Module:
    """Build and wrap a segmentation model.

    Args:
        architecture: "segformer" | "unet"
        cfg:          full experiment config dict (model section used)

    Returns:
        Wrapped nn.Module with standard forward() and named_parameters_grouped()
    """
    model_cfg   = cfg["model"]
    num_classes = model_cfg["num_classes"]
    pretrained  = model_cfg.get("pretrained", True)

    if architecture == "segformer":
        from src.models.segformer import build_segformer
        model = build_segformer(
            backbone    = model_cfg["backbone"],
            num_classes = num_classes,
            pretrained  = pretrained,
        )
        return SegFormerWrapper(model)

    elif architecture == "unet":
        from src.models.unet import build_unet
        model = build_unet(
            encoder     = model_cfg.get("encoder", "resnet18"),
            num_classes = num_classes,
            pretrained  = pretrained,
        )
        return UNetWrapper(model)

    else:
        raise ValueError(
            f"Unknown architecture: '{architecture}'. Choose 'segformer' or 'unet'."
        )

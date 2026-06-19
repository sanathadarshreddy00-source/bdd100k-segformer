"""SegFormer model factory — wraps HuggingFace transformers.

Supports:
  - nvidia/mit-b2          (ImageNet pretrained backbone — baseline)
  - nvidia/mit-b0 .. b5    (other sizes)
  - nvidia/segformer-b2-finetuned-cityscapes-1024-1024  (Cityscapes stretch goal)
"""
import torch
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation, SegformerConfig


def build_segformer(backbone: str, num_classes: int, pretrained: bool = True):
    """Build a SegFormer model.

    Args:
        backbone:    HuggingFace model ID, e.g. "nvidia/mit-b2"
        num_classes: number of segmentation classes (19 for BDD100K)
        pretrained:  load pretrained backbone weights from HuggingFace

    Returns:
        SegformerForSemanticSegmentation instance
    """
    if pretrained:
        model = SegformerForSemanticSegmentation.from_pretrained(
            backbone,
            num_labels=num_classes,
            ignore_mismatched_sizes=True,  # allows changing num_labels safely
        )
    else:
        config = SegformerConfig.from_pretrained(backbone, num_labels=num_classes)
        model  = SegformerForSemanticSegmentation(config)

    return model


def segformer_forward(model, pixel_values: torch.Tensor, target_size: tuple) -> torch.Tensor:
    """Forward pass with logit upsampling.

    SegFormer outputs logits at 1/4 input resolution.
    This function upsamples them back to mask resolution before loss computation.

    Args:
        model:        SegformerForSemanticSegmentation
        pixel_values: [B, 3, H, W] tensor
        target_size:  (H, W) of the ground-truth mask

    Returns:
        Upsampled logits [B, num_classes, H, W]
    """
    outputs = model(pixel_values=pixel_values)
    logits  = outputs.logits  # [B, num_classes, H/4, W/4]

    return F.interpolate(
        logits,
        size=target_size,
        mode="bilinear",
        align_corners=False,
    )

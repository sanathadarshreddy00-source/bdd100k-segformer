"""UNet with configurable encoder via segmentation_models_pytorch.

Supports any smp-compatible encoder (resnet18, resnet34, efficientnet-b0, etc.).
Returns raw logits [N, C, H, W] at the same spatial resolution as the input.
"""
import segmentation_models_pytorch as smp


def build_unet(
    encoder: str     = "resnet18",
    num_classes: int = 19,
    pretrained: bool = True,
):
    """Build a UNet segmentation model.

    Args:
        encoder:     Encoder backbone name (e.g. "resnet18", "resnet34").
                     Full list: https://smp.readthedocs.io/en/latest/encoders.html
        num_classes: Number of segmentation output classes.
        pretrained:  Load ImageNet pretrained encoder weights.

    Returns:
        smp.Unet instance outputting logits [N, num_classes, H, W].
    """
    encoder_weights = "imagenet" if pretrained else None
    return smp.Unet(
        encoder_name    = encoder,
        encoder_weights = encoder_weights,
        in_channels     = 3,
        classes         = num_classes,
        activation      = None,   # raw logits — loss handles activation
    )

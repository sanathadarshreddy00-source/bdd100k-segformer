"""Colour-map overlay helpers for segmentation visualisation."""
from pathlib import Path
import numpy as np
import yaml


def load_palette(bdd100k_yaml_path):
    """Load class palette from configs/bdd100k.yaml.

    Returns:
        list of [R, G, B] lists, length == num_classes
    """
    with open(bdd100k_yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg["palette"]


def mask_to_color(mask, palette, ignore_index=255):
    """Convert a uint8 class-ID mask to an RGB colour image.

    Args:
        mask:         H×W numpy array, values 0..num_classes-1 or ignore_index
        palette:      list of [R, G, B] per class
        ignore_index: rendered as black (0, 0, 0)

    Returns:
        RGB numpy array H×W×3 uint8
    """
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_id, color in enumerate(palette):
        color_mask[mask == cls_id] = color
    return color_mask


def overlay_mask_on_image(image_rgb, mask, palette, alpha=0.5, ignore_index=255):
    """Blend a colour segmentation mask over the original image.

    Args:
        image_rgb: H×W×3 numpy array (uint8)
        mask:      H×W numpy array of class IDs
        palette:   list of [R, G, B]
        alpha:     blend weight for mask (0 = image only, 1 = mask only)

    Returns:
        blended H×W×3 numpy array uint8
    """
    color_mask = mask_to_color(mask, palette, ignore_index)
    blended = ((1 - alpha) * image_rgb + alpha * color_mask).astype(np.uint8)
    return blended

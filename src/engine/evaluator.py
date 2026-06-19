"""Evaluation engine with optional Test-Time Augmentation (TTA).

Public API:
    evaluate(model, loader, device, num_classes, use_tta=False)
      → dict(miou, pixel_acc, iou_per_class)
"""
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.utils.metrics import compute_miou, compute_pixel_accuracy
from src.models.segformer import segformer_forward


def _tta_predict(model, image: torch.Tensor) -> torch.Tensor:
    """Test-time augmentation: average predictions from 4 views.

    Views:
      1. Original image
      2. Horizontal flip (flipped back before averaging)
      3. Scale 0.75×  (resized back after prediction)
      4. Scale 1.25×  (resized back after prediction)

    Args:
        model: SegFormer (in eval mode, no_grad context assumed by caller)
        image: [1, 3, H, W] tensor on device

    Returns:
        Averaged softmax probabilities [1, num_classes, H, W]
    """
    _, _, H, W = image.shape
    probs_list = []

    views = [
        image,
        image.flip(-1),
        F.interpolate(image, scale_factor=0.75, mode="bilinear", align_corners=False),
        F.interpolate(image, scale_factor=1.25, mode="bilinear", align_corners=False),
    ]

    for i, view in enumerate(views):
        _, _, vh, vw = view.shape
        logits = segformer_forward(model, view, (vh, vw))
        probs  = logits.softmax(dim=1)

        # Flip predictions back for horizontal-flip view
        if i == 1:
            probs = probs.flip(-1)

        # Resize back to original H×W if scale was changed
        if (vh, vw) != (H, W):
            probs = F.interpolate(probs, size=(H, W), mode="bilinear", align_corners=False)

        probs_list.append(probs)

    return torch.stack(probs_list).mean(dim=0)


@torch.no_grad()
def evaluate(model, loader, device: str, num_classes: int, use_tta: bool = False) -> dict:
    """Full evaluation loop.

    Args:
        model:       SegFormer model
        loader:      validation DataLoader
        device:      torch device string
        num_classes: 19 for BDD100K
        use_tta:     whether to apply test-time augmentation (4× slower, +0.5–1 mIoU)

    Returns:
        dict: miou (float), pixel_acc (float), iou_per_class (numpy [num_classes])
    """
    model.eval()
    all_preds_list  = []
    all_target_list = []

    desc = "Evaluating (TTA)" if use_tta else "Evaluating"
    for batch in tqdm(loader, desc=desc):
        images = batch["image"].to(device)
        masks  = batch["mask"]

        if use_tta:
            # Process one image at a time for TTA
            batch_preds = []
            for i in range(images.shape[0]):
                probs = _tta_predict(model, images[i:i+1])
                batch_preds.append(probs.argmax(dim=1).cpu())
            preds = torch.cat(batch_preds, dim=0)
        else:
            logits = segformer_forward(model, images, tuple(masks.shape[-2:]))
            preds  = logits.argmax(dim=1).cpu()

        all_preds_list.append(preds)
        all_target_list.append(masks)

    all_preds   = torch.cat(all_preds_list)
    all_targets = torch.cat(all_target_list)

    miou, iou_per_class = compute_miou(all_preds, all_targets, num_classes)
    pixel_acc           = compute_pixel_accuracy(all_preds, all_targets)

    return {
        "miou":          miou,
        "pixel_acc":     pixel_acc,
        "iou_per_class": iou_per_class,
    }

"""Augmentation pipelines for BDD100K segmentation using Albumentations."""
import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_train_transforms(image_size: list, color_jitter: bool = True) -> A.Compose:
    """Training augmentation pipeline.

    Args:
        image_size:   [H, W] output crop size, e.g. [512, 512]
        color_jitter: whether to apply colour jitter

    Returns:
        Albumentations Compose transform
    """
    transforms = [
        A.RandomResizedCrop(
            size=(image_size[0], image_size[1]),
            scale=(0.25, 1.0),
            ratio=(0.75, 1.333),
        ),
        A.HorizontalFlip(p=0.5),
    ]

    if color_jitter:
        transforms.append(
            A.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1, p=0.8)
        )

    transforms += [
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ]

    return A.Compose(transforms)


def get_val_transforms(image_size: list) -> A.Compose:
    """Validation/test transform — resize only, no augmentation.

    Args:
        image_size: [H, W], e.g. [512, 512]
    """
    return A.Compose([
        A.Resize(height=image_size[0], width=image_size[1]),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

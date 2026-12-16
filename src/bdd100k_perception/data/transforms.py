"""Joint image, multi-mask, and 2D bounding-box transforms."""
from __future__ import annotations

import random

import cv2
import numpy as np
import torch

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _apply_photometric_jitter(image_rgb: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply mild brightness, contrast, and saturation jitter in float32 RGB."""
    img = image_rgb.astype(np.float32)
    b_scale = rng.uniform(0.8, 1.2)
    c_scale = rng.uniform(0.8, 1.2)
    s_scale = rng.uniform(0.8, 1.2)

    img = img * b_scale
    mean_rgb = img.mean(axis=(0, 1), keepdims=True)
    img = (img - mean_rgb) * c_scale + mean_rgb

    gray = (0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2])[..., None]
    img = (img - gray) * s_scale + gray
    return np.clip(img, 0.0, 255.0).astype(np.uint8)


class MultiTaskTransform:
    """Joint geometric & photometric transform for all four BDD100K tasks."""

    def __init__(
        self,
        target_hw: tuple[int, int] = (384, 640),
        is_train: bool = True,
        hflip_prob: float = 0.5,
        color_jitter_prob: float = 0.6,
        seed: int | None = None,
    ) -> None:
        self.target_h, self.target_w = int(target_hw[0]), int(target_hw[1])
        self.is_train = bool(is_train)
        self.hflip_prob = float(hflip_prob)
        self.color_jitter_prob = float(color_jitter_prob)
        self._rng = random.Random(seed) if seed is not None else random

    def __call__(
        self,
        image: np.ndarray,
        seg_mask: np.ndarray,
        drivable_mask: np.ndarray,
        lane_mask: np.ndarray,
        boxes: np.ndarray,
        box_labels: np.ndarray,
        tl_colors: np.ndarray,
    ) -> dict[str, torch.Tensor]:
        orig_h, orig_w = image.shape[:2]
        tw, th = self.target_w, self.target_h

        if (orig_h, orig_w) != (th, tw):
            image = cv2.resize(image, (tw, th), interpolation=cv2.INTER_LINEAR)
            seg_mask = cv2.resize(seg_mask, (tw, th), interpolation=cv2.INTER_NEAREST)
            drivable_mask = cv2.resize(drivable_mask, (tw, th), interpolation=cv2.INTER_NEAREST)
            lane_mask = cv2.resize(lane_mask, (tw, th), interpolation=cv2.INTER_NEAREST)

        boxes_out = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
        labels_out = np.asarray(box_labels, dtype=np.int64).reshape(-1).copy()
        tl_out = np.asarray(tl_colors, dtype=np.int64).reshape(-1).copy()

        if boxes_out.shape[0] > 0:
            sx = float(tw) / float(orig_w)
            sy = float(th) / float(orig_h)
            boxes_out[:, [0, 2]] *= sx
            boxes_out[:, [1, 3]] *= sy

        if self.is_train:
            if self._rng.random() < self.hflip_prob:
                image = np.ascontiguousarray(image[:, ::-1])
                seg_mask = np.ascontiguousarray(seg_mask[:, ::-1])
                drivable_mask = np.ascontiguousarray(drivable_mask[:, ::-1])
                lane_mask = np.ascontiguousarray(lane_mask[:, ::-1])
                if boxes_out.shape[0] > 0:
                    old_x1 = boxes_out[:, 0].copy()
                    old_x2 = boxes_out[:, 2].copy()
                    boxes_out[:, 0] = float(tw) - old_x2
                    boxes_out[:, 2] = float(tw) - old_x1

            if self._rng.random() < self.color_jitter_prob:
                image = _apply_photometric_jitter(image, self._rng)

        if boxes_out.shape[0] > 0:
            boxes_out[:, [0, 2]] = np.clip(boxes_out[:, [0, 2]], 0.0, float(tw))
            boxes_out[:, [1, 3]] = np.clip(boxes_out[:, [1, 3]], 0.0, float(th))
            valid = ((boxes_out[:, 2] - boxes_out[:, 0]) > 1.0) & (
                (boxes_out[:, 3] - boxes_out[:, 1]) > 1.0
            )
            boxes_out = boxes_out[valid]
            labels_out = labels_out[valid]
            tl_out = tl_out[valid]

        img_f = (image.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        img_tensor = torch.from_numpy(np.ascontiguousarray(img_f.transpose(2, 0, 1))).float()

        return {
            "image": img_tensor,
            "seg_mask": torch.from_numpy(np.ascontiguousarray(seg_mask)).long(),
            "drivable_mask": torch.from_numpy(np.ascontiguousarray(drivable_mask)).long(),
            "lane_mask": torch.from_numpy(np.ascontiguousarray(lane_mask)).long(),
            "boxes": torch.from_numpy(np.ascontiguousarray(boxes_out)).float(),
            "box_labels": torch.from_numpy(np.ascontiguousarray(labels_out)).long(),
            "tl_colors": torch.from_numpy(np.ascontiguousarray(tl_out)).long(),
        }

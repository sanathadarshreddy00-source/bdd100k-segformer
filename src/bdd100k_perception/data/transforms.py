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


def _apply_night_augmentation(
    image_rgb: np.ndarray,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize low-light dusk/night appearance via gamma, darkening, cast, and sensor noise."""
    img = image_rgb.astype(np.float32) / 255.0
    gamma = rng.uniform(1.8, 3.0)
    gain = rng.uniform(0.35, 0.65)
    # Mix between cool moonlight blue cast and sodium streetlamp amber cast
    if rng.random() < 0.5:
        cast = np.array([0.86, 0.93, 1.08], dtype=np.float32)
    else:
        cast = np.array([1.06, 0.93, 0.78], dtype=np.float32)

    dark = np.power(np.clip(img, 0.0, 1.0), gamma) * gain * cast * 255.0
    noise_std = rng.uniform(2.0, 6.0)
    noise = np_rng.normal(0.0, noise_std, size=dark.shape).astype(np.float32)
    return np.clip(dark + noise, 0.0, 255.0).astype(np.uint8)


def _place_on_canvas(
    arr: np.ndarray,
    *,
    target_h: int,
    target_w: int,
    src_y0: int,
    src_x0: int,
    dst_y0: int,
    dst_x0: int,
    copy_h: int,
    copy_w: int,
    pad_value: int,
) -> np.ndarray:
    """Copy a cropped region into a fixed-size canvas filled with ``pad_value``."""
    out_shape = (target_h, target_w) + arr.shape[2:]
    canvas = np.full(out_shape, pad_value, dtype=arr.dtype)
    canvas[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = arr[
        src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w
    ]
    return canvas


class MultiTaskTransform:
    """Joint geometric & photometric transform for all four BDD100K tasks."""

    def __init__(
        self,
        target_hw: tuple[int, int] = (384, 640),
        is_train: bool = True,
        hflip_prob: float = 0.5,
        color_jitter_prob: float = 0.6,
        scale_jitter: tuple[float, float] | None = None,
        night_aug_prob: float = 0.0,
        seed: int | None = None,
    ) -> None:
        self.target_h, self.target_w = int(target_hw[0]), int(target_hw[1])
        self.is_train = bool(is_train)
        self.hflip_prob = float(hflip_prob)
        self.color_jitter_prob = float(color_jitter_prob)
        self.night_aug_prob = float(night_aug_prob)
        if scale_jitter is not None:
            s_min, s_max = float(scale_jitter[0]), float(scale_jitter[1])
            if s_min <= 0.0 or s_min > s_max:
                raise ValueError(f"Invalid scale_jitter bounds: {scale_jitter!r}")
            self.scale_jitter: tuple[float, float] | None = (s_min, s_max)
        else:
            self.scale_jitter = None
        self._rng = random.Random(seed) if seed is not None else random
        self._np_rng = np.random.default_rng(seed)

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

        scale = (
            self._rng.uniform(self.scale_jitter[0], self.scale_jitter[1])
            if (self.is_train and self.scale_jitter is not None)
            else 1.0
        )
        if abs(scale - 1.0) < 1e-4:
            sh, sw = th, tw
        else:
            sh = max(32, int(round(th * scale)))
            sw = max(32, int(round(tw * scale)))

        if image.shape[:2] != (sh, sw):
            interp_img = cv2.INTER_AREA if sw < orig_w else cv2.INTER_LINEAR
            image = cv2.resize(image, (sw, sh), interpolation=interp_img)
        if seg_mask.shape[:2] != (sh, sw):
            seg_mask = cv2.resize(seg_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
        if drivable_mask.shape[:2] != (sh, sw):
            drivable_mask = cv2.resize(drivable_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
        if lane_mask.shape[:2] != (sh, sw):
            lane_mask = cv2.resize(lane_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)

        boxes_out = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
        labels_out = np.asarray(box_labels, dtype=np.int64).reshape(-1).copy()
        tl_out = np.asarray(tl_colors, dtype=np.int64).reshape(-1).copy()

        if boxes_out.shape[0] > 0:
            sx = float(sw) / float(orig_w)
            sy = float(sh) / float(orig_h)
            boxes_out[:, [0, 2]] *= sx
            boxes_out[:, [1, 3]] *= sy

        if (sh, sw) != (th, tw):
            if sw >= tw:
                src_x0 = self._rng.randint(0, sw - tw)
                dst_x0 = 0
                copy_w = tw
            else:
                src_x0 = 0
                dst_x0 = self._rng.randint(0, tw - sw)
                copy_w = sw

            if sh >= th:
                src_y0 = self._rng.randint(0, sh - th)
                dst_y0 = 0
                copy_h = th
            else:
                src_y0 = 0
                dst_y0 = self._rng.randint(0, th - sh)
                copy_h = sh

            place_kw = dict(
                target_h=th,
                target_w=tw,
                src_y0=src_y0,
                src_x0=src_x0,
                dst_y0=dst_y0,
                dst_x0=dst_x0,
                copy_h=copy_h,
                copy_w=copy_w,
            )
            image = _place_on_canvas(image, pad_value=0, **place_kw)
            seg_mask = _place_on_canvas(seg_mask, pad_value=255, **place_kw)
            drivable_mask = _place_on_canvas(drivable_mask, pad_value=0, **place_kw)
            lane_mask = _place_on_canvas(lane_mask, pad_value=0, **place_kw)

            if boxes_out.shape[0] > 0:
                boxes_out[:, [0, 2]] += float(dst_x0 - src_x0)
                boxes_out[:, [1, 3]] += float(dst_y0 - src_y0)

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

            if self._rng.random() < self.night_aug_prob:
                image = _apply_night_augmentation(image, self._rng, self._np_rng)
            elif self._rng.random() < self.color_jitter_prob:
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
            "seg_mask": torch.from_numpy(np.ascontiguousarray(seg_mask)).to(torch.uint8),
            "drivable_mask": torch.from_numpy(np.ascontiguousarray(drivable_mask)).to(torch.uint8),
            "lane_mask": torch.from_numpy(np.ascontiguousarray(lane_mask)).to(torch.uint8),
            "boxes": torch.from_numpy(np.ascontiguousarray(boxes_out)).float(),
            "box_labels": torch.from_numpy(np.ascontiguousarray(labels_out)).long(),
            "tl_colors": torch.from_numpy(np.ascontiguousarray(tl_out)).long(),
        }

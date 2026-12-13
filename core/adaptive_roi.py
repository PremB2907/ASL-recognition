"""
Adaptive and Legacy ROI Extraction for ASL-Fusion.

Supports:
- fixed_legacy: Fixed-padding ROI (reproducing asl_utils.preprocess_hand_crop)
- adaptive: Scale-dependent adaptive padding, boundary-safe cropping,
  aspect-ratio preservation, hand visibility assessment, and invalid ROI rejection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Union

import cv2
import numpy as np


@dataclass
class ROIResult:
    crop: Optional[np.ndarray]
    valid: bool
    reason: str
    padded_bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in source frame
    out_of_frame_ratio: float               # Fraction of requested padded box clipped by frame border
    hand_visibility_ratio: float            # Estimated fraction of hand landmarks inside frame
    crop_aspect_ratio: float


def _parse_bbox(hand_bbox: Union[dict, Sequence[int], np.ndarray]) -> Optional[Tuple[float, float, float, float]]:
    if isinstance(hand_bbox, dict):
        bbox = hand_bbox.get("bbox")
    else:
        bbox = hand_bbox
    if bbox is None or len(bbox) < 4:
        return None
    x, y, w, h = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(w) and math.isfinite(h)):
        return None
    if w <= 0 or h <= 0:
        return None
    return x, y, w, h


def extract_roi(
    img: np.ndarray,
    hand_bbox: Union[dict, Sequence[int], np.ndarray],
    img_size: int = 300,
    strategy: str = "adaptive",
    fixed_offset: int = 20,
    adaptive_pad_ratio: float = 0.18,
    min_pad: int = 12,
    max_pad: int = 80,
    min_hand_size_px: int = 16,
    max_out_of_frame_ratio: float = 0.65,
    landmarks_px: Optional[np.ndarray] = None,
    pad_color: int = 255,
) -> ROIResult:
    """
    Extract a standardized square ROI from a BGR frame.

    Note: This performs boundary-safe cropping and square canvas padding;
    it does NOT perform semantic background removal.
    """
    if img is None or img.size == 0 or img.ndim < 2:
        return ROIResult(None, False, "empty_image", (0, 0, 0, 0), 1.0, 0.0, 0.0)

    parsed = _parse_bbox(hand_bbox)
    if parsed is None:
        return ROIResult(None, False, "invalid_bbox", (0, 0, 0, 0), 1.0, 0.0, 0.0)

    x, y, w, h = parsed
    if w < min_hand_size_px or h < min_hand_size_px:
        return ROIResult(None, False, "hand_too_small", (0, 0, 0, 0), 1.0, 0.0, 0.0)

    img_h, img_w = img.shape[:2]

    if strategy == "fixed_legacy":
        pad_x = float(fixed_offset)
        pad_y = float(fixed_offset)
    elif strategy == "adaptive":
        scale_dim = max(w, h)
        pad = max(float(min_pad), min(float(max_pad), adaptive_pad_ratio * scale_dim))
        pad_x = pad
        pad_y = pad
    else:
        raise ValueError(f"Unknown ROI strategy: {strategy}")

    req_x1 = x - pad_x
    req_y1 = y - pad_y
    req_x2 = x + w + pad_x
    req_y2 = y + h + pad_y
    req_area = max(1.0, (req_x2 - req_x1) * (req_y2 - req_y1))

    x1 = max(0, int(math.floor(req_x1)))
    y1 = max(0, int(math.floor(req_y1)))
    x2 = min(img_w, int(math.ceil(req_x2)))
    y2 = min(img_h, int(math.ceil(req_y2)))

    if x2 <= x1 or y2 <= y1:
        return ROIResult(None, False, "bbox_outside_frame", (x1, y1, x2, y2), 1.0, 0.0, 0.0)

    kept_area = float((x2 - x1) * (y2 - y1))
    out_of_frame_ratio = max(0.0, min(1.0, 1.0 - (kept_area / req_area)))

    if landmarks_px is not None and len(landmarks_px) > 0:
        in_x = (landmarks_px[:, 0] >= 0) & (landmarks_px[:, 0] < img_w)
        in_y = (landmarks_px[:, 1] >= 0) & (landmarks_px[:, 1] < img_h)
        hand_visibility = float(np.mean(in_x & in_y))
    else:
        # Estimate visibility from raw bbox overlap with frame
        bx1 = max(0.0, x)
        by1 = max(0.0, y)
        bx2 = min(float(img_w), x + w)
        by2 = min(float(img_h), y + h)
        vis_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        hand_visibility = max(0.0, min(1.0, vis_area / max(1.0, w * h)))

    if strategy == "adaptive" and out_of_frame_ratio > max_out_of_frame_ratio:
        return ROIResult(
            None, False, "excessive_out_of_frame_clipping",
            (x1, y1, x2, y2), out_of_frame_ratio, hand_visibility, 0.0
        )

    img_crop = img[y1:y2, x1:x2]
    if img_crop.size == 0:
        return ROIResult(None, False, "empty_crop", (x1, y1, x2, y2), out_of_frame_ratio, hand_visibility, 0.0)

    crop_h, crop_w = img_crop.shape[:2]
    aspect = crop_h / float(max(1, crop_w))

    channels = 1 if img.ndim == 2 else img.shape[2]
    if channels == 1:
        canvas = np.full((img_size, img_size), pad_color, dtype=np.uint8)
    else:
        canvas = np.full((img_size, img_size, channels), pad_color, dtype=np.uint8)

    if aspect > 1.0:
        scale = img_size / float(crop_h)
        w_cal = min(img_size, max(1, math.ceil(scale * crop_w)))
        resized = cv2.resize(img_crop, (w_cal, img_size), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
        gap = (img_size - w_cal) // 2
        canvas[:, gap:gap + w_cal] = resized
    else:
        scale = img_size / float(crop_w)
        h_cal = min(img_size, max(1, math.ceil(scale * crop_h)))
        resized = cv2.resize(img_crop, (img_size, h_cal), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
        gap = (img_size - h_cal) // 2
        canvas[gap:gap + h_cal, :] = resized

    return ROIResult(
        crop=canvas,
        valid=True,
        reason="ok",
        padded_bbox=(x1, y1, x2, y2),
        out_of_frame_ratio=round(out_of_frame_ratio, 4),
        hand_visibility_ratio=round(hand_visibility, 4),
        crop_aspect_ratio=round(aspect, 4),
    )


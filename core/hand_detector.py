"""
Maintained MediaPipe Tasks-based hand detector and 21-landmark extractor
using the repository's hand_landmarker.task model.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision


@dataclass
class HandDetection:
    bbox: Tuple[int, int, int, int]  # (x, y, w, h) in pixels
    landmarks_px: np.ndarray         # (21, 3) pixel x, y, relative z
    landmarks_norm: np.ndarray       # (21, 3) normalized [0, 1] x, y, z
    world_landmarks: Optional[np.ndarray]  # (21, 3) meters if available
    handedness: str                  # "Left" or "Right" or "Unknown"
    handedness_score: float          # MediaPipe handedness classification score


class MediaPipeTaskHandDetector:
    """Wrapper around MediaPipe Tasks HandLandmarker (IMAGE running mode)."""

    def __init__(
        self,
        model_path: str | Path = "hand_landmarker.task",
        max_hands: int = 1,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Hand landmarker task file not found: {model_path}")

        base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=max_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)

    def detect(self, bgr_image: np.ndarray) -> List[HandDetection]:
        """Detect hands and 21 landmarks from a BGR OpenCV image."""
        if bgr_image is None or bgr_image.size == 0:
            return []

        h, w = bgr_image.shape[:2]
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)

        detections: List[HandDetection] = []
        if not result.hand_landmarks:
            return detections

        for idx, lm_list in enumerate(result.hand_landmarks):
            norm_arr = np.array([[lm.x, lm.y, lm.z] for lm in lm_list], dtype=np.float32)
            px_arr = np.zeros_like(norm_arr)
            px_arr[:, 0] = norm_arr[:, 0] * w
            px_arr[:, 1] = norm_arr[:, 1] * h
            px_arr[:, 2] = norm_arr[:, 2] * w

            xs = px_arr[:, 0]
            ys = px_arr[:, 1]
            x_min = max(0, int(np.floor(xs.min())))
            y_min = max(0, int(np.floor(ys.min())))
            x_max = min(w, int(np.ceil(xs.max())))
            y_max = min(h, int(np.ceil(ys.max())))
            bbox = (x_min, y_min, max(1, x_max - x_min), max(1, y_max - y_min))

            world_arr = None
            if result.hand_world_landmarks and idx < len(result.hand_world_landmarks):
                world_arr = np.array(
                    [[lm.x, lm.y, lm.z] for lm in result.hand_world_landmarks[idx]],
                    dtype=np.float32,
                )

            handedness_label = "Unknown"
            handedness_score = 0.0
            if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                cat = result.handedness[idx][0]
                handedness_label = cat.category_name or "Unknown"
                handedness_score = float(cat.score)

            detections.append(
                HandDetection(
                    bbox=bbox,
                    landmarks_px=px_arr,
                    landmarks_norm=norm_arr,
                    world_landmarks=world_arr,
                    handedness=handedness_label,
                    handedness_score=handedness_score,
                )
            )

        return detections

    def close(self) -> None:
        if hasattr(self, "_landmarker") and self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


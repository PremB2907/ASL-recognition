"""
Reliability-Gated Visual-Geometric Feature Fusion for ASL-Fusion.

Implements ablation variants:
- concat: Simple concatenation [z_visual, z_geometry]
- fixed: Fixed scalar weight alpha * z_visual + (1 - alpha) * z_geometry
- learned_gate: g = sigmoid(W * [z_visual, z_geometry] + b)
- reliability_gate: g = sigmoid(W * [z_visual, z_geometry, q] + b),
                    z_fused = g * z_visual + (1 - g) * z_geometry
with optional modality dropout during training and interpretable gate outputs.
"""

from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

from core.landmark_features import LANDMARK_FEATURE_DIM
from models.landmark_encoder import build_landmark_encoder
from models.visual_encoder import build_visual_backbone

QUALITY_FEATURE_DIM = 7


def compute_quality_indicators(
    roi_bgr: np.ndarray | None,
    hand_visibility: float,
    landmark_available: float,
    landmark_stability: float,
    out_of_frame_ratio: float,
) -> np.ndarray:
    """
    Compute 7-D observable input quality vector `q`:
    [sharpness_norm, brightness_norm, contrast_norm,
     hand_visibility, landmark_available, landmark_stability, out_of_frame_ratio]
    All values are bounded in [0, 1]. Never invents unsupported MediaPipe scores.
    """
    if roi_bgr is not None and roi_bgr.size > 0:
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY) if roi_bgr.ndim == 3 else roi_bgr
        sharpness = min(1.0, float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 1000.0)
        brightness = float(np.mean(gray)) / 255.0
        contrast = min(1.0, float(np.std(gray)) / 80.0)
    else:
        sharpness, brightness, contrast = 0.0, 0.0, 0.0

    q = np.array([
        np.clip(sharpness, 0.0, 1.0),
        np.clip(brightness, 0.0, 1.0),
        np.clip(contrast, 0.0, 1.0),
        np.clip(float(hand_visibility), 0.0, 1.0),
        np.clip(float(landmark_available), 0.0, 1.0),
        np.clip(float(landmark_stability), 0.0, 1.0),
        np.clip(float(out_of_frame_ratio), 0.0, 1.0),
    ], dtype=np.float32)
    return q


class ModalityDropout(layers.Layer):
    """Randomly zeros out one modality during training to prevent over-reliance."""

    def __init__(self, drop_prob: float = 0.15, **kwargs):
        super().__init__(**kwargs)
        self.drop_prob = drop_prob

    def call(self, inputs, training=None):
        z_v, z_g = inputs
        if not training or self.drop_prob <= 0.0:
            return z_v, z_g
        batch = tf.shape(z_v)[0]
        r = tf.random.uniform((batch, 1), 0.0, 1.0)
        # With prob drop_prob/2 drop visual, with prob drop_prob/2 drop geometry
        keep_v = tf.cast(r >= (self.drop_prob * 0.5), z_v.dtype)
        keep_g = tf.cast(
            (r < (self.drop_prob * 0.5)) | (r >= self.drop_prob),
            z_g.dtype,
        )
        return z_v * keep_v, z_g * keep_g

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"drop_prob": self.drop_prob})
        return cfg


def build_fusion_model(
    num_classes: int = 24,
    backbone_name: str = "mobilenet_v2",
    visual_input_shape: Tuple[int, int, int] = (224, 224, 3),
    landmark_dim: int = LANDMARK_FEATURE_DIM,
    quality_dim: int = QUALITY_FEATURE_DIM,
    embedding_dim: int = 128,
    fusion_mode: str = "reliability_gate",
    fixed_alpha: float = 0.5,
    modality_dropout: float = 0.15,
    weights: str | None = "imagenet",
) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """
    Build an ASL-Fusion model returning `(model, visual_base_backbone)`.
    Outputs dict or list: `[class_probs, gate_weights]` for `learned_gate` / `reliability_gate`,
    or `class_probs` for `concat` / `fixed` (wrapped uniformly in a dict output).
    """
    vis_enc, vis_base = build_visual_backbone(
        backbone_name=backbone_name,
        input_shape=visual_input_shape,
        weights=weights,
        embedding_dim=embedding_dim,
    )
    lm_enc = build_landmark_encoder(input_dim=landmark_dim, embedding_dim=embedding_dim)

    vis_in = vis_enc.input
    lm_in = lm_enc.input
    q_in = layers.Input(shape=(quality_dim,), name="quality_input")

    z_v = vis_enc.output
    z_g = lm_enc.output

    if modality_dropout > 0.0:
        z_v, z_g = ModalityDropout(drop_prob=modality_dropout, name="modality_dropout")([z_v, z_g])

    mode = fusion_mode.lower()
    if mode == "concat":
        z_fused = layers.Concatenate(name="fusion_concat")([z_v, z_g])
        gate = layers.Lambda(lambda t: tf.ones_like(t) * 0.5, name="gate_weights")(z_v)
    elif mode == "fixed":
        a = float(fixed_alpha)
        z_fused = layers.Lambda(lambda pair: a * pair[0] + (1.0 - a) * pair[1], name="fusion_fixed")([z_v, z_g])
        gate = layers.Lambda(lambda t: tf.ones_like(t) * a, name="gate_weights")(z_v)
    elif mode == "learned_gate":
        gate_in = layers.Concatenate(name="gate_input")([z_v, z_g])
        gate = layers.Dense(embedding_dim, activation="sigmoid", name="gate_weights")(gate_in)
        z_fused = layers.Lambda(
            lambda trio: trio[0] * trio[1] + (1.0 - trio[0]) * trio[2],
            name="fusion_gated",
        )([gate, z_v, z_g])
    elif mode == "reliability_gate":
        gate_in = layers.Concatenate(name="gate_input")([z_v, z_g, q_in])
        gate_h = layers.Dense(64, activation="relu", name="gate_hidden")(gate_in)
        gate = layers.Dense(embedding_dim, activation="sigmoid", name="gate_weights")(gate_h)
        z_fused = layers.Lambda(
            lambda trio: trio[0] * trio[1] + (1.0 - trio[0]) * trio[2],
            name="fusion_reliability_gated",
        )([gate, z_v, z_g])
    else:
        raise ValueError(f"Unknown fusion_mode: {fusion_mode}")

    x = layers.BatchNormalization(name="fusion_bn")(z_fused)
    x = layers.Dropout(0.3, name="fusion_drop")(x)
    x = layers.Dense(128, activation="relu", name="fusion_dense")(x)
    probs = layers.Dense(num_classes, activation="softmax", name="class_probs")(x)

    model = models.Model(
        inputs=[vis_in, lm_in, q_in],
        outputs={"class_probs": probs, "gate_weights": gate},
        name=f"asl_fusion_{mode}",
    )
    return model, vis_base


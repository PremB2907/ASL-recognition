"""
Unified Model Factory for ASL-Fusion visual baselines, geometry-only models,
multimodal fusion models, and dynamic motion encoders.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import tensorflow as tf
from tensorflow.keras import layers, models

from models.adaptive_fusion import build_fusion_model
from models.landmark_encoder import build_geometry_classifier
from models.motion_encoder import build_motion_encoder
from models.visual_encoder import build_visual_backbone


def build_visual_classifier(
    backbone_name: str = "mobilenet_v2",
    num_classes: int = 24,
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    weights: str | None = "imagenet",
    dropout_rate: float = 0.35,
) -> Tuple[tf.keras.Model, tf.keras.Model]:
    vis_enc, vis_base = build_visual_backbone(
        backbone_name=backbone_name,
        input_shape=input_shape,
        weights=weights,
        embedding_dim=256,
    )
    x = layers.Dropout(dropout_rate, name="cls_dropout")(vis_enc.output)
    out = layers.Dense(num_classes, activation="softmax", name="class_probs")(x)
    model = models.Model(vis_enc.input, out, name=f"visual_cls_{backbone_name}")
    return model, vis_base


def summarize_model_complexity(model: tf.keras.Model) -> Dict[str, Any]:
    total_params = int(model.count_params())
    trainable_params = int(sum(tf.keras.backend.count_params(w) for w in model.trainable_weights))
    non_trainable = total_params - trainable_params
    return {
        "model_name": model.name,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "non_trainable_params": non_trainable,
    }


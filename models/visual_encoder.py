"""
Configurable visual encoders and architecture-specific preprocessing
for ASL-Fusion baselines and multimodal fusion.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models


def get_visual_preprocessor(backbone_name: str):
    """
    Return architecture-specific preprocessing function mapping uint8 RGB [0, 255]
    to the expected float32 input range.
    """
    name = backbone_name.lower()
    if name == "mobilenet_v2_legacy":
        # Legacy train_model.py used [0, 1] instead of ImageNet [-1, 1]
        return lambda x: tf.cast(x, tf.float32) / 255.0
    if name == "mobilenet_v2":
        return lambda x: tf.keras.applications.mobilenet_v2.preprocess_input(tf.cast(x, tf.float32))
    if name == "mobilenet_v3_small":
        return lambda x: tf.keras.applications.mobilenet_v3.preprocess_input(tf.cast(x, tf.float32))
    if name == "efficientnet_v2_b0":
        return lambda x: tf.keras.applications.efficientnet_v2.preprocess_input(tf.cast(x, tf.float32))
    if name == "custom_cnn":
        return lambda x: tf.cast(x, tf.float32) / 255.0
    raise ValueError(f"Unknown visual backbone: {backbone_name}")


def build_visual_backbone(
    backbone_name: str = "mobilenet_v2",
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    weights: str | None = "imagenet",
    embedding_dim: int = 128,
) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """
    Build a visual encoder returning (feature_extractor_model, base_backbone).
    `feature_extractor_model` maps preprocessed RGB image -> L2-normalized/projected embedding (embedding_dim,).
    """
    name = backbone_name.lower()
    inp = layers.Input(shape=input_shape, name="visual_input")

    if name in ("mobilenet_v2", "mobilenet_v2_legacy"):
        base = tf.keras.applications.MobileNetV2(
            weights=weights, include_top=False, input_shape=input_shape
        )
        x = base(inp)
        x = layers.GlobalAveragePooling2D(name="visual_gap")(x)
    elif name == "mobilenet_v3_small":
        base = tf.keras.applications.MobileNetV3Small(
            weights=weights, include_top=False, input_shape=input_shape
        )
        x = base(inp)
        x = layers.GlobalAveragePooling2D(name="visual_gap")(x)
    elif name == "efficientnet_v2_b0":
        base = tf.keras.applications.EfficientNetV2B0(
            weights=weights, include_top=False, input_shape=input_shape
        )
        x = base(inp)
        x = layers.GlobalAveragePooling2D(name="visual_gap")(x)
    elif name == "custom_cnn":
        x = layers.Conv2D(32, 3, strides=2, padding="same", activation="relu")(inp)
        x = layers.BatchNormalization()(x)
        x = layers.SeparableConv2D(64, 3, strides=2, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.SeparableConv2D(128, 3, strides=2, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.SeparableConv2D(256, 3, strides=2, padding="same", activation="relu")(x)
        x = layers.GlobalAveragePooling2D(name="visual_gap")(x)
        base = models.Model(inp, x, name="custom_cnn_base")
        emb = layers.BatchNormalization()(x)
        emb = layers.Dense(embedding_dim, activation="relu", name="visual_embedding")(emb)
        return models.Model(inp, emb, name="visual_encoder_custom_cnn"), base
    else:
        raise ValueError(f"Unknown visual backbone: {backbone_name}")

    x = layers.BatchNormalization(name="visual_bn")(x)
    emb = layers.Dense(embedding_dim, activation="relu", name="visual_embedding")(x)
    return models.Model(inp, emb, name=f"visual_encoder_{name}"), base


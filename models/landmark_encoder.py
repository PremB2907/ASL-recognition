"""
Lightweight MLP-based geometric landmark encoder for 21-point hand landmarks.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models

from core.landmark_features import LANDMARK_FEATURE_DIM


def build_landmark_encoder(
    input_dim: int = LANDMARK_FEATURE_DIM,
    embedding_dim: int = 128,
    dropout_rate: float = 0.2,
) -> tf.keras.Model:
    """
    Encode 154-D geometric landmark features into a `embedding_dim`-D representation.
    """
    inp = layers.Input(shape=(input_dim,), name="landmark_input")
    x = layers.LayerNormalization(name="lm_ln_in")(inp)
    x = layers.Dense(192, activation="gelu", name="lm_dense_1")(x)
    x = layers.Dropout(dropout_rate, name="lm_drop_1")(x)
    x = layers.Dense(192, activation="gelu", name="lm_dense_2")(x)
    x = layers.Dropout(dropout_rate, name="lm_drop_2")(x)
    emb = layers.Dense(embedding_dim, activation="relu", name="landmark_embedding")(x)
    return models.Model(inp, emb, name="landmark_encoder")


def build_geometry_classifier(
    num_classes: int = 24,
    input_dim: int = LANDMARK_FEATURE_DIM,
    embedding_dim: int = 128,
    dropout_rate: float = 0.25,
) -> tf.keras.Model:
    """Standalone geometry-only classifier (Ablation A4)."""
    enc = build_landmark_encoder(input_dim=input_dim, embedding_dim=embedding_dim, dropout_rate=dropout_rate)
    x = layers.Dropout(dropout_rate, name="geom_head_drop")(enc.output)
    out = layers.Dense(num_classes, activation="softmax", name="class_probs")(x)
    return models.Model(enc.input, out, name="geometry_classifier")


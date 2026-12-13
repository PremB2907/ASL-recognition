"""
Lightweight GRU-based motion encoder for dynamic ASL letters (J, Z)
and dynamic distractors / transitions.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models


def build_motion_encoder(
    seq_len: int = 32,
    feature_dim: int = 173,
    num_classes: int = 5,
    gru_units: int = 64,
    dropout_rate: float = 0.25,
) -> tf.keras.Model:
    """
    Classify timestamped landmark-motion sequences into dynamic classes
    (e.g., J, Z, STATIC_DISTRACTOR, NON_TARGET_MOTION, NO_HAND).
    """
    inp = layers.Input(shape=(seq_len, feature_dim), name="motion_sequence_input")
    x = layers.Masking(mask_value=0.0, name="motion_mask")(inp)
    x = layers.GRU(gru_units, return_sequences=True, dropout=dropout_rate, name="motion_gru_1")(x)
    x = layers.GRU(gru_units // 2, return_sequences=False, dropout=dropout_rate, name="motion_gru_2")(x)
    x = layers.Dense(64, activation="relu", name="motion_dense")(x)
    x = layers.Dropout(dropout_rate, name="motion_drop")(x)
    out = layers.Dense(num_classes, activation="softmax", name="motion_probs")(x)
    return models.Model(inp, out, name="motion_gru_classifier")


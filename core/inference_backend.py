"""
Optional inference backends for ASL-Fusion:
- TFGPUCompiledBackend: TensorFlow @tf.function compiled inference (GPU/CPU)
- TFLiteXNNPACKCPUBackend: TensorFlow Lite XNNPACK CPU inference
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import tensorflow as tf


class TFGPUCompiledBackend:
    """Compiled TensorFlow inference backend using @tf.function."""

    def __init__(self, model_path: str | Path):
        self.model_path = Path(model_path)
        self.model = tf.keras.models.load_model(str(self.model_path), compile=False)

        @tf.function(experimental_relax_shapes=True)
        def _fn(x):
            return self.model(x, training=False)

        self._fn = _fn

    def predict_probs(self, x_batch: np.ndarray, batch_size: int = 32) -> np.ndarray:
        chunks = []
        for i in range(0, len(x_batch), batch_size):
            out = self._fn(tf.convert_to_tensor(x_batch[i:i + batch_size], dtype=tf.float32))
            chunks.append(out["class_probs"].numpy() if isinstance(out, dict) else out.numpy())
        return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 0), dtype=np.float32)


class TFLiteXNNPACKCPUBackend:
    """CPU-optimized TensorFlow Lite XNNPACK inference backend."""

    def __init__(self, tflite_bytes: bytes):
        self.tflite_bytes = tflite_bytes
        self.interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
        self.interpreter.allocate_tensors()
        self._in_det = self.interpreter.get_input_details()[0]
        self._out_det = self.interpreter.get_output_details()[0]

    @classmethod
    def from_keras_model(cls, model: tf.keras.Model) -> "TFLiteXNNPACKCPUBackend":
        conv = tf.lite.TFLiteConverter.from_keras_model(model)
        return cls(conv.convert())

    @classmethod
    def from_keras_path(cls, model_path: str | Path) -> "TFLiteXNNPACKCPUBackend":
        model = tf.keras.models.load_model(str(model_path), compile=False)
        return cls.from_keras_model(model)

    def predict_single(self, x_single: np.ndarray) -> np.ndarray:
        arr = np.asarray(x_single, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[np.newaxis, ...]
        self.interpreter.set_tensor(self._in_det["index"], arr)
        self.interpreter.invoke()
        return self.interpreter.get_tensor(self._out_det["index"])[0]

    def predict_probs(self, x_batch: np.ndarray) -> np.ndarray:
        return np.stack([self.predict_single(x_batch[i]) for i in range(len(x_batch))], axis=0)

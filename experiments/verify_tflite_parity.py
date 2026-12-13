#!/usr/bin/env python3
"""
Verify numerical prediction parity, accuracy, Macro-F1, model size,
and latency between TensorFlow compiled inference and TFLite XNNPACK CPU.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.inference_backend import TFGPUCompiledBackend, TFLiteXNNPACKCPUBackend
from experiments.benchmark_cpu import summarize_latencies
from experiments.common import load_split_arrays


def main():
    model_path = ROOT / "sign_model.h5"
    split_csv = ROOT / "research" / "protocols" / "split_protocol_a_seed42.csv"
    classes = [chr(c) for c in range(ord("A"), ord("Z") + 1)]

    data = load_split_arrays(split_csv, classes=classes, img_size=300)
    x_te_u8, y_te = data["test"]
    x_te = x_te_u8.astype(np.float32) / 255.0

    tf_backend = TFGPUCompiledBackend(model_path)
    tflite_backend = TFLiteXNNPACKCPUBackend.from_keras_model(tf_backend.model)

    # Warm-up
    _ = tf_backend.predict_probs(x_te[:1])
    _ = tflite_backend.predict_single(x_te[:1])

    probs_tf = tf_backend.predict_probs(x_te)
    probs_tflite = tflite_backend.predict_probs(x_te)

    pred_tf = np.argmax(probs_tf, axis=1)
    pred_tflite = np.argmax(probs_tflite, axis=1)

    abs_diff = np.abs(probs_tf - probs_tflite)
    top1_agree = float(np.mean(pred_tf == pred_tflite))

    # Latency (100 batch-1 iters after 20 warmup)
    x1 = x_te[:1]
    for _ in range(20):
        _ = tf_backend.predict_probs(x1)
        _ = tflite_backend.predict_single(x1)

    lat_tf, lat_tflite = [], []
    for _ in range(100):
        t0 = time.perf_counter()
        _ = tf_backend.predict_probs(x1)
        lat_tf.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        _ = tflite_backend.predict_single(x1)
        lat_tflite.append((time.perf_counter() - t1) * 1000.0)

    out = {
        "model_evaluated": "sign_model.h5",
        "note": "Legacy model parity only; newly trained ASL-Fusion models must be benchmarked separately.",
        "test_samples": int(len(y_te)),
        "top1_agreement": round(top1_agree, 6),
        "max_abs_prob_diff": round(float(np.max(abs_diff)), 8),
        "mean_abs_prob_diff": round(float(np.mean(abs_diff)), 8),
        "tf_accuracy": round(float(accuracy_score(y_te, pred_tf)), 6),
        "tflite_accuracy": round(float(accuracy_score(y_te, pred_tflite)), 6),
        "tf_macro_f1": round(float(f1_score(y_te, pred_tf, average="macro", zero_division=0)), 6),
        "tflite_macro_f1": round(float(f1_score(y_te, pred_tflite, average="macro", zero_division=0)), 6),
        "keras_h5_size_mb": round(model_path.stat().st_size / (1024 * 1024), 3),
        "tflite_size_mb": round(len(tflite_backend.tflite_bytes) / (1024 * 1024), 3),
        "tf_compiled_latency": summarize_latencies(lat_tf),
        "tflite_xnnpack_cpu_latency": summarize_latencies(lat_tflite),
    }
    out_path = ROOT / "research" / "evidence" / "hardware" / "tflite_parity_legacy.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()


#!/usr/bin/env python3
"""
Controlled execution-path benchmark comparing identical model (sign_model.h5),
identical input (1, 300, 300, 3) float32, and identical warmup/iteration counts:
- model.predict(x, batch_size=1)
- direct model(x, training=False)
- @tf.function compiled inference
- TFLite (XNNPACK) inference on CPU
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.benchmark_cpu import summarize_latencies


def run_bench(device_mode: str, warmup: int, iters: int) -> dict:
    if device_mode == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    model = tf.keras.models.load_model(str(ROOT / "sign_model.h5"), compile=False)
    rng = np.random.default_rng(42)
    x_np = rng.random((1, 300, 300, 3), dtype=np.float32)
    x_tf = tf.constant(x_np)

    results = {
        "device_mode": device_mode,
        "gpus_visible": len(gpus),
        "warmup": warmup,
        "iters": iters,
        "paths": {},
    }

    # 1. model.predict()
    for _ in range(min(5, warmup)):
        _ = model.predict(x_np, batch_size=1, verbose=0)
    lat = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = model.predict(x_np, batch_size=1, verbose=0)
        lat.append((time.perf_counter() - t0) * 1000.0)
    results["paths"]["model_predict"] = summarize_latencies(lat)

    # 2. Direct invocation model(x, training=False)
    for _ in range(warmup):
        _ = model(x_tf, training=False).numpy()
    lat = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = model(x_tf, training=False).numpy()
        lat.append((time.perf_counter() - t0) * 1000.0)
    results["paths"]["direct_call"] = summarize_latencies(lat)

    # 3. @tf.function compiled inference
    @tf.function
    def _fn(inp):
        return model(inp, training=False)

    for _ in range(warmup):
        _ = _fn(x_tf).numpy()
    lat = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = _fn(x_tf).numpy()
        lat.append((time.perf_counter() - t0) * 1000.0)
    results["paths"]["tf_function"] = summarize_latencies(lat)

    # 4. TFLite (CPU XNNPACK)
    if device_mode == "cpu":
        conv = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_bytes = conv.convert()
        interp = tf.lite.Interpreter(model_content=tflite_bytes)
        interp.allocate_tensors()
        in_idx = interp.get_input_details()[0]["index"]
        out_idx = interp.get_output_details()[0]["index"]

        for _ in range(warmup):
            interp.set_tensor(in_idx, x_np)
            interp.invoke()
            _ = interp.get_tensor(out_idx)
        lat = []
        for _ in range(iters):
            t0 = time.perf_counter()
            interp.set_tensor(in_idx, x_np)
            interp.invoke()
            _ = interp.get_tensor(out_idx)
            lat.append((time.perf_counter() - t0) * 1000.0)
        results["paths"]["tflite_cpu_xnnpack"] = summarize_latencies(lat)

    return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark execution paths on CPU or GPU")
    parser.add_argument("--device", choices=["cpu", "gpu"], required=True)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    res = run_bench(args.device, args.warmup, args.iters)
    out_path = args.out_json or (ROOT / "research" / "evidence" / "hardware" / f"exec_paths_{args.device}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()


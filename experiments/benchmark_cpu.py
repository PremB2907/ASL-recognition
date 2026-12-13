#!/usr/bin/env python3
"""
Isolated CPU-only batch-size-1 inference benchmark.
Must be invoked with CUDA_VISIBLE_DEVICES="" (enforced before importing TF).
"""

from __future__ import annotations

import os
import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def summarize_latencies(lat_ms: list) -> dict:
    arr = np.asarray(lat_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "iterations": int(len(arr)),
        "mean_ms": round(mean_ms, 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p90_ms": round(float(np.percentile(arr, 90)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "std_ms": round(float(np.std(arr)), 3),
        "sustained_fps": round(1000.0 / max(1e-6, mean_ms), 2),
    }


def main():
    parser = argparse.ArgumentParser(description="CPU-only batch-size-1 inference benchmark")
    parser.add_argument("--model-path", type=Path, default=ROOT / "sign_model.h5")
    parser.add_argument("--img-size", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--out-json", type=Path, default=ROOT / "research" / "evidence" / "hardware" / "benchmark_cpu.json")
    args = parser.parse_args()

    model = tf.keras.models.load_model(str(args.model_path), compile=False)

    @tf.function
    def _fwd(x):
        return model(x, training=False)

    x = tf.random.uniform((1, args.img_size, args.img_size, 3), dtype=tf.float32)
    for _ in range(args.warmup):
        _ = _fwd(x).numpy()

    lat_ms = []
    for _ in range(args.iters):
        t0 = time.perf_counter()
        _ = _fwd(x).numpy()
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

    res = {
        "device": "CPU_ONLY",
        "model_path": str(args.model_path.relative_to(ROOT)),
        "model_size_mb": round(args.model_path.stat().st_size / (1024 * 1024), 3),
        "batch_size": 1,
        "img_size": args.img_size,
        "python_version": platform.python_version(),
        "tf_version": tf.__version__,
        "gpus_visible": len(tf.config.list_physical_devices("GPU")),
        "metrics": summarize_latencies(lat_ms),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    main()


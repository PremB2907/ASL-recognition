#!/usr/bin/env python3
"""
GPU-enabled batch-size-1 inference benchmark with synchronized timing
and VRAM reporting.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.benchmark_cpu import summarize_latencies


def main():
    parser = argparse.ArgumentParser(description="GPU batch-size-1 inference benchmark")
    parser.add_argument("--model-path", type=Path, default=ROOT / "sign_model.h5")
    parser.add_argument("--img-size", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--out-json", type=Path, default=ROOT / "research" / "evidence" / "hardware" / "benchmark_gpu.json")
    args = parser.parse_args()

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        res = {"device": "GPU", "status": "NO_GPU_AVAILABLE"}
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(json.dumps(res, indent=2))
        return

    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass

    model = tf.keras.models.load_model(str(args.model_path), compile=False)

    @tf.function
    def _fwd(x):
        return model(x, training=False)

    x = tf.random.uniform((1, args.img_size, args.img_size, 3), dtype=tf.float32)
    for _ in range(args.warmup):
        _ = _fwd(x).numpy()  # .numpy() forces device-to-host sync

    lat_ms = []
    for _ in range(args.iters):
        t0 = time.perf_counter()
        _ = _fwd(x).numpy()
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

    try:
        mem_info = tf.config.experimental.get_memory_info("GPU:0")
        vram = {k: round(v / (1024 * 1024), 2) for k, v in mem_info.items()}
    except Exception:
        vram = {}

    res = {
        "device": "GPU",
        "gpu_names": [g.name for g in gpus],
        "model_path": str(args.model_path.relative_to(ROOT)),
        "model_size_mb": round(args.model_path.stat().st_size / (1024 * 1024), 3),
        "batch_size": 1,
        "img_size": args.img_size,
        "python_version": platform.python_version(),
        "tf_version": tf.__version__,
        "vram_mb": vram,
        "metrics": summarize_latencies(lat_ms),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()


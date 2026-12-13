#!/usr/bin/env python3
"""
Benchmark Flask /process_frame round-trip latency (base64 encode + HTTP POST + decode + pipeline + JSON).
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import app
from experiments.benchmark_cpu import summarize_latencies


def main():
    parser = argparse.ArgumentParser(description="Benchmark Flask /process_frame round-trip")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--out-json", type=Path, default=ROOT / "research" / "evidence" / "hardware" / "benchmark_browser.json")
    args = parser.parse_args()

    canvas = np.full((480, 640, 3), 200, dtype=np.uint8)
    ok, jpg_buf = cv2.imencode(".jpg", canvas)
    assert ok
    b64 = "data:image/jpeg;base64," + base64.b64encode(jpg_buf.tobytes()).decode("ascii")

    client = app.test_client()
    payload = {"frame": b64, "session_id": "bench_session"}

    for _ in range(args.warmup):
        r = client.post("/process_frame", json=payload)
        assert r.status_code == 200

    lat_ms = []
    for _ in range(args.iters):
        t0 = time.perf_counter()
        r = client.post("/process_frame", json=payload)
        assert r.status_code == 200
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

    res = {
        "benchmark": "flask_process_frame_roundtrip",
        "note": "Measures Flask test_client round-trip including base64 decode, MediaPipe detection, and JSON response.",
        "metrics": summarize_latencies(lat_ms),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()


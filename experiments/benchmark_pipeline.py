#!/usr/bin/env python3
"""
End-to-end stage-by-stage recognition pipeline benchmark:
JPEG decode -> MediaPipe HandLandmarker -> ROI extraction ->
Landmark features -> Model inference -> Temporal decoding -> JSON serialization.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.recognition_pipeline import ClientRecognitionSession, PipelineConfig, SharedModelRunner
from experiments.benchmark_cpu import summarize_latencies


def main():
    parser = argparse.ArgumentParser(description="Benchmark end-to-end ASL recognition pipeline")
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--out-json", type=Path, default=ROOT / "research" / "evidence" / "hardware" / "benchmark_pipeline.json")
    args = parser.parse_args()

    # Use a real image where MediaPipe detects a hand (from landmark_quality.csv) so full pipeline runs
    import pandas as pd
    lm_csv = ROOT / "research" / "evidence" / "dataset" / "landmark_quality.csv"
    sample_path = None
    if lm_csv.exists():
        lm_df = pd.read_csv(lm_csv)
        hits = lm_df[lm_df["landmark_detected"] == True]
        if len(hits) > 0:
            sample_path = ROOT / "Data" / hits.iloc[0]["image_id"]
    if sample_path is None or not sample_path.exists():
        sample_path = sorted((ROOT / "Data" / "A").glob("*.jpg"))[0]
    crop = cv2.imread(str(sample_path), cv2.IMREAD_COLOR)
    # Use the 300x300 crop directly (or embed if needed)
    canvas = crop
    ok, jpg_buf = cv2.imencode(".jpg", canvas)
    assert ok
    jpg_bytes = jpg_buf.tobytes()

    cfg = PipelineConfig(
        model_path=str(ROOT / "sign_model.h5"),
        labels_path=str(ROOT / "labels.json"),
        hand_landmarker_path=str(ROOT / "hand_landmarker.task"),
        roi_strategy="fixed_legacy",
        img_size=300,
        preprocessing_mode="legacy_01",
    )
    runner = SharedModelRunner(cfg)
    session = ClientRecognitionSession(runner)

    for _ in range(args.warmup):
        img = cv2.imdecode(np.frombuffer(jpg_bytes, np.uint8), cv2.IMREAD_COLOR)
        out = session.process_bgr_frame(img, mirror=False)
        _ = json.dumps(out)

    stage_times = {
        "jpeg_decode_ms": [],
        "hand_detect_ms": [],
        "total_pipeline_ms": [],
        "json_serialize_ms": [],
        "end_to_end_ms": [],
    }
    hand_detected_count = 0

    for _ in range(args.iters):
        t0 = time.perf_counter()
        img = cv2.imdecode(np.frombuffer(jpg_bytes, np.uint8), cv2.IMREAD_COLOR)
        t_dec = time.perf_counter()
        out = session.process_bgr_frame(img, mirror=False)
        t_pipe = time.perf_counter()
        _ = json.dumps(out)
        t_end = time.perf_counter()

        if out.get("hand_detected"):
            hand_detected_count += 1
        stage_times["jpeg_decode_ms"].append((t_dec - t0) * 1000.0)
        stage_times["hand_detect_ms"].append(out.get("timings_ms", {}).get("hand_detect_ms", 0.0))
        stage_times["total_pipeline_ms"].append(out.get("timings_ms", {}).get("total_ms", 0.0))
        stage_times["json_serialize_ms"].append((t_end - t_pipe) * 1000.0)
        stage_times["end_to_end_ms"].append((t_end - t0) * 1000.0)

    runner.detector.close()

    res = {
        "benchmark": "end_to_end_pipeline",
        "iterations": args.iters,
        "hand_detected_frames": hand_detected_count,
        "stages": {k: summarize_latencies(v) for k, v in stage_times.items()},
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()


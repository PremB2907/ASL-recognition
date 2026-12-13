#!/usr/bin/env python3
"""
End-to-end stage-by-stage recognition pipeline benchmark separating:
1. Blank-frame rejection latency (no hand detected, skips CNN)
2. Successful hand recognition latency (MediaPipe detects hand + ROI + landmarks + CNN + temporal decoder)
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


def bench_frame(session: ClientRecognitionSession, jpg_bytes: bytes, warmup: int, iters: int) -> dict:
    for _ in range(warmup):
        img = cv2.imdecode(np.frombuffer(jpg_bytes, np.uint8), cv2.IMREAD_COLOR)
        out = session.process_bgr_frame(img, mirror=False)
        _ = json.dumps(out)

    stages = {
        "jpeg_decode_ms": [],
        "hand_detect_ms": [],
        "roi_ms": [],
        "landmark_feat_ms": [],
        "model_infer_ms": [],
        "decoder_ms": [],
        "total_pipeline_ms": [],
        "json_serialize_ms": [],
        "end_to_end_ms": [],
    }
    detected_cnt = 0
    recognized_cnt = 0

    for _ in range(iters):
        t0 = time.perf_counter()
        img = cv2.imdecode(np.frombuffer(jpg_bytes, np.uint8), cv2.IMREAD_COLOR)
        t_dec = time.perf_counter()
        out = session.process_bgr_frame(img, mirror=False)
        t_pipe = time.perf_counter()
        _ = json.dumps(out)
        t_end = time.perf_counter()

        if out.get("hand_detected"):
            detected_cnt += 1
        if out.get("raw_top1_letter") is not None:
            recognized_cnt += 1

        tm = out.get("timings_ms", {})
        stages["jpeg_decode_ms"].append((t_dec - t0) * 1000.0)
        stages["hand_detect_ms"].append(tm.get("hand_detect_ms", 0.0))
        stages["roi_ms"].append(tm.get("roi_ms", 0.0))
        stages["landmark_feat_ms"].append(tm.get("landmark_feat_ms", 0.0))
        stages["model_infer_ms"].append(tm.get("model_infer_ms", 0.0))
        stages["decoder_ms"].append(tm.get("decoder_ms", 0.0))
        stages["total_pipeline_ms"].append(tm.get("total_ms", 0.0))
        stages["json_serialize_ms"].append((t_end - t_pipe) * 1000.0)
        stages["end_to_end_ms"].append((t_end - t0) * 1000.0)

    return {
        "iterations": iters,
        "hand_detected_frames": detected_cnt,
        "cnn_recognized_frames": recognized_cnt,
        "stages": {k: summarize_latencies(v) for k, v in stages.items()},
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark pipeline: blank rejection vs successful recognition")
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--out-json", type=Path, default=ROOT / "research" / "evidence" / "hardware" / "benchmark_pipeline.json")
    args = parser.parse_args()

    # 1. Blank frame (480x640 neutral gray)
    blank = np.full((480, 640, 3), 200, dtype=np.uint8)
    ok, blank_buf = cv2.imencode(".jpg", blank, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok

    # 2. Genuine hand frame verified to trigger MediaPipe detection + CNN
    hit_path = ROOT / "Data" / "E" / "Image_1738250778.804561.jpg"
    if not hit_path.exists():
        raise FileNotFoundError(f"Expected reliable hand sample at {hit_path}")
    hand_img = cv2.imread(str(hit_path), cv2.IMREAD_COLOR)
    ok, hand_buf = cv2.imencode(".jpg", hand_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok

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

    res = {
        "benchmark": "end_to_end_pipeline_separated",
        "hand_sample_image": str(hit_path.relative_to(ROOT)),
        "blank_frame_rejection": bench_frame(session, blank_buf.tobytes(), args.warmup, args.iters),
        "successful_recognition": bench_frame(session, hand_buf.tobytes(), args.warmup, args.iters),
    }
    runner.detector.close()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

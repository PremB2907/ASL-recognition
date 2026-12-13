#!/usr/bin/env python3
"""
Evaluate model robustness under:
1. Genuine recorded environmental conditions (PENDING_HUMAN_DATA_COLLECTION until recorded)
2. Clearly labelled synthetic stress tests (brightness, contrast, Gaussian blur,
   JPEG compression, partial occlusion) on the held-out test set.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.common import evaluate_predictions, load_split_arrays
from models.visual_encoder import get_visual_preprocessor


def apply_synthetic_perturbation(img_rgb: np.ndarray, condition: str) -> np.ndarray:
    x = img_rgb.copy()
    if condition == "clean":
        return x
    if condition == "low_brightness":
        return np.clip(x.astype(np.float32) * 0.5, 0, 255).astype(np.uint8)
    if condition == "high_brightness":
        return np.clip(x.astype(np.float32) * 1.4 + 20, 0, 255).astype(np.uint8)
    if condition == "low_contrast":
        mean = np.mean(x, axis=(0, 1), keepdims=True)
        return np.clip((x.astype(np.float32) - mean) * 0.45 + mean, 0, 255).astype(np.uint8)
    if condition == "gaussian_blur_k5":
        return cv2.GaussianBlur(x, (5, 5), 1.5)
    if condition == "jpeg_q20":
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(x, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 20])
        if ok:
            return cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        return x
    if condition == "center_occlusion_20pct":
        h, w = x.shape[:2]
        oh, ow = int(h * 0.2), int(w * 0.2)
        y1, x1 = (h - oh) // 2, (w - ow) // 2
        x[y1:y1 + oh, x1:x1 + ow] = 128
        return x
    raise ValueError(f"Unknown synthetic condition: {condition}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate robustness under synthetic stress tests")
    parser.add_argument("--model-path", type=Path, default=ROOT / "sign_model.h5")
    parser.add_argument("--split-csv", type=Path, default=ROOT / "research" / "protocols" / "split_protocol_a_seed42.csv")
    parser.add_argument("--backbone", default="mobilenet_v2_legacy")
    parser.add_argument("--img-size", type=int, default=300)
    args = parser.parse_args()

    classes = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
    data = load_split_arrays(args.split_csv, classes=classes, img_size=args.img_size)
    x_te, y_te = data["test"]

    model = tf.keras.models.load_model(str(args.model_path), compile=False)
    preproc = get_visual_preprocessor(args.backbone)

    conditions = [
        "clean",
        "low_brightness",
        "high_brightness",
        "low_contrast",
        "gaussian_blur_k5",
        "jpeg_q20",
        "center_occlusion_20pct",
    ]
    results = []
    clean_acc = None
    for cond in conditions:
        x_pert = np.stack([apply_synthetic_perturbation(im, cond) for im in x_te], axis=0)
        x_in = preproc(x_pert.astype(np.float32)).numpy()
        probs = model.predict(x_in, batch_size=32, verbose=0)
        m = evaluate_predictions(probs, y_te, classes)
        if cond == "clean":
            clean_acc = m["top1_accuracy"]
        results.append({
            "evaluation_type": "SYNTHETIC_STRESS_TEST",
            "condition": cond,
            "num_samples": m["num_samples"],
            "top1_accuracy": m["top1_accuracy"],
            "macro_f1": m["macro_f1"],
            "delta_vs_clean": round(m["top1_accuracy"] - clean_acc, 6) if clean_acc is not None else 0.0,
            "ece_uncalibrated": m["ece_uncalibrated"],
        })

    out_dir = ROOT / "results" / "robustness"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(out_dir / "synthetic_stress_tests.csv", index=False)
    with open(out_dir / "real_world_conditions_status.json", "w", encoding="utf-8") as f:
        json.dump({
            "status": "PENDING_HUMAN_DATA_COLLECTION",
            "note": "Real-world lighting, background, distance, device, and participant evaluations require newly collected research_data/ recordings.",
        }, f, indent=2)
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main()


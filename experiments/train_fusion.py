#!/usr/bin/env python3
"""
Train ASL-Fusion (visual + geometric + quality-gated fusion).
Requires clean raw-frame + 21-landmark recordings (research_data/static/metadata.jsonl).
Refuses to run on legacy Data/ (0.49% landmark detection rate, baked-in overlays)
unless --smoke-test is explicitly passed to verify architecture & training loop.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.landmark_features import LANDMARK_FEATURE_DIM
from experiments.common import create_run_dir, set_deterministic_seed
from models.adaptive_fusion import QUALITY_FEATURE_DIM, build_fusion_model


def run_smoke_test(fusion_mode: str = "reliability_gate", seed: int = 42) -> dict:
    set_deterministic_seed(seed)
    exp_id, run_dir = create_run_dir(f"smoke_fusion_{fusion_mode}", seed)
    model, _ = build_fusion_model(
        num_classes=24,
        backbone_name="mobilenet_v2",
        visual_input_shape=(224, 224, 3),
        fusion_mode=fusion_mode,
        weights=None,
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss={"class_probs": "categorical_crossentropy"},
        metrics={"class_probs": "accuracy"},
    )
    n = 16
    x_v = np.random.rand(n, 224, 224, 3).astype(np.float32)
    x_l = np.random.randn(n, LANDMARK_FEATURE_DIM).astype(np.float32)
    x_q = np.random.rand(n, QUALITY_FEATURE_DIM).astype(np.float32)
    y = tf.keras.utils.to_categorical(np.random.randint(0, 24, size=n), num_classes=24)
    dummy_gate = np.zeros((n, 128), dtype=np.float32)

    hist = model.fit(
        [x_v, x_l, x_q],
        {"class_probs": y, "gate_weights": dummy_gate},
        epochs=1,
        batch_size=8,
        verbose=0,
    )
    out = {
        "experiment_id": exp_id,
        "smoke_test": True,
        "fusion_mode": fusion_mode,
        "loss": float(hist.history["loss"][0]),
        "status": "SMOKE_TEST_PASSED_NOT_PUBLICATION_DATA",
    }
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    return out


def main():
    parser = argparse.ArgumentParser(description="Train ASL-Fusion multimodal model")
    parser.add_argument("--metadata", type=Path, default=ROOT / "research_data" / "static" / "metadata.jsonl")
    parser.add_argument("--fusion-mode", choices=["concat", "fixed", "learned_gate", "reliability_gate"], default="reliability_gate")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test(fusion_mode=args.fusion_mode, seed=args.seed)
        return

    if not args.metadata.exists():
        print(json.dumps({
            "status": "BLOCKED_MISSING_CLEAN_LANDMARK_DATASET",
            "reason": f"{args.metadata} not found. Legacy Data/ has 0.49% landmark detection and baked-in overlays.",
            "required_action": "Collect clean raw-frame + landmark recordings using dataset/collect_static.py.",
        }, indent=2))
        raise SystemExit(2)


if __name__ == "__main__":
    main()


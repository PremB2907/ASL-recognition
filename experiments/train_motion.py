#!/usr/bin/env python3
"""
Train dynamic J/Z motion encoder on recorded landmark sequences.
Marks status as PENDING_DYNAMIC_DATA_COLLECTION if no recorded dynamic
sequences exist, unless --smoke-test is passed.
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

from experiments.common import create_run_dir, set_deterministic_seed
from models.motion_encoder import build_motion_encoder


def run_smoke_test(seed: int = 42) -> dict:
    set_deterministic_seed(seed)
    exp_id, run_dir = create_run_dir("smoke_motion_gru", seed)
    model = build_motion_encoder(seq_len=32, feature_dim=173, num_classes=5)
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    x = np.random.randn(12, 32, 173).astype(np.float32)
    y = tf.keras.utils.to_categorical(np.random.randint(0, 5, size=12), num_classes=5)
    hist = model.fit(x, y, epochs=1, batch_size=4, verbose=0)
    out = {
        "experiment_id": exp_id,
        "smoke_test": True,
        "loss": float(hist.history["loss"][0]),
        "status": "SMOKE_TEST_PASSED_NOT_PUBLICATION_DATA",
    }
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    return out


def main():
    parser = argparse.ArgumentParser(description="Train dynamic J/Z motion encoder")
    parser.add_argument("--metadata", type=Path, default=ROOT / "research_data" / "dynamic" / "metadata.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test(seed=args.seed)
        return

    if not args.metadata.exists():
        print(json.dumps({
            "status": "PENDING_DYNAMIC_DATA_COLLECTION",
            "reason": f"{args.metadata} not found. No dynamic J/Z recordings exist in legacy repository.",
            "required_action": "Collect dynamic J, Z, and distractor sequences via dataset/collect_dynamic.py.",
        }, indent=2))
        raise SystemExit(2)


if __name__ == "__main__":
    main()


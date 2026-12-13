#!/usr/bin/env python3
"""
Dataset quality control and training-readiness preflight validator
for newly collected participant-labelled research_data/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

STATIC_24 = [c for c in "ABCDEFGHIKLMNOPQRSTUVWXY"]


def _read_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def validate_new_dataset(data_root: Path, profile: str = "pilot") -> dict:
    profiles_path = ROOT / "configs" / "collection_profiles.yaml"
    prof_cfg = yaml.safe_load(profiles_path.read_text(encoding="utf-8"))["profiles"][profile]

    static_rows = _read_jsonl(data_root / "static" / "metadata.jsonl")
    dyn_rows = _read_jsonl(data_root / "dynamic" / "metadata.jsonl")
    seq_rows = _read_jsonl(data_root / "sequences" / "metadata.jsonl")
    rej_rows = _read_jsonl(data_root / "rejected_samples.jsonl")

    participants = sorted({r.get("participant_id", "") for r in static_rows if r.get("participant_id")})
    sessions = sorted({(r.get("participant_id", ""), r.get("session_id", "")) for r in static_rows if r.get("session_id")})
    classes_present = sorted({r.get("gesture_label", "") for r in static_rows if r.get("gesture_label") in STATIC_24})
    missing_classes = [c for c in STATIC_24 if c not in classes_present]

    # Check image readability, exact duplicates, and landmark presence
    invalid_images = 0
    missing_landmarks = 0
    shas = Counter()
    lighting_counts = Counter(r.get("lighting", "unknown") for r in static_rows)
    bg_counts = Counter(r.get("background", "unknown") for r in static_rows)

    for r in static_rows:
        if not r.get("landmark_detected", False) or not r.get("landmark_path"):
            missing_landmarks += 1
        raw_rel = r.get("raw_frame_path")
        if not raw_rel or not (ROOT / raw_rel).exists():
            invalid_images += 1
        else:
            p = ROOT / raw_rel
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            shas[h] += 1
            if cv2.imread(str(p)) is None:
                invalid_images += 1

    exact_dup_count = sum(c - 1 for c in shas.values() if c > 1)

    # Dynamic checks
    dyn_j = sum(1 for r in dyn_rows if r.get("gesture_label") == "J")
    dyn_z = sum(1 for r in dyn_rows if r.get("gesture_label") == "Z")
    bad_dyn_dur = sum(1 for r in dyn_rows if float(r.get("duration_sec", 0.0)) < 0.5)

    # Readiness gates
    min_participants_split = 3 if profile == "full" else 2
    readiness = {
        "participant_independent_splitting": len(participants) >= min_participants_split and len(missing_classes) == 0,
        "session_aware_splitting": len(sessions) >= len(participants) * prof_cfg["sessions_per_participant"] and len(static_rows) > 0,
        "static_model_training": len(static_rows) > 0 and len(missing_classes) == 0 and invalid_images == 0,
        "visual_geometric_fusion": len(static_rows) > 0 and missing_landmarks == 0 and len(missing_classes) == 0,
        "dynamic_model_training": dyn_j >= prof_cfg["dynamic_j_per_participant"] and dyn_z >= prof_cfg["dynamic_z_per_participant"] and bad_dyn_dur == 0,
        "roi_ablation": len(static_rows) > 0 and invalid_images == 0,
        "temporal_decoder_evaluation": len(seq_rows) >= prof_cfg["sequence_trials_per_participant"],
        "environmental_robustness_evaluation": len(lighting_counts) >= 2 and len(bg_counts) >= 2,
    }

    report = {
        "profile": profile,
        "profile_targets": prof_cfg,
        "data_root": str(data_root),
        "counts": {
            "static_accepted": len(static_rows),
            "dynamic_accepted": len(dyn_rows),
            "sequences_accepted": len(seq_rows),
            "rejected_logged": len(rej_rows),
            "participants": len(participants),
            "sessions": len(sessions),
            "static_classes_covered": len(classes_present),
            "missing_static_classes": missing_classes,
            "invalid_images": invalid_images,
            "missing_landmarks": missing_landmarks,
            "exact_duplicates": exact_dup_count,
            "dynamic_j_count": dyn_j,
            "dynamic_z_count": dyn_z,
            "bad_duration_dynamic": bad_dyn_dur,
        },
        "condition_balance": {
            "lighting": dict(lighting_counts),
            "background": dict(bg_counts),
        },
        "readiness": readiness,
        "all_ready": all(readiness.values()),
    }
    return report


def main():
    parser = argparse.ArgumentParser(description="Validate research_data/ quality and training readiness")
    parser.add_argument("--data-root", type=Path, default=ROOT / "research_data")
    parser.add_argument("--profile", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--out-json", type=Path, default=ROOT / "research" / "reports" / "collection_quality_report.json")
    args = parser.parse_args()

    rep = validate_new_dataset(args.data_root, profile=args.profile)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))
    if not rep["all_ready"]:
        print("\n[validate_new_dataset] NOT READY for full training. Collect missing data per above report.")
        raise SystemExit(2)


if __name__ == "__main__":
    main()


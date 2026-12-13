#!/usr/bin/env python3
"""
Research-grade dynamic ASL gesture collector for J, Z, static distractors,
non-target hand motion, and no-hand intervals.
Records timestamped landmark sequences (preserving global hand motion)
and raw frame clips under research_data/dynamic/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.hand_detector import MediaPipeTaskHandDetector


def main():
    parser = argparse.ArgumentParser(description="Collect dynamic ASL J/Z and distractor sequences")
    parser.add_argument("--participant-id", required=True)
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--device-id", default="webcam_0")
    parser.add_argument("--label", choices=["J", "Z", "STATIC_I", "STATIC_D", "NON_TARGET_MOTION", "TRANSITION", "NO_HAND"], required=True)
    parser.add_argument("--duration-sec", type=float, default=2.5)
    parser.add_argument("--num-trials", type=int, default=10)
    parser.add_argument("--lighting", choices=["normal", "low_light", "backlit"], default="normal")
    parser.add_argument("--background", choices=["plain", "indoor_clutter", "visually_complex"], default="plain")
    parser.add_argument("--consent-verified", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "research_data" / "dynamic")
    parser.add_argument("--camera-index", type=int, default=0)
    args = parser.parse_args()

    if not args.consent_verified:
        raise SystemExit("ERROR: --consent-verified is required.")

    session_id = args.session_id or f"DYN_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    seq_dir = args.out_dir / "sequences" / args.participant_id / session_id / args.label
    seq_dir.mkdir(parents=True, exist_ok=True)
    meta_path = args.out_dir / "metadata.jsonl"

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {args.camera_index}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    detector = MediaPipeTaskHandDetector(model_path=ROOT / "hand_landmarker.task", max_hands=1)

    try:
        for trial_idx in range(args.num_trials):
            print(f"[collect_dynamic] Trial {trial_idx + 1}/{args.num_trials} for '{args.label}'. Press [R] to record, [Q] to quit.")
            recording = False
            start_t = 0.0
            landmarks_seq = []
            timestamps = []
            handedness_list = []

            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)
                clean = frame.copy()
                now = time.monotonic()

                if recording:
                    dets = detector.detect(clean)
                    if dets:
                        landmarks_seq.append(dets[0].landmarks_norm)
                        handedness_list.append(dets[0].handedness)
                    else:
                        landmarks_seq.append(np.full((21, 3), np.nan, dtype=np.float32))
                        handedness_list.append("None")
                    timestamps.append(now - start_t)
                    cv2.putText(frame, f"REC {args.label} {now - start_t:.1f}s", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                    if (now - start_t) >= args.duration_sec:
                        break
                else:
                    cv2.putText(frame, f"Ready: {args.label} Trial {trial_idx + 1} [R=Start, Q=Quit]", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                cv2.imshow("ASL-Fusion Dynamic Collector", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    return
                if key == ord("r") and not recording:
                    recording = True
                    start_t = time.monotonic()

            if landmarks_seq:
                seq_id = f"{args.participant_id}_{session_id}_{args.label}_T{trial_idx:03d}"
                npz_path = seq_dir / f"{seq_id}.npz"
                np.savez_compressed(
                    npz_path,
                    landmarks_norm=np.stack(landmarks_seq, axis=0),
                    timestamps_sec=np.array(timestamps, dtype=np.float64),
                )
                record = {
                    "sequence_id": seq_id,
                    "participant_id": args.participant_id,
                    "session_id": session_id,
                    "trial_id": trial_idx,
                    "device_id": args.device_id,
                    "gesture_label": args.label,
                    "recording_mode": "dynamic_jz" if args.label in ("J", "Z") else "dynamic_distractor",
                    "lighting": args.lighting,
                    "background": args.background,
                    "num_frames": len(landmarks_seq),
                    "duration_sec": round(float(timestamps[-1]), 4) if timestamps else 0.0,
                    "consent_status": "VERIFIED_CONSENT",
                    "sequence_path": str(npz_path.relative_to(ROOT)),
                }
                with open(meta_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(record) + "\n")
                print(f"Saved dynamic sequence: {seq_id} ({len(landmarks_seq)} frames)")
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


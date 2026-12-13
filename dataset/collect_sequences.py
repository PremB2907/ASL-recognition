#!/usr/bin/env python3
"""
Collect continuous fingerspelling phrase sequences (e.g. unseen phrases,
repeated letters like BOOK/HELLO/SUCCESS, transitions, and no-hand intervals)
for temporal decoder evaluation.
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
    parser = argparse.ArgumentParser(description="Collect continuous ASL fingerspelling sequences")
    parser.add_argument("--participant-id", required=True)
    parser.add_argument("--phrase", required=True, help="Target phrase without spaces or with spaces")
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--device-id", default="webcam_0")
    parser.add_argument("--consent-verified", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "research_data" / "sequences")
    parser.add_argument("--camera-index", type=int, default=0)
    args = parser.parse_args()

    if not args.consent_verified:
        raise SystemExit("ERROR: --consent-verified is required.")

    session_id = args.session_id or f"SEQ_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    seq_dir = args.out_dir / args.participant_id / session_id
    seq_dir.mkdir(parents=True, exist_ok=True)
    meta_path = args.out_dir / "metadata.jsonl"

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {args.camera_index}")

    detector = MediaPipeTaskHandDetector(model_path=ROOT / "hand_landmarker.task", max_hands=1)
    frames_lm = []
    timestamps = []
    recording = False
    t0 = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            now = time.monotonic()
            if recording:
                dets = detector.detect(frame)
                frames_lm.append(dets[0].landmarks_norm if dets else np.full((21, 3), np.nan, dtype=np.float32))
                timestamps.append(now - t0)
                cv2.putText(frame, f"REC '{args.phrase}' ({len(frames_lm)} frames) [S=Stop]", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            else:
                cv2.putText(frame, f"Phrase: '{args.phrase}' [R=Record, Q=Quit]", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            cv2.imshow("ASL-Fusion Sequence Collector", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r") and not recording:
                recording = True
                t0 = time.monotonic()
            elif key == ord("s") and recording:
                break

        if frames_lm:
            seq_id = f"{args.participant_id}_{session_id}"
            npz_path = seq_dir / f"{seq_id}.npz"
            np.savez_compressed(
                npz_path,
                landmarks_norm=np.stack(frames_lm, axis=0),
                timestamps_sec=np.array(timestamps, dtype=np.float64),
            )
            record = {
                "sequence_id": seq_id,
                "participant_id": args.participant_id,
                "session_id": session_id,
                "device_id": args.device_id,
                "target_phrase": args.phrase,
                "recording_mode": "continuous_sequence",
                "num_frames": len(frames_lm),
                "duration_sec": round(float(timestamps[-1]), 4) if timestamps else 0.0,
                "consent_status": "VERIFIED_CONSENT",
                "sequence_path": str(npz_path.relative_to(ROOT)),
            }
            with open(meta_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(record) + "\n")
            print(f"Saved sequence {seq_id} ({len(frames_lm)} frames)")
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


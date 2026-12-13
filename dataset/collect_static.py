#!/usr/bin/env python3
"""
Research-grade static ASL data collector (24 static letters by default).
Stores raw full frames, clean (non-overlaid) ROI crops, 21 hand landmarks,
and structured JSONL metadata separately under research_data/static/.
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

from core.adaptive_roi import extract_roi
from core.hand_detector import MediaPipeTaskHandDetector

STATIC_24_CLASSES = [c for c in "ABCDEFGHIKLMNOPQRSTUVWXY"]


def main():
    parser = argparse.ArgumentParser(description="Collect research-grade static ASL samples")
    parser.add_argument("--participant-id", required=True, help="Anonymous ID, e.g. P001")
    parser.add_argument("--session-id", default=None, help="Session ID (auto-generated if omitted)")
    parser.add_argument("--device-id", default="webcam_0")
    parser.add_argument("--lighting", choices=["normal", "low_light", "backlit"], default="normal")
    parser.add_argument("--background", choices=["plain", "indoor_clutter", "visually_complex"], default="plain")
    parser.add_argument("--orientation", choices=["frontal", "rotated"], default="frontal")
    parser.add_argument("--distance", choices=["near", "medium", "far"], default="medium")
    parser.add_argument("--consent-verified", action="store_true", help="Confirm signed participant consent")
    parser.add_argument("--letter", default="A")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "research_data" / "static")
    parser.add_argument("--camera-index", type=int, default=0)
    args = parser.parse_args()

    if not args.consent_verified:
        raise SystemExit("ERROR: --consent-verified is required before recording human participant data.")

    session_id = args.session_id or f"S_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    letter = args.letter.strip().upper()

    raw_dir = args.out_dir / "raw_frames" / args.participant_id / session_id / letter
    roi_dir = args.out_dir / "roi_crops" / args.participant_id / session_id / letter
    lm_dir = args.out_dir / "landmarks" / args.participant_id / session_id / letter
    for d in (raw_dir, roi_dir, lm_dir):
        d.mkdir(parents=True, exist_ok=True)
    meta_path = args.out_dir / "metadata.jsonl"

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera_index}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    detector = MediaPipeTaskHandDetector(model_path=ROOT / "hand_landmarker.task", max_hands=1)
    count = 0
    print(f"[collect_static] P={args.participant_id} S={session_id} Label={letter} | [S]=Save [Q]=Quit")

    try:
        while count < args.limit:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            clean_frame = frame.copy()  # Never draw overlays on saved raw/ROI images
            dets = detector.detect(clean_frame)

            display = frame.copy()
            roi_res = None
            det = dets[0] if dets else None
            if det is not None:
                roi_res = extract_roi(clean_frame, det.bbox, img_size=300, strategy="adaptive", landmarks_px=det.landmarks_px)
                x, y, w, h = det.bbox
                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 220, 0), 2)

            cv2.putText(
                display,
                f"Label: {letter} | {count}/{args.limit} | {args.lighting}/{args.background}/{args.orientation}",
                (20, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.imshow("ASL-Fusion Static Collector", display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                ts = time.time()
                sample_id = f"{args.participant_id}_{session_id}_{letter}_{count:04d}_{int(ts * 1000)}"
                raw_file = raw_dir / f"{sample_id}.jpg"
                cv2.imwrite(str(raw_file), clean_frame)

                roi_file = None
                if roi_res is not None and roi_res.valid and roi_res.crop is not None:
                    roi_file = roi_dir / f"{sample_id}.jpg"
                    cv2.imwrite(str(roi_file), roi_res.crop)

                lm_file = None
                if det is not None:
                    lm_file = lm_dir / f"{sample_id}.npz"
                    np.savez_compressed(
                        lm_file,
                        landmarks_norm=det.landmarks_norm,
                        landmarks_px=det.landmarks_px,
                        bbox=np.array(det.bbox, dtype=np.int32),
                    )

                record = {
                    "sample_id": sample_id,
                    "participant_id": args.participant_id,
                    "session_id": session_id,
                    "trial_id": count,
                    "device_id": args.device_id,
                    "resolution": f"{actual_w}x{actual_h}",
                    "timestamp_sec": ts,
                    "lighting": args.lighting,
                    "background": args.background,
                    "handedness": det.handedness if det else "Unknown",
                    "handedness_score": det.handedness_score if det else 0.0,
                    "orientation": args.orientation,
                    "distance": args.distance,
                    "gesture_label": letter,
                    "recording_mode": "static",
                    "consent_status": "VERIFIED_CONSENT",
                    "landmark_detected": det is not None,
                    "raw_frame_path": str(raw_file.relative_to(ROOT)),
                    "roi_crop_path": str(roi_file.relative_to(ROOT)) if roi_file else None,
                    "landmark_path": str(lm_file.relative_to(ROOT)) if lm_file else None,
                }
                with open(meta_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(record) + "\n")
                count += 1
                print(f"Saved {count}/{args.limit}: {sample_id}")
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


#!/usr/bin/env python3
"""
Extract 21 hand landmarks for every image in Data/ using MediaPipe Tasks
HandLandmarker (hand_landmarker.task).
Saves landmark quality metrics to research/evidence/dataset/landmark_quality.csv
and cached landmarks to research/evidence/dataset/legacy_landmarks.npz.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.hand_detector import MediaPipeTaskHandDetector

OUT_DIR = ROOT / "research" / "evidence" / "dataset"


def main():
    manifest_path = OUT_DIR / "image_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError("Run scripts/audit_dataset.py first.")

    df = pd.read_csv(manifest_path)
    df = df[df["readable"] == True].copy()

    n = len(df)
    landmarks_norm = np.full((n, 21, 3), np.nan, dtype=np.float32)
    detected_mask = np.zeros(n, dtype=bool)
    quality_rows = []

    with MediaPipeTaskHandDetector(
        model_path=ROOT / "hand_landmarker.task",
        max_hands=1,
        min_detection_confidence=0.5,
        min_presence_confidence=0.5,
    ) as detector:
        for i, (_, row) in enumerate(df.iterrows()):
            img_path = ROOT / row["rel_path"]
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            dets = detector.detect(img)
            if dets:
                d = dets[0]
                landmarks_norm[i] = d.landmarks_norm
                detected_mask[i] = True
                # Check how many landmarks lie inside [0, 1] x [0, 1]
                in_bounds = np.mean(
                    (d.landmarks_norm[:, 0] >= 0.0)
                    & (d.landmarks_norm[:, 0] <= 1.0)
                    & (d.landmarks_norm[:, 1] >= 0.0)
                    & (d.landmarks_norm[:, 1] <= 1.0)
                )
                x, y, bw, bh = d.bbox
                ih, iw = img.shape[:2]
                bbox_area_ratio = (bw * bh) / float(max(1, iw * ih))
                quality_rows.append({
                    "image_id": row["image_id"],
                    "class_label": row["class_label"],
                    "landmark_detected": True,
                    "handedness": d.handedness,
                    "handedness_score": round(d.handedness_score, 4),
                    "in_bounds_ratio": round(float(in_bounds), 4),
                    "bbox_area_ratio": round(float(bbox_area_ratio), 4),
                })
            else:
                quality_rows.append({
                    "image_id": row["image_id"],
                    "class_label": row["class_label"],
                    "landmark_detected": False,
                    "handedness": None,
                    "handedness_score": 0.0,
                    "in_bounds_ratio": 0.0,
                    "bbox_area_ratio": 0.0,
                })

    q_df = pd.DataFrame(quality_rows)
    q_df.to_csv(OUT_DIR / "landmark_quality.csv", index=False)

    np.savez_compressed(
        OUT_DIR / "legacy_landmarks.npz",
        image_ids=df["image_id"].to_numpy(),
        class_labels=df["class_label"].to_numpy(),
        landmarks_norm=landmarks_norm,
        detected_mask=detected_mask,
    )

    summary = {
        "total_images": n,
        "landmarks_detected": int(detected_mask.sum()),
        "detection_rate": round(float(detected_mask.mean()), 4),
        "per_class_detection_rate": {
            cls: round(float(grp["landmark_detected"].mean()), 4)
            for cls, grp in q_df.groupby("class_label")
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()


#!/usr/bin/env python3
"""
Build an immutable dataset manifest for either the legacy Data/ directory
or a new research dataset directory with participant/session metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_legacy_manifest(
    audit_manifest_csv: Path,
    landmarks_npz: Path,
    out_csv: Path,
) -> pd.DataFrame:
    if not audit_manifest_csv.exists():
        raise FileNotFoundError(f"Audit manifest not found: {audit_manifest_csv}. Run scripts/audit_dataset.py first.")

    df = pd.read_csv(audit_manifest_csv)
    df = df[df["readable"] == True].copy()

    # Attach landmark detection flag if available
    lm_csv = landmarks_npz.parent / "landmark_quality.csv"
    if lm_csv.exists():
        lm_df = pd.read_csv(lm_csv)
        lm_map = dict(zip(lm_df["image_id"], lm_df["landmark_detected"]))
        df["landmark_detected"] = df["image_id"].map(lm_map).fillna(False).astype(bool)
    elif landmarks_npz.exists():
        import numpy as np
        npz = np.load(landmarks_npz, allow_pickle=True)
        lm_map = dict(zip(npz["image_ids"].tolist(), npz["detected_mask"].tolist()))
        df["landmark_detected"] = df["image_id"].map(lm_map).fillna(False).astype(bool)
    else:
        df["landmark_detected"] = False

    # Legacy dataset has no verified per-image participant or session IDs
    df["participant_id"] = "UNAVAILABLE_LEGACY"
    df["session_id"] = "UNAVAILABLE_LEGACY"
    df["dataset_source"] = "legacy_Data"
    df["has_annotation_overlay"] = True

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def main():
    parser = argparse.ArgumentParser(description="Build immutable dataset manifest")
    parser.add_argument("--audit-csv", type=Path, default=ROOT / "research" / "evidence" / "dataset" / "image_manifest.csv")
    parser.add_argument("--landmarks-npz", type=Path, default=ROOT / "research" / "evidence" / "dataset" / "legacy_landmarks.npz")
    parser.add_argument("--out-csv", type=Path, default=ROOT / "research" / "protocols" / "legacy_manifest.csv")
    args = parser.parse_args()

    df = build_legacy_manifest(args.audit_csv, args.landmarks_npz, args.out_csv)
    manifest_hash = compute_file_sha256(args.out_csv)
    meta = {
        "manifest_path": str(args.out_csv.relative_to(ROOT)),
        "manifest_sha256": manifest_hash,
        "num_rows": int(len(df)),
        "num_classes": int(df["class_label"].nunique()),
        "landmarks_detected": int(df["landmark_detected"].sum()),
    }
    meta_path = args.out_csv.with_suffix(".meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

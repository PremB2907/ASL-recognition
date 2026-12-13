#!/usr/bin/env python3
"""
Forensic audit of the legacy Data/ directory.
Inspects every file, computes SHA-256, dimensions, channels, brightness,
contrast, blur (Laplacian variance), timestamp parsing, and generates
publication-quality diagnostic plots in research/evidence/dataset/.
"""

import csv
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "Data"
OUT_DIR = ROOT / "research" / "evidence" / "dataset"

TIMESTAMP_RE = re.compile(r"Image_(\d+(?:\.\d+)?)\.(?:jpg|jpeg|png)$", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Data directory not found: {DATA_DIR}")

    classes = sorted([d.name for d in DATA_DIR.iterdir() if d.is_dir()])
    manifest_rows = []
    class_counts = Counter()
    corrupted_files = []
    unreadable_files = []
    formats = Counter()
    dimensions = Counter()
    channels_counter = Counter()

    for cls in classes:
        cls_dir = DATA_DIR / cls
        files = sorted([p for p in cls_dir.iterdir() if p.is_file()])
        for p in files:
            rel_path = str(p.relative_to(ROOT))
            file_bytes = p.stat().st_size
            file_sha = sha256_file(p)

            m = TIMESTAMP_RE.match(p.name)
            ts = float(m.group(1)) if m else None

            # Verify PIL + OpenCV readability
            pil_ok = True
            pil_format = None
            try:
                with Image.open(p) as im:
                    pil_format = im.format
                    im.verify()
            except Exception:
                pil_ok = False
                corrupted_files.append(rel_path)

            img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if img is None or img.size == 0:
                unreadable_files.append(rel_path)
                manifest_rows.append({
                    "image_id": f"{cls}/{p.name}",
                    "rel_path": rel_path,
                    "class_label": cls,
                    "filename": p.name,
                    "file_bytes": file_bytes,
                    "sha256": file_sha,
                    "timestamp_sec": ts,
                    "readable": False,
                    "pil_valid": pil_ok,
                    "format": pil_format,
                    "width": None,
                    "height": None,
                    "channels": None,
                    "mean_brightness": None,
                    "contrast_std": None,
                    "blur_laplacian_var": None,
                    "white_border_ratio": None,
                })
                continue

            h, w = img.shape[:2]
            c = 1 if img.ndim == 2 else img.shape[2]
            formats[pil_format or p.suffix.lower()] += 1
            dimensions[f"{w}x{h}"] += 1
            channels_counter[c] += 1
            class_counts[cls] += 1

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if c >= 3 else img
            brightness = float(np.mean(gray))
            contrast = float(np.std(gray))
            blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            # Proportion of near-white pixels (white canvas padding from preprocess_hand_crop)
            if c >= 3:
                white_mask = np.all(img[:, :, :3] >= 250, axis=2)
            else:
                white_mask = gray >= 250
            white_ratio = float(np.mean(white_mask))

            manifest_rows.append({
                "image_id": f"{cls}/{p.name}",
                "rel_path": rel_path,
                "class_label": cls,
                "filename": p.name,
                "file_bytes": file_bytes,
                "sha256": file_sha,
                "timestamp_sec": ts,
                "readable": True,
                "pil_valid": pil_ok,
                "format": pil_format,
                "width": w,
                "height": h,
                "channels": c,
                "mean_brightness": round(brightness, 4),
                "contrast_std": round(contrast, 4),
                "blur_laplacian_var": round(blur_var, 4),
                "white_border_ratio": round(white_ratio, 4),
            })

    df = pd.DataFrame(manifest_rows)
    df.to_csv(OUT_DIR / "image_manifest.csv", index=False)

    # Class distribution CSV
    dist_rows = []
    total_valid = int(df["readable"].sum())
    for cls in classes:
        cnt = class_counts[cls]
        dist_rows.append({
            "class_label": cls,
            "count": cnt,
            "percentage": round(100.0 * cnt / total_valid, 4) if total_valid else 0.0,
        })
    dist_df = pd.DataFrame(dist_rows)
    dist_df.to_csv(OUT_DIR / "class_distribution.csv", index=False)

    counts_arr = np.array([class_counts[c] for c in classes], dtype=float)
    valid_df = df[df["readable"] == True]

    summary = {
        "data_dir": str(DATA_DIR.relative_to(ROOT)),
        "num_classes": len(classes),
        "classes": classes,
        "total_files": len(df),
        "total_readable_images": total_valid,
        "corrupted_files_count": len(corrupted_files),
        "unreadable_files_count": len(unreadable_files),
        "corrupted_files": corrupted_files,
        "unreadable_files": unreadable_files,
        "formats": dict(formats),
        "dimensions": dict(dimensions),
        "channels": {str(k): int(v) for k, v in channels_counter.items()},
        "class_count_min": int(counts_arr.min()) if len(counts_arr) else 0,
        "class_count_max": int(counts_arr.max()) if len(counts_arr) else 0,
        "class_count_mean": round(float(counts_arr.mean()), 2) if len(counts_arr) else 0.0,
        "class_count_std": round(float(counts_arr.std()), 2) if len(counts_arr) else 0.0,
        "imbalance_ratio_max_min": round(float(counts_arr.max() / counts_arr.min()), 4) if len(counts_arr) and counts_arr.min() > 0 else None,
        "timestamps_parsed_count": int(df["timestamp_sec"].notna().sum()),
        "brightness_mean": round(float(valid_df["mean_brightness"].mean()), 2),
        "brightness_std": round(float(valid_df["mean_brightness"].std()), 2),
        "contrast_mean": round(float(valid_df["contrast_std"].mean()), 2),
        "blur_laplacian_median": round(float(valid_df["blur_laplacian_var"].median()), 2),
        "white_canvas_ratio_mean": round(float(valid_df["white_border_ratio"].mean()), 4),
        "participants_known": ["Prem Sudesh Baraskar", "Manthan Anil Warandekar"],
        "per_image_participant_ids_available": False,
        "dynamic_jz_recordings_available": False,
    }
    with open(OUT_DIR / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Plot 1: Class distribution
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.bar(dist_df["class_label"], dist_df["count"], color="#2b6cb0", edgecolor="#1a365d")
    ax.axhline(counts_arr.mean(), color="#e53e3e", linestyle="--", linewidth=1.2, label=f"Mean ({counts_arr.mean():.1f})")
    ax.set_title("Legacy Dataset Class Distribution (Data/)", fontsize=13, fontweight="bold")
    ax.set_xlabel("ASL Class")
    ax.set_ylabel("Image Count")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "class_distribution.png", dpi=300)
    plt.close(fig)

    # Plot 2: Brightness distribution
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(valid_df["mean_brightness"].dropna(), bins=40, color="#319795", edgecolor="#234e52", alpha=0.85)
    ax.set_title("Image Mean Brightness Distribution (0–255)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Mean Grayscale Intensity")
    ax.set_ylabel("Image Count")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "brightness_distribution.png", dpi=300)
    plt.close(fig)

    # Plot 3: Image quality summary (contrast & blur)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(valid_df["contrast_std"].dropna(), bins=40, color="#805ad5", edgecolor="#44337a", alpha=0.85)
    axes[0].set_title("Contrast (Std Dev) Distribution", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Grayscale Std Dev")
    axes[0].set_ylabel("Image Count")
    axes[0].grid(alpha=0.3)

    blur_vals = valid_df["blur_laplacian_var"].dropna()
    axes[1].hist(np.clip(blur_vals, 0, np.percentile(blur_vals, 99)), bins=40, color="#dd6b20", edgecolor="#7b341e", alpha=0.85)
    axes[1].set_title("Sharpness (Laplacian Variance, ≤99th pct)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Laplacian Variance")
    axes[1].set_ylabel("Image Count")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "image_quality_summary.png", dpi=300)
    plt.close(fig)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()


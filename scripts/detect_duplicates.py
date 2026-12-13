#!/usr/bin/env python3
"""
Detect exact binary duplicates, exact decoded-pixel duplicates, and perceptual
near-duplicates in Data/ using SHA-256, raw pixel SHA-256, and dHash + SSIM
verification on candidate pairs (avoiding O(N^2) all-pairs SSIM).
"""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "research" / "evidence" / "dataset"


def compute_dhash(gray_img: np.ndarray, hash_size: int = 8) -> int:
    resized = cv2.resize(gray_img, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bit)
    return val


def hamming_dist(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def compute_ssim_fast(img1: np.ndarray, img2: np.ndarray) -> float:
    """Compute grayscale SSIM on 128x128 resized images."""
    a = cv2.resize(img1, (128, 128)).astype(np.float64)
    b = cv2.resize(img2, (128, 128)).astype(np.float64)
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    mu1 = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(b, (11, 11), 1.5)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu1_mu2
    num = (2 * mu1_mu2 + c1) * (2 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def main():
    manifest_path = OUT_DIR / "image_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError("Run scripts/audit_dataset.py first.")

    df = pd.read_csv(manifest_path)
    df = df[df["readable"] == True].copy()

    # 1. Exact binary duplicates (file SHA-256)
    file_sha_groups = defaultdict(list)
    for _, row in df.iterrows():
        file_sha_groups[row["sha256"]].append(row["image_id"])

    # 2. Exact decoded-pixel duplicates + dHash computation
    pixel_sha_groups = defaultdict(list)
    records = []
    gray_cache = {}
    for _, row in df.iterrows():
        img_path = ROOT / row["rel_path"]
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        pix_sha = hashlib.sha256(img.tobytes()).hexdigest()
        pixel_sha_groups[pix_sha].append(row["image_id"])
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        dhash = compute_dhash(gray, hash_size=8)
        gray_cache[row["image_id"]] = gray
        records.append({
            "image_id": row["image_id"],
            "class_label": row["class_label"],
            "file_sha256": row["sha256"],
            "pixel_sha256": pix_sha,
            "dhash": dhash,
        })

    exact_rows = []
    for sha, ids in file_sha_groups.items():
        if len(ids) > 1:
            exact_rows.append({"duplicate_type": "exact_binary", "hash": sha, "count": len(ids), "image_ids": ";".join(ids)})
    for sha, ids in pixel_sha_groups.items():
        if len(ids) > 1:
            exact_rows.append({"duplicate_type": "exact_pixel", "hash": sha, "count": len(ids), "image_ids": ";".join(ids)})

    exact_df = pd.DataFrame(exact_rows, columns=["duplicate_type", "hash", "count", "image_ids"])
    exact_df.to_csv(OUT_DIR / "exact_duplicates.csv", index=False)

    # 3. Perceptual near-duplicates: bucket by 16-bit prefix/chunks (pigeonhole principle for dHash <= 6)
    # 64-bit hash split into 4 x 16-bit bands -> any pair with Hamming <= 3 shares at least 1 band;
    # for Hamming <= 6, we use 8 x 8-bit bands or compare within class + 4-band LSH (catches <= 3 bits guaranteed,
    # and within same class we can also do fast vectorized XOR on integer array).
    rec_df = pd.DataFrame(records)
    near_rows = []

    # Within-class vectorized Hamming distance (very fast for ~110 images/class) and cross-class LSH
    hashes = rec_df["dhash"].to_numpy(dtype=np.uint64)
    img_ids = rec_df["image_id"].tolist()
    classes = rec_df["class_label"].tolist()

    # Use 8-band 8-bit LSH across all 2849 images (guarantees finding all pairs with Hamming <= 7!)
    bands = [defaultdict(list) for _ in range(8)]
    for idx, h in enumerate(hashes):
        hv = int(h)
        for b in range(8):
            key = (hv >> (b * 8)) & 0xFF
            bands[b][key].append(idx)

    candidate_pairs = set()
    for b in range(8):
        for idxs in bands[b].values():
            if len(idxs) > 1:
                for i in range(len(idxs)):
                    for j in range(i + 1, len(idxs)):
                        u, v = idxs[i], idxs[j]
                        if u > v:
                            u, v = v, u
                        candidate_pairs.add((u, v))

    for u, v in sorted(candidate_pairs):
        hd = hamming_dist(int(hashes[u]), int(hashes[v]))
        if hd <= 6:
            ssim_val = compute_ssim_fast(gray_cache[img_ids[u]], gray_cache[img_ids[v]])
            if ssim_val >= 0.90 or hd <= 2:
                near_rows.append({
                    "image_a": img_ids[u],
                    "image_b": img_ids[v],
                    "class_a": classes[u],
                    "class_b": classes[v],
                    "same_class": classes[u] == classes[v],
                    "dhash_hamming": hd,
                    "ssim": round(ssim_val, 4),
                })

    near_df = pd.DataFrame(
        near_rows,
        columns=["image_a", "image_b", "class_a", "class_b", "same_class", "dhash_hamming", "ssim"],
    )
    near_df.to_csv(OUT_DIR / "near_duplicates.csv", index=False)

    summary = {
        "total_images_checked": len(rec_df),
        "exact_binary_duplicate_groups": int((exact_df["duplicate_type"] == "exact_binary").sum()) if len(exact_df) else 0,
        "exact_pixel_duplicate_groups": int((exact_df["duplicate_type"] == "exact_pixel").sum()) if len(exact_df) else 0,
        "candidate_pairs_evaluated": len(candidate_pairs),
        "near_duplicate_pairs_found": len(near_df),
        "cross_class_near_duplicates": int((~near_df["same_class"]).sum()) if len(near_df) else 0,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()


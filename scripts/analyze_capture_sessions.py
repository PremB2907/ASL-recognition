#!/usr/bin/env python3
"""
Analyze timestamp-based capture intervals and build temporal capture groups
for Data/, plus sensitivity analysis over gap thresholds.
"""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "research" / "evidence" / "dataset"


def assign_groups(df: pd.DataFrame, gap_threshold_sec: float = 5.0) -> pd.DataFrame:
    df = df.sort_values(["class_label", "timestamp_sec", "image_id"]).copy()
    group_ids = []
    group_counter = 0
    prev_cls = None
    prev_ts = None

    for _, row in df.iterrows():
        cls = row["class_label"]
        ts = row["timestamp_sec"]
        if pd.isna(ts):
            group_counter += 1
            group_ids.append(f"G_{cls}_UNSPEC_{group_counter:04d}")
            prev_cls = cls
            prev_ts = None
            continue

        if cls != prev_cls or prev_ts is None or (ts - prev_ts) > gap_threshold_sec:
            group_counter += 1
        group_ids.append(f"G_{cls}_{group_counter:04d}")
        prev_cls = cls
        prev_ts = ts

    df["capture_group_id"] = group_ids
    return df


def main():
    manifest_path = OUT_DIR / "image_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError("Run scripts/audit_dataset.py first.")

    df = pd.read_csv(manifest_path)
    df = df[df["readable"] == True].copy()

    # Compute within-class timestamp intervals
    df_ts = df[df["timestamp_sec"].notna()].sort_values(["class_label", "timestamp_sec"]).copy()
    intervals = []
    per_class_stats = {}
    for cls, grp in df_ts.groupby("class_label"):
        ts = grp["timestamp_sec"].to_numpy()
        diffs = np.diff(ts)
        if len(diffs) > 0:
            intervals.extend(diffs.tolist())
            per_class_stats[cls] = {
                "count": int(len(ts)),
                "min_gap_sec": round(float(diffs.min()), 4),
                "median_gap_sec": round(float(np.median(diffs)), 4),
                "p90_gap_sec": round(float(np.percentile(diffs, 90)), 4),
                "max_gap_sec": round(float(diffs.max()), 4),
                "burst_ratio_le_1s": round(float(np.mean(diffs <= 1.0)), 4),
            }

    intervals_arr = np.array(intervals, dtype=float)
    sensitivity = {}
    for thresh in [1.0, 2.0, 5.0, 10.0, 30.0, 60.0]:
        g_df = assign_groups(df, gap_threshold_sec=thresh)
        grp_sizes = g_df.groupby("capture_group_id").size()
        cls_grps = g_df.groupby("class_label")["capture_group_id"].nunique()
        sensitivity[str(thresh)] = {
            "total_groups": int(len(grp_sizes)),
            "min_group_size": int(grp_sizes.min()),
            "median_group_size": float(grp_sizes.median()),
            "max_group_size": int(grp_sizes.max()),
            "min_groups_per_class": int(cls_grps.min()),
            "classes_with_lt_3_groups": int((cls_grps < 3).sum()),
        }

    # Default 5.0s threshold for evidence output
    default_df = assign_groups(df, gap_threshold_sec=5.0)
    default_df[["image_id", "class_label", "timestamp_sec", "capture_group_id"]].to_csv(
        OUT_DIR / "capture_groups.csv", index=False
    )

    stats = {
        "total_images": int(len(df)),
        "images_with_timestamps": int(len(df_ts)),
        "global_interval_stats_sec": {
            "count": int(len(intervals_arr)),
            "min": round(float(intervals_arr.min()), 4) if len(intervals_arr) else None,
            "p25": round(float(np.percentile(intervals_arr, 25)), 4) if len(intervals_arr) else None,
            "median": round(float(np.median(intervals_arr)), 4) if len(intervals_arr) else None,
            "p75": round(float(np.percentile(intervals_arr, 75)), 4) if len(intervals_arr) else None,
            "p95": round(float(np.percentile(intervals_arr, 95)), 4) if len(intervals_arr) else None,
            "max": round(float(intervals_arr.max()), 4) if len(intervals_arr) else None,
            "fraction_le_0_5s": round(float(np.mean(intervals_arr <= 0.5)), 4) if len(intervals_arr) else None,
            "fraction_le_1_0s": round(float(np.mean(intervals_arr <= 1.0)), 4) if len(intervals_arr) else None,
            "fraction_le_5_0s": round(float(np.mean(intervals_arr <= 5.0)), 4) if len(intervals_arr) else None,
        },
        "threshold_sensitivity_sec": sensitivity,
        "per_class_interval_stats": per_class_stats,
    }

    with open(OUT_DIR / "timestamp_statistics.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    # Plot capture interval distribution (log-scale histogram)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    clipped = np.clip(intervals_arr, 1e-3, None)
    ax.hist(np.log10(clipped), bins=50, color="#3182ce", edgecolor="#1a365d", alpha=0.85)
    ax.axvline(np.log10(0.25), color="#e53e3e", linestyle="--", linewidth=1.2, label="0.25s (auto-burst)")
    ax.axvline(np.log10(5.0), color="#38a169", linestyle="-.", linewidth=1.2, label="5.0s (session gap)")
    ax.set_title("Within-Class Capture Interval Distribution (log10 seconds)", fontsize=13, fontweight="bold")
    ax.set_xlabel("log10(Delta t in seconds)")
    ax.set_ylabel("Pair Count")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "capture_interval_distribution.png", dpi=300)
    plt.close(fig)

    print(json.dumps({"global": stats["global_interval_stats_sec"], "sensitivity": sensitivity}, indent=2))


if __name__ == "__main__":
    main()


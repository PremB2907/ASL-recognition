#!/usr/bin/env python3
"""
Construct leakage-reduced capture groups by combining:
1. Temporal proximity within each class (timestamp gap <= threshold_sec)
2. Near-duplicate connected components (so near-duplicates never cross splits)
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


class UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def build_capture_groups(
    manifest_df: pd.DataFrame,
    near_dups_df: pd.DataFrame,
    gap_threshold_sec: float = 1.0,
    merge_same_class_near_dups: bool = True,
) -> pd.DataFrame:
    df = manifest_df.sort_values(["class_label", "timestamp_sec", "image_id"]).copy()
    ids = df["image_id"].tolist()
    uf = UnionFind(ids)

    # 1. Union temporally adjacent images within the same class
    prev_cls = None
    prev_ts = None
    prev_id = None
    for _, row in df.iterrows():
        cls = row["class_label"]
        ts = row["timestamp_sec"]
        img_id = row["image_id"]
        if (
            cls == prev_cls
            and pd.notna(ts)
            and pd.notna(prev_ts)
            and (float(ts) - float(prev_ts)) <= gap_threshold_sec
        ):
            uf.union(prev_id, img_id)
        prev_cls = cls
        prev_ts = ts
        prev_id = img_id

    # 2. Union near-duplicate pairs (within same class by default, or all if requested)
    if near_dups_df is not None and len(near_dups_df) > 0:
        id_set = set(ids)
        for _, row in near_dups_df.iterrows():
            a, b = row["image_a"], row["image_b"]
            if a in id_set and b in id_set:
                if merge_same_class_near_dups and not bool(row.get("same_class", True)):
                    continue
                uf.union(a, b)

    # Map roots to deterministic group IDs
    roots = [uf.find(i) for i in ids]
    root_to_gid = {}
    gids = []
    for r in roots:
        if r not in root_to_gid:
            root_to_gid[r] = f"CG_{len(root_to_gid):04d}"
        gids.append(root_to_gid[r])

    df["capture_group_id"] = gids
    return df


def main():
    parser = argparse.ArgumentParser(description="Build capture groups with temporal + duplicate-component closure")
    parser.add_argument("--manifest", type=Path, default=ROOT / "research" / "protocols" / "legacy_manifest.csv")
    parser.add_argument("--near-dups", type=Path, default=ROOT / "research" / "evidence" / "dataset" / "near_duplicates.csv")
    parser.add_argument("--gap-sec", type=float, default=1.0)
    parser.add_argument("--out-csv", type=Path, default=ROOT / "research" / "protocols" / "legacy_capture_groups.csv")
    args = parser.parse_args()

    manifest_df = pd.read_csv(args.manifest)
    near_dups_df = pd.read_csv(args.near_dups) if args.near_dups.exists() else pd.DataFrame()
    grouped_df = build_capture_groups(manifest_df, near_dups_df, gap_threshold_sec=args.gap_sec)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    grouped_df.to_csv(args.out_csv, index=False)

    cls_grps = grouped_df.groupby("class_label")["capture_group_id"].nunique()
    summary = {
        "gap_threshold_sec": args.gap_sec,
        "total_images": int(len(grouped_df)),
        "total_capture_groups": int(grouped_df["capture_group_id"].nunique()),
        "min_groups_per_class": int(cls_grps.min()),
        "max_groups_per_class": int(cls_grps.max()),
        "classes_with_lt_3_groups": cls_grps[cls_grps < 3].to_dict(),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()


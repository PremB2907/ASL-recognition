#!/usr/bin/env python3
"""
Validate split manifests for leakage:
- No image_id overlap across splits
- No sha256 overlap across splits
- No capture_group_id overlap across splits (for Protocol B/C)
- No near-duplicate pair crossing splits (for Protocol B/C)
- No participant_id overlap across splits (for Protocol C)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def validate_split_df(
    df: pd.DataFrame,
    near_dups_df: pd.DataFrame | None = None,
    require_group_isolation: bool = True,
    require_participant_isolation: bool = False,
) -> dict:
    errors = []
    splits = ["train", "val", "test"]

    # 1. Image ID overlap
    seen_ids = {}
    for s in splits:
        sub = df[df["split"] == s]
        for img_id in sub["image_id"]:
            if img_id in seen_ids:
                errors.append(f"image_id overlap: {img_id} in {seen_ids[img_id]} and {s}")
            seen_ids[img_id] = s

    # 2. Exact SHA-256 overlap
    if "sha256" in df.columns:
        sha_splits = df.groupby("sha256")["split"].nunique()
        bad_shas = sha_splits[sha_splits > 1]
        if len(bad_shas) > 0:
            errors.append(f"sha256 overlap across splits: {len(bad_shas)} hashes")

    # 3. Capture group isolation
    if require_group_isolation and "capture_group_id" in df.columns:
        grp_splits = df.groupby("capture_group_id")["split"].nunique()
        bad_grps = grp_splits[grp_splits > 1]
        if len(bad_grps) > 0:
            errors.append(f"capture_group_id overlap across splits: {bad_grps.index.tolist()[:10]}")

    # 4. Same-class near-duplicate isolation
    if require_group_isolation and near_dups_df is not None and len(near_dups_df) > 0:
        id_to_split = dict(zip(df["image_id"], df["split"]))
        cross_dups = 0
        for _, row in near_dups_df.iterrows():
            if not bool(row.get("same_class", True)):
                continue
            sa = id_to_split.get(row["image_a"])
            sb = id_to_split.get(row["image_b"])
            if sa is not None and sb is not None and sa != sb:
                cross_dups += 1
        if cross_dups > 0:
            errors.append(f"same-class near-duplicate pairs crossing splits: {cross_dups}")

    # 5. Participant isolation
    if require_participant_isolation and "participant_id" in df.columns:
        valid = df[~df["participant_id"].isin(["UNAVAILABLE_LEGACY", "UNKNOWN", ""])]
        p_splits = valid.groupby("participant_id")["split"].nunique()
        bad_p = p_splits[p_splits > 1]
        if len(bad_p) > 0:
            errors.append(f"participant_id overlap across splits: {bad_p.index.tolist()}")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "split_counts": df["split"].value_counts().to_dict(),
    }


def main():
    parser = argparse.ArgumentParser(description="Validate split CSV for data leakage")
    parser.add_argument("split_csv", type=Path)
    parser.add_argument("--near-dups", type=Path, default=ROOT / "research" / "evidence" / "dataset" / "near_duplicates.csv")
    parser.add_argument("--no-group-check", action="store_true")
    parser.add_argument("--check-participant", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(args.split_csv)
    near_df = pd.read_csv(args.near_dups) if args.near_dups.exists() else None
    res = validate_split_df(
        df,
        near_dups_df=near_df,
        require_group_isolation=not args.no_group_check,
        require_participant_isolation=args.check_participant,
    )
    print(json.dumps(res, indent=2))
    if not res["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()


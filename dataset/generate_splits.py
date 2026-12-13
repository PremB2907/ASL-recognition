#!/usr/bin/env python3
"""
Generate reproducible dataset splits under three explicit protocols:
- Protocol A (protocol_a_legacy_random): Image-level stratified split (LEAKAGE-PRONE baseline only).
- Protocol B (protocol_b_capture_group): Leakage-reduced capture-group split.
- Protocol C (protocol_c_signer_independent): Participant-disjoint split (requires verified participant IDs).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parent.parent


def generate_protocol_a(df: pd.DataFrame, seed: int = 42, val_ratio: float = 0.15, test_ratio: float = 0.15) -> Tuple[pd.DataFrame, dict]:
    """Image-level stratified split. Explicitly labelled leakage-prone."""
    out = df.copy()
    out["split"] = "train"

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio + test_ratio, random_state=seed)
    train_idx, hold_idx = next(sss1.split(out, out["class_label"]))

    hold_df = out.iloc[hold_idx]
    rel_test = test_ratio / (val_ratio + test_ratio)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed + 1)
    val_sub_idx, test_sub_idx = next(sss2.split(hold_df, hold_df["class_label"]))

    out.iloc[hold_idx[val_sub_idx], out.columns.get_loc("split")] = "val"
    out.iloc[hold_idx[test_sub_idx], out.columns.get_loc("split")] = "test"

    report = {
        "protocol": "protocol_a_legacy_random",
        "leakage_warning": "LEAKAGE-PRONE: Image-level split ignores temporal burst correlation and near-duplicate groups.",
        "seed": seed,
        "split_counts": out["split"].value_counts().to_dict(),
        "feasible_all_classes_in_all_splits": True,
    }
    return out, report


def generate_protocol_b(
    df: pd.DataFrame,
    seed: int = 42,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Tuple[pd.DataFrame, dict]:
    """
    Capture-group-disjoint split. Never splits a capture_group_id across splits
    and never falls back to image-level splitting when group counts are insufficient.
    """
    if "capture_group_id" not in df.columns:
        raise ValueError("capture_group_id column missing. Run dataset/build_capture_groups.py first.")

    rng = np.random.default_rng(seed)
    out = df.copy()
    group_split: Dict[str, str] = {}
    infeasible_classes: Dict[str, dict] = {}

    for cls, cls_df in out.groupby("class_label"):
        groups = sorted(cls_df["capture_group_id"].unique().tolist())
        # Sort by group size descending, break ties with deterministic shuffle
        rng.shuffle(groups)
        n_g = len(groups)

        if n_g == 1:
            group_split[groups[0]] = "train"
            infeasible_classes[cls] = {
                "num_groups": 1,
                "reason": "Only 1 capture group available; assigned to train only (val=0, test=0).",
                "splits_covered": ["train"],
            }
        elif n_g == 2:
            # Assign larger group to train, smaller to test (or val), report missing split
            sizes = cls_df.groupby("capture_group_id").size().to_dict()
            groups_sorted = sorted(groups, key=lambda g: sizes[g], reverse=True)
            group_split[groups_sorted[0]] = "train"
            group_split[groups_sorted[1]] = "test"
            infeasible_classes[cls] = {
                "num_groups": 2,
                "reason": "Only 2 capture groups available; assigned to train and test (val=0).",
                "splits_covered": ["train", "test"],
            }
        else:
            # At least 3 groups: guarantee at least 1 group in train, val, test
            sizes = cls_df.groupby("capture_group_id").size().to_dict()
            n_test = max(1, int(round(n_g * test_ratio)))
            n_val = max(1, int(round(n_g * val_ratio)))
            if n_test + n_val >= n_g:
                n_test = 1
                n_val = 1

            # Ensure largest group stays in train if possible
            groups_by_size = sorted(groups, key=lambda g: sizes[g], reverse=True)
            train_anchor = groups_by_size[0]
            remaining = [g for g in groups if g != train_anchor]
            rng.shuffle(remaining)

            test_grps = remaining[:n_test]
            val_grps = remaining[n_test:n_test + n_val]
            train_grps = [train_anchor] + remaining[n_test + n_val:]

            for g in train_grps:
                group_split[g] = "train"
            for g in val_grps:
                group_split[g] = "val"
            for g in test_grps:
                group_split[g] = "test"

    out["split"] = out["capture_group_id"].map(group_split)

    # Check class coverage per split
    coverage = {}
    for s in ["train", "val", "test"]:
        sub = out[out["split"] == s]
        coverage[s] = {
            "num_images": int(len(sub)),
            "num_groups": int(sub["capture_group_id"].nunique()),
            "num_classes": int(sub["class_label"].nunique()),
            "missing_classes": sorted(list(set(out["class_label"].unique()) - set(sub["class_label"].unique()))),
        }

    report = {
        "protocol": "protocol_b_capture_group",
        "seed": seed,
        "total_images": int(len(out)),
        "total_capture_groups": int(out["capture_group_id"].nunique()),
        "split_counts": out["split"].value_counts().to_dict(),
        "coverage_by_split": coverage,
        "infeasible_classes_count": len(infeasible_classes),
        "infeasible_classes": infeasible_classes,
        "feasible_all_classes_in_all_splits": len(infeasible_classes) == 0,
    }
    return out, report


def generate_protocol_c(df: pd.DataFrame, seed: int = 42) -> Tuple[pd.DataFrame | None, dict]:
    """Participant-disjoint split. Fails cleanly if participant IDs are missing or < 3."""
    if "participant_id" not in df.columns:
        return None, {
            "protocol": "protocol_c_signer_independent",
            "status": "BLOCKED",
            "reason": "participant_id column missing.",
        }
    valid_pids = sorted([
        p for p in df["participant_id"].dropna().unique().tolist()
        if str(p) not in ("UNAVAILABLE_LEGACY", "UNKNOWN", "")
    ])
    if len(valid_pids) < 3:
        return None, {
            "protocol": "protocol_c_signer_independent",
            "status": "BLOCKED_INSUFFICIENT_PARTICIPANTS",
            "verified_participants": valid_pids,
            "reason": f"Need >= 3 verified participants for train/val/test signer-independent split; found {len(valid_pids)}.",
        }

    rng = np.random.default_rng(seed)
    pids = list(valid_pids)
    rng.shuffle(pids)
    n = len(pids)
    n_test = max(1, int(round(n * 0.2)))
    n_val = max(1, int(round(n * 0.15)))
    if n_test + n_val >= n:
        n_test = 1
        n_val = 1
    test_p = set(pids[:n_test])
    val_p = set(pids[n_test:n_test + n_val])
    train_p = set(pids[n_test + n_val:])

    out = df[df["participant_id"].isin(valid_pids)].copy()
    out["split"] = out["participant_id"].apply(
        lambda p: "test" if p in test_p else ("val" if p in val_p else "train")
    )
    report = {
        "protocol": "protocol_c_signer_independent",
        "status": "OK",
        "seed": seed,
        "train_participants": sorted(train_p),
        "val_participants": sorted(val_p),
        "test_participants": sorted(test_p),
        "split_counts": out["split"].value_counts().to_dict(),
    }
    return out, report


def main():
    parser = argparse.ArgumentParser(description="Generate dataset splits under Protocols A, B, and C")
    parser.add_argument("--grouped-csv", type=Path, default=ROOT / "research" / "protocols" / "legacy_capture_groups.csv")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "research" / "protocols")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.grouped_csv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df_a, rep_a = generate_protocol_a(df, seed=args.seed)
    df_a.to_csv(args.out_dir / f"split_protocol_a_seed{args.seed}.csv", index=False)

    df_b, rep_b = generate_protocol_b(df, seed=args.seed)
    df_b.to_csv(args.out_dir / f"split_protocol_b_seed{args.seed}.csv", index=False)

    df_c, rep_c = generate_protocol_c(df, seed=args.seed)
    if df_c is not None:
        df_c.to_csv(args.out_dir / f"split_protocol_c_seed{args.seed}.csv", index=False)

    summary = {
        "seed": args.seed,
        "protocol_a": rep_a,
        "protocol_b": rep_b,
        "protocol_c": rep_c,
    }
    with open(args.out_dir / f"split_feasibility_seed{args.seed}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()


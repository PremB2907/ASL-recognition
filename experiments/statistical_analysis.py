#!/usr/bin/env python3
"""
Statistical analysis utilities: multi-seed mean/std aggregation,
capture-group-level bootstrap confidence intervals, and paired McNemar test.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest


def mcnemar_exact_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Paired exact McNemar test comparing two models on identical samples."""
    corr_a = (pred_a == y_true)
    corr_b = (pred_b == y_true)
    n01 = int(np.sum((~corr_a) & corr_b))
    n10 = int(np.sum(corr_a & (~corr_b)))
    n_disc = n01 + n10
    p_val = float(binomtest(min(n01, n10), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {"n01_b_only_correct": n01, "n10_a_only_correct": n10, "discordant_pairs": n_disc, "p_value": round(p_val, 6)}


def group_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_ids: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Cluster/capture-group-level bootstrap 95% CI for accuracy."""
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(group_ids)
    grp_indices = {g: np.where(group_ids == g)[0] for g in unique_groups}
    accs = []
    for _ in range(n_boot):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([grp_indices[g] for g in sampled])
        accs.append(float(np.mean(y_pred[idx] == y_true[idx])))
    lo, hi = np.percentile(accs, [2.5, 97.5])
    return {
        "n_groups": int(len(unique_groups)),
        "n_boot": n_boot,
        "mean_acc": round(float(np.mean(accs)), 6),
        "ci95_low": round(float(lo), 6),
        "ci95_high": round(float(hi), 6),
    }


def main():
    parser = argparse.ArgumentParser(description="Aggregate multi-seed baseline summaries")
    parser.add_argument("--summary-csv", type=Path, default=Path("results/baselines_summary.csv"))
    args = parser.parse_args()
    if not args.summary_csv.exists():
        print(json.dumps({"status": "NOT_RUN", "reason": f"{args.summary_csv} not found."}, indent=2))
        return
    df = pd.read_csv(args.summary_csv)
    agg = df.groupby("backbone")[["test_top1", "test_macro_f1", "test_ece_cal"]].agg(["mean", "std"]).round(4)
    print(agg)


if __name__ == "__main__":
    main()


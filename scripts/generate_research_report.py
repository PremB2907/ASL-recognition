#!/usr/bin/env python3
"""
Aggregate all verified audit, ablation, robustness, and hardware benchmark
outputs into research/reports/research_summary.md.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def main():
    out_path = ROOT / "research" / "reports" / "research_summary.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sections = ["# ASL-Fusion Automated Research Summary\n"]

    p_path = ROOT / "research" / "evidence" / "pangram" / "error_analysis.json"
    if p_path.exists():
        p = json.loads(p_path.read_text())
        c = p["combined"]
        sections.append(
            f"## 1. Historical Pangram Audit\n"
            f"- Combined micro-CER: **{c['micro_cer']*100:.2f}%** ($1-\\text{{CER}}$ = **{c['char_accuracy_1_minus_cer']*100:.2f}%**), "
            f"Exact trial matches: **{c['exact_sequence_matches']}/{c['trials']}** ({c['exact_sequence_match_rate']*100:.1f}%).\n"
            f"- Historical 96.08% claim status: `{p['historical_claim_status']}`.\n"
        )

    d_path = ROOT / "research" / "evidence" / "dataset" / "dataset_summary.json"
    if d_path.exists():
        d = json.loads(d_path.read_text())
        sections.append(
            f"## 2. Legacy Dataset Forensic Audit\n"
            f"- Images: **{d['total_readable_images']}** across **{d['num_classes']}** classes (min {d['class_count_min']}, max {d['class_count_max']}).\n"
            f"- Per-image participant IDs: `{d['per_image_participant_ids_available']}`.\n"
            f"- Dynamic J/Z recordings: `{d['dynamic_jz_recordings_available']}`.\n"
        )

    ab_path = ROOT / "results" / "ablation" / "metrics.csv"
    if ab_path.exists():
        ab = pd.read_csv(ab_path).fillna("--")
        cols = list(ab.columns)
        md_lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        for _, r in ab.iterrows():
            md_lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
        sections.append("## 3. Ablation Suite\n\n" + "\n".join(md_lines) + "\n")

    out_path.write_text("\n".join(sections), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()


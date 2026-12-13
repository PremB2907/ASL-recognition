#!/usr/bin/env python3
"""
Generate LaTeX tables from verified experiment outputs.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TEX_DIR = ROOT / "research" / "manuscript"


def main():
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    lines = ["% Auto-generated results tables from verified outputs\n"]

    pangram_json = ROOT / "research" / "evidence" / "pangram" / "error_analysis.json"
    if pangram_json.exists():
        p = json.loads(pangram_json.read_text())
        lines.append(r"\begin{table}[t]")
        lines.append(r"\centering")
        lines.append(r"\caption{Forensic Audit of Historical Pangram Trials (20 Trials, 700 Reference Characters)}")
        lines.append(r"\begin{tabular}{lcccc}")
        lines.append(r"\hline")
        lines.append(r"Evidence Source & Trials & Edits ($S+I+D$) & CER & $1-\text{CER}$ \\")
        lines.append(r"\hline")
        for dev, d in p["devices"].items():
            lines.append(f"{dev.replace('_', r'\\_')} & {d['trials']} & {d['edit_distance']} & {d['cer']*100:.2f}\\% & {d['char_accuracy_1_minus_cer']*100:.2f}\\% \\\\")
        c = p["combined"]
        lines.append(f"Combined & {c['trials']} & {c['total_edit_distance']} & {c['micro_cer']*100:.2f}\\% & {c['char_accuracy_1_minus_cer']*100:.2f}\\% \\\\")
        lines.append(r"\hline")
        lines.append(r"\end{tabular}")
        lines.append(r"\end{table}" + "\n")

    (TEX_DIR / "results_tables.tex").write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated {TEX_DIR / 'results_tables.tex'}")


if __name__ == "__main__":
    main()


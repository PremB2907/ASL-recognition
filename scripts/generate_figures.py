#!/usr/bin/env python3
"""
Generate publication-quality figures from verified experiment outputs
(confusion matrices, risk-coverage curves, synthetic robustness degradation,
and hardware latency comparisons).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "research" / "reports" / "figures"


def plot_robustness():
    csv_path = ROOT / "results" / "robustness" / "synthetic_stress_tests.csv"
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(df["condition"], df["top1_accuracy"] * 100.0, color="#2b6cb0", edgecolor="#1a365d")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_title("Synthetic Stress Test Robustness (Legacy Model on Protocol A Test Split)")
    plt.xticks(rotation=25, ha="right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "synthetic_robustness.png", dpi=300)
    plt.close(fig)


def plot_latency():
    cpu_p = ROOT / "research" / "evidence" / "hardware" / "benchmark_cpu.json"
    gpu_p = ROOT / "research" / "evidence" / "hardware" / "benchmark_gpu.json"
    if not (cpu_p.exists() and gpu_p.exists()):
        return
    cpu = json.loads(cpu_p.read_text())
    gpu = json.loads(gpu_p.read_text())
    if "metrics" not in cpu or "metrics" not in gpu:
        return
    labels = ["CPU (Batch=1)", "RTX 2050 GPU (Batch=1)"]
    means = [cpu["metrics"]["mean_ms"], gpu["metrics"]["mean_ms"]]
    p95s = [cpu["metrics"]["p95_ms"], gpu["metrics"]["p95_ms"]]

    x = np.arange(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(x - w / 2, means, width=w, label="Mean (ms)", color="#3182ce")
    ax.bar(x + w / 2, p95s, width=w, label="P95 (ms)", color="#dd6b20")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Model Inference Latency: CPU vs. RTX 2050 GPU")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "latency_cpu_vs_gpu.png", dpi=300)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_robustness()
    plot_latency()
    print(f"Figures generated in {FIG_DIR}")


if __name__ == "__main__":
    main()


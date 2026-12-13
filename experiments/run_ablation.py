#!/usr/bin/env python3
"""
Execute ASL-Fusion ablation suite (A0-A11).
Runs all experiments feasible on currently available data and explicitly
records BLOCKED / PENDING status for experiments requiring new raw-frame,
clean-landmark, sequence, or dynamic J/Z recordings.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.uncertainty import fit_temperature
from experiments.common import (
    create_run_dir,
    evaluate_predictions,
    load_split_arrays,
    make_tf_dataset,
    set_deterministic_seed,
)
from experiments.train_baselines import run_single


def eval_legacy_a0(split_csv: Path, classes_26: list, img_size: int = 300) -> dict:
    """A0: Evaluate preserved sign_model.h5 on the split's val/test sets."""
    model_path = ROOT / "sign_model.h5"
    if not model_path.exists():
        return {"status": "FAILED", "reason": "sign_model.h5 missing"}

    model = tf.keras.models.load_model(str(model_path), compile=False)
    data = load_split_arrays(split_csv, classes=classes_26, img_size=img_size)
    x_va, y_va = data["val"]
    x_te, y_te = data["test"]

    val_ds = make_tf_dataset(x_va, y_va, "mobilenet_v2_legacy", len(classes_26), 32, training=False)
    test_ds = make_tf_dataset(x_te, y_te, "mobilenet_v2_legacy", len(classes_26), 32, training=False)

    val_probs = model.predict(val_ds, verbose=0)
    temp = fit_temperature(val_probs, y_va, is_logits=False)

    t0 = time.perf_counter()
    test_probs = model.predict(test_ds, verbose=0)
    infer_total_ms = (time.perf_counter() - t0) * 1000.0
    per_sample_ms = infer_total_ms / max(1, len(y_te))

    metrics = evaluate_predictions(test_probs, y_te, classes_26, temperature=temp)
    return {
        "id": "A0",
        "name": "Original Historical Model (sign_model.h5, legacy [0,1], 26-class)",
        "status": "POTENTIALLY_CONTAMINATED_UNKNOWN_TRAINING_SPLIT",
        "num_classes": 26,
        "params": int(model.count_params()),
        "top1_accuracy": metrics["top1_accuracy"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "macro_f1": metrics["macro_f1"],
        "ece_calibrated": metrics["ece_calibrated"],
        "batch_infer_ms_per_sample": round(per_sample_ms, 3),
        "notes": "Evaluated on Protocol A (26-class). Training split provenance of sign_model.h5 is unknown (may overlap test set). Not directly comparable to 24-class A2.",
    }


def main():
    parser = argparse.ArgumentParser(description="Run ASL-Fusion ablation suite")
    parser.add_argument("--split-csv", type=Path, default=ROOT / "research" / "protocols" / "split_protocol_a_seed42.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    args.split_csv = args.split_csv.resolve()

    out_dir = ROOT / "results" / "ablation"
    out_dir.mkdir(parents=True, exist_ok=True)

    classes_26 = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
    classes_24 = [c for c in "ABCDEFGHIKLMNOPQRSTUVWXY"]

    rows = []

    # A0: Legacy sign_model.h5
    rows.append(eval_legacy_a0(args.split_csv, classes_26, img_size=300))

    # A1: Full-frame visual classifier -> BLOCKED on legacy Data/
    rows.append({
        "id": "A1",
        "name": "Full-Frame Visual Classifier",
        "status": "BLOCKED_NO_FULL_FRAMES",
        "params": None,
        "top1_accuracy": None,
        "balanced_accuracy": None,
        "macro_f1": None,
        "ece_calibrated": None,
        "batch_infer_ms_per_sample": None,
        "notes": "Legacy Data/ contains pre-cropped 300x300 images only; full webcam frames not preserved.",
    })

    # A2: Fixed-padding ROI visual classifier (ImageNet MobileNetV2)
    a2_res = run_single(
        backbone="mobilenet_v2",
        split_csv=args.split_csv,
        classes=classes_24,
        img_size=224,
        batch_size=32,
        base_epochs=4,
        finetune_epochs=6,
        seed=args.seed,
        smoke_test=args.smoke_test,
    )
    rows.append({
        "id": "A2",
        "name": "Fixed-Padding ROI Visual Classifier (MobileNetV2 ImageNet, 24-class)",
        "status": "SMOKE_TEST" if args.smoke_test else "COMPLETE_ON_LEGACY_PROTOCOL_A_24CLASS",
        "num_classes": 24,
        "params": a2_res["complexity"]["total_params"],
        "top1_accuracy": a2_res["test_metrics"]["top1_accuracy"],
        "balanced_accuracy": a2_res["test_metrics"]["balanced_accuracy"],
        "macro_f1": a2_res["test_metrics"]["macro_f1"],
        "ece_calibrated": a2_res["test_metrics"]["ece_calibrated"],
        "batch_infer_ms_per_sample": None,
        "notes": f"Experiment ID: {a2_res['experiment_id']}. 24 static classes only; not directly comparable to 26-class A0.",
    })

    blocked_specs = [
        ("A3", "Adaptive ROI Visual Classifier", "BLOCKED_NO_FULL_FRAMES", "Requires uncropped full frames."),
        ("A4", "Geometry-Only Classifier (21 Landmarks MLP)", "BLOCKED_NO_CLEAN_LANDMARKS", "Legacy Data/ landmark re-detection rate is 0.49% (14/2849) due to tight crops + overlays."),
        ("A5", "Simple Visual-Geometric Concatenation", "BLOCKED_NO_CLEAN_LANDMARKS", "Requires paired clean ROI + 21 landmarks."),
        ("A6", "Fixed-Weight Fusion (alpha=0.5)", "BLOCKED_NO_CLEAN_LANDMARKS", "Requires paired clean ROI + 21 landmarks."),
        ("A7", "Learned Gating Without Quality Features", "BLOCKED_NO_CLEAN_LANDMARKS", "Requires paired clean ROI + 21 landmarks."),
        ("A8", "Reliability-Gated Fusion (with quality features q)", "BLOCKED_NO_CLEAN_LANDMARKS", "Requires paired clean ROI + 21 landmarks."),
        ("A9", "Reliability-Gated Fusion + Fixed Temporal Filtering", "PENDING_SEQUENCES", "Requires recorded continuous fingerspelling sequences."),
        ("A10", "Reliability-Gated Fusion + Adaptive Temporal Decoding", "PENDING_SEQUENCES", "Requires recorded continuous fingerspelling sequences."),
        ("A11", "Complete System + Trained Motion Recognition (J/Z)", "PENDING_DYNAMIC_RECORDINGS", "Requires dynamic J/Z landmark sequences."),
    ]
    for eid, name, status, note in blocked_specs:
        rows.append({
            "id": eid,
            "name": name,
            "status": status,
            "params": None,
            "top1_accuracy": None,
            "balanced_accuracy": None,
            "macro_f1": None,
            "ece_calibrated": None,
            "batch_infer_ms_per_sample": None,
            "notes": note,
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "metrics.csv", index=False)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    # LaTeX table
    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Ablation Study Status and Results (A0--A11)}",
        r"\begin{tabular}{llccc}",
        r"\hline",
        r"ID & Configuration & Status & Top-1 Acc & Macro-F1 \\",
        r"\hline",
    ]
    for r in rows:
        acc_s = f"{r['top1_accuracy']*100:.2f}\\%" if r["top1_accuracy"] is not None else r["status"].replace("_", r"\_")
        f1_s = f"{r['macro_f1']*100:.2f}\\%" if r["macro_f1"] is not None else "--"
        st_s = r["status"].replace("_", r"\_")
        nm_s = r["name"].replace("_", r"\_")
        tex_lines.append(f"{r['id']} & {nm_s} & {st_s} & {acc_s} & {f1_s} \\\\")
    tex_lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    (out_dir / "ablation_table.tex").write_text("\n".join(tex_lines), encoding="utf-8")

    # Comparison plot for completed rows
    done_df = df[df["top1_accuracy"].notna()]
    if len(done_df) > 0:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(done_df["id"], done_df["top1_accuracy"] * 100.0, color=["#4a5568", "#2b6cb0"][:len(done_df)])
        ax.set_ylim(0, 105)
        ax.set_ylabel("Top-1 Accuracy (%)")
        ax.set_title("Completed Ablation Variants (Legacy Protocol A)")
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / "comparison.png", dpi=300)
        plt.close(fig)

    (out_dir / "README.md").write_text(
        "# Ablation Study Results\n\n"
        "See `metrics.csv`, `metrics.json`, and `ablation_table.tex`.\n"
        "Experiments A1 and A3-A11 are explicitly marked `BLOCKED` or `PENDING` because the legacy `Data/`\n"
        "directory lacks uncropped full frames, clean landmarks (0.49% detection), continuous sequences, and dynamic J/Z recordings.\n",
        encoding="utf-8",
    )
    print(f"Ablation suite written to {out_dir}")


if __name__ == "__main__":
    main()


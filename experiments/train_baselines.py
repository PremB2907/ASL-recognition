#!/usr/bin/env python3
"""
Train and evaluate visual baseline architectures on identical dataset splits
with deterministic validation preprocessing and full calibration/uncertainty metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.uncertainty import fit_temperature
from experiments.common import (
    create_run_dir,
    evaluate_predictions,
    file_sha256,
    get_git_sha,
    load_split_arrays,
    make_tf_dataset,
    set_deterministic_seed,
)
from models.factory import build_visual_classifier, summarize_model_complexity


def run_single(
    backbone: str,
    split_csv: Path,
    classes: list,
    img_size: int,
    batch_size: int,
    base_epochs: int,
    finetune_epochs: int,
    seed: int,
    smoke_test: bool = False,
) -> dict:
    set_deterministic_seed(seed)
    split_csv = split_csv.resolve()
    exp_name = f"{'smoke_' if smoke_test else ''}baseline_{backbone}"
    exp_id, run_dir = create_run_dir(exp_name, seed)
    if smoke_test:
        run_dir = ROOT / "results" / "smoke_runs" / exp_id
        run_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ROOT / "checkpoints" / "smoke" / f"{exp_id}.keras"
    else:
        ckpt_path = ROOT / "checkpoints" / f"{exp_id}.keras"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    data = load_split_arrays(split_csv, classes=classes, img_size=img_size)
    x_tr, y_tr = data["train"]
    x_va, y_va = data["val"]
    x_te, y_te = data["test"]

    if smoke_test:
        x_tr, y_tr = x_tr[:64], y_tr[:64]
        x_va, y_va = x_va[:32], y_va[:32]
        x_te, y_te = x_te[:32], y_te[:32]
        base_epochs = 1
        finetune_epochs = 1

    num_classes = len(classes)
    train_ds = make_tf_dataset(x_tr, y_tr, backbone, num_classes, batch_size, training=True, seed=seed)
    val_ds = make_tf_dataset(x_va, y_va, backbone, num_classes, batch_size, training=False, seed=seed)
    test_ds = make_tf_dataset(x_te, y_te, backbone, num_classes, batch_size, training=False, seed=seed)

    model, base = build_visual_classifier(
        backbone_name=backbone,
        num_classes=num_classes,
        input_shape=(img_size, img_size, 3),
        weights=None if smoke_test else "imagenet",
    )
    complexity = summarize_model_complexity(model)

    if backbone != "custom_cnn":
        base.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    t_start = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()

    cbs = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt_path), monitor="val_loss", save_best_only=True, verbose=0),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=0),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=0),
        tf.keras.callbacks.CSVLogger(str(run_dir / "training_log.csv"), append=False),
    ]

    model.fit(train_ds, validation_data=val_ds, epochs=base_epochs, callbacks=cbs, verbose=2)

    if backbone != "custom_cnn" and finetune_epochs > 0:
        base.trainable = True
        fine_at = max(0, len(base.layers) - 40)
        for i, layer in enumerate(base.layers):
            layer.trainable = (i >= fine_at)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-4),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        cbs_ft = [
            tf.keras.callbacks.ModelCheckpoint(str(ckpt_path), monitor="val_loss", save_best_only=True, verbose=0),
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=0),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=0),
            tf.keras.callbacks.CSVLogger(str(run_dir / "training_log.csv"), append=True),
        ]
        model.fit(train_ds, validation_data=val_ds, epochs=finetune_epochs, callbacks=cbs_ft, verbose=2)

    train_sec = time.perf_counter() - t0
    t_end = datetime.now(timezone.utc).isoformat()

    # Load best checkpoint if saved
    if ckpt_path.exists():
        model = tf.keras.models.load_model(str(ckpt_path), compile=False)

    # Calibrate temperature on validation set ONLY
    val_probs = model.predict(val_ds, verbose=0)
    temp = fit_temperature(val_probs, y_va, is_logits=False)
    val_metrics = evaluate_predictions(val_probs, y_va, classes, temperature=temp)

    test_probs = model.predict(test_ds, verbose=0)
    test_metrics = evaluate_predictions(test_probs, y_te, classes, temperature=temp)

    summary = {
        "experiment_id": exp_id,
        "smoke_test": smoke_test,
        "git_sha": get_git_sha(),
        "split_csv": str(split_csv.relative_to(ROOT)),
        "split_sha256": file_sha256(split_csv),
        "backbone": backbone,
        "img_size": img_size,
        "num_classes": num_classes,
        "classes": classes,
        "seed": seed,
        "train_start_utc": t_start,
        "train_end_utc": t_end,
        "train_duration_sec": round(train_sec, 2),
        "checkpoint_path": str(ckpt_path.relative_to(ROOT)),
        "checkpoint_size_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 3) if ckpt_path.exists() else None,
        "complexity": complexity,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[{exp_id}] Test Top-1={test_metrics['top1_accuracy']:.4f}, Macro-F1={test_metrics['macro_f1']:.4f}, ECE_cal={test_metrics['ece_calibrated']:.4f}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Train visual baseline models")
    parser.add_argument("--split-csv", type=Path, default=ROOT / "research" / "protocols" / "split_protocol_a_seed42.csv")
    parser.add_argument("--backbones", nargs="+", default=["mobilenet_v2_legacy", "mobilenet_v2", "mobilenet_v3_small", "efficientnet_v2_b0", "custom_cnn"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--base-epochs", type=int, default=5)
    parser.add_argument("--finetune-epochs", type=int, default=8)
    parser.add_argument("--mode", choices=["static_24", "legacy_26"], default="static_24")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.mode == "static_24":
        classes = [c for c in "ABCDEFGHIKLMNOPQRSTUVWXY"]
    else:
        classes = [chr(c) for c in range(ord("A"), ord("Z") + 1)]

    all_runs = []
    for bb in args.backbones:
        for s in args.seeds:
            res = run_single(
                backbone=bb,
                split_csv=args.split_csv,
                classes=classes,
                img_size=args.img_size,
                batch_size=args.batch_size,
                base_epochs=args.base_epochs,
                finetune_epochs=args.finetune_epochs,
                seed=s,
                smoke_test=args.smoke_test,
            )
            all_runs.append({
                "experiment_id": res["experiment_id"],
                "backbone": bb,
                "seed": s,
                "params": res["complexity"]["total_params"],
                "val_top1": res["val_metrics"]["top1_accuracy"],
                "test_top1": res["test_metrics"]["top1_accuracy"],
                "test_macro_f1": res["test_metrics"]["macro_f1"],
                "test_ece_cal": res["test_metrics"]["ece_calibrated"],
                "train_sec": res["train_duration_sec"],
            })

    out_csv = ROOT / "results" / ("smoke_baselines_summary.csv" if args.smoke_test else "baselines_summary.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_runs).to_csv(out_csv, index=False)
    print(f"Saved summary to {out_csv}")


if __name__ == "__main__":
    main()


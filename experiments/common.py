"""
Shared experiment tracking, deterministic dataset loading, and evaluation
utilities for ASL-Fusion.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from core.uncertainty import (
    apply_temperature_scaling,
    brier_score_multiclass,
    expected_calibration_error,
    fit_temperature,
    risk_coverage_curve,
)
from models.visual_encoder import get_visual_preprocessor

ROOT = Path(__file__).resolve().parent.parent


def set_deterministic_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def get_git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "UNKNOWN"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def create_run_dir(exp_name: str, seed: int) -> Tuple[str, Path]:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    exp_id = f"{exp_name}_seed{seed}_{ts}"
    run_dir = ROOT / "results" / "runs" / exp_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return exp_id, run_dir


def load_split_arrays(
    split_csv: Path,
    classes: List[str],
    img_size: int = 224,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Load images into RGB uint8 arrays per split ('train', 'val', 'test')
    restricted to `classes`.
    """
    df = pd.read_csv(split_csv)
    df = df[df["class_label"].isin(classes)].copy()
    label_to_idx = {c: i for i, c in enumerate(classes)}

    out = {}
    for split_name in ["train", "val", "test"]:
        sub = df[df["split"] == split_name]
        imgs = []
        ys = []
        for _, row in sub.iterrows():
            p = ROOT / row["rel_path"]
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if rgb.shape[0] != img_size or rgb.shape[1] != img_size:
                rgb = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
            imgs.append(rgb)
            ys.append(label_to_idx[row["class_label"]])
        if imgs:
            out[split_name] = (np.stack(imgs, axis=0), np.array(ys, dtype=np.int64))
        else:
            out[split_name] = (np.zeros((0, img_size, img_size, 3), dtype=np.uint8), np.zeros((0,), dtype=np.int64))
    return out


def make_tf_dataset(
    x_uint8: np.ndarray,
    y_int: np.ndarray,
    backbone_name: str,
    num_classes: int,
    batch_size: int = 32,
    training: bool = False,
    seed: int = 42,
) -> tf.data.Dataset:
    """
    Build deterministic tf.data.Dataset. Training applies mild geometric/color
    augmentation ONLY when `training=True`; val/test never apply augmentation.
    """
    preproc = get_visual_preprocessor(backbone_name)
    y_oh = tf.keras.utils.to_categorical(y_int, num_classes=num_classes)
    ds = tf.data.Dataset.from_tensor_slices((x_uint8, y_oh))
    if training:
        ds = ds.shuffle(buffer_size=max(1, len(x_uint8)), seed=seed, reshuffle_each_iteration=True)

    aug_layer = tf.keras.Sequential([
        tf.keras.layers.RandomRotation(0.04, fill_mode="constant", fill_value=255.0),
        tf.keras.layers.RandomZoom(0.08, fill_mode="constant", fill_value=255.0),
        tf.keras.layers.RandomTranslation(0.08, 0.08, fill_mode="constant", fill_value=255.0),
    ]) if training else None

    def _map_fn(img, label):
        x = tf.cast(img, tf.float32)
        if aug_layer is not None:
            x = aug_layer(x, training=True)
        x = preproc(x)
        return x, label

    return ds.batch(batch_size).map(_map_fn, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def evaluate_predictions(
    probs: np.ndarray,
    y_true: np.ndarray,
    classes: List[str],
    temperature: float = 1.0,
) -> Dict:
    y_pred = np.argmax(probs, axis=1)
    top1 = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_p = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    ece_raw, rel_bins = expected_calibration_error(probs, y_true, n_bins=15)
    brier_raw = brier_score_multiclass(probs, y_true)

    probs_cal = apply_temperature_scaling(probs, temperature, is_logits=False)
    ece_cal, _ = expected_calibration_error(probs_cal, y_true, n_bins=15)
    brier_cal = brier_score_multiclass(probs_cal, y_true)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    rc = risk_coverage_curve(probs_cal, y_true)

    return {
        "num_samples": int(len(y_true)),
        "top1_accuracy": round(top1, 6),
        "balanced_accuracy": round(bal_acc, 6),
        "macro_precision": round(macro_p, 6),
        "macro_recall": round(macro_r, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "ece_uncalibrated": round(ece_raw, 6),
        "brier_uncalibrated": round(brier_raw, 6),
        "temperature_applied": round(float(temperature), 6),
        "ece_calibrated": round(ece_cal, 6),
        "brier_calibrated": round(brier_cal, 6),
        "reliability_bins": rel_bins,
        "risk_coverage": rc,
        "confusion_matrix": cm.tolist(),
    }


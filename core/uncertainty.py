"""
Uncertainty quantification, temperature scaling calibration, ECE, Brier score,
and risk-coverage analysis for ASL-Fusion.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
from scipy.optimize import minimize_scalar


def compute_prediction_uncertainty(probs: np.ndarray) -> Dict[str, float]:
    """Compute top1 confidence, top1-top2 margin, and normalized predictive entropy."""
    p = np.asarray(probs, dtype=np.float64)
    p = np.clip(p, 1e-12, 1.0)
    p = p / np.sum(p)

    sorted_p = np.sort(p)[::-1]
    top1 = float(sorted_p[0])
    top2 = float(sorted_p[1]) if len(sorted_p) > 1 else 0.0
    margin = top1 - top2

    entropy = float(-np.sum(p * np.log(p)))
    max_entropy = math.log(max(2, len(p)))
    norm_entropy = entropy / max_entropy
    return {
        "confidence": top1,
        "margin": margin,
        "entropy": entropy,
        "normalized_entropy": norm_entropy,
    }


def _probs_to_log_probs(probs: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    return np.log(p)


def apply_temperature_scaling(probs_or_logits: np.ndarray, temperature: float, is_logits: bool = False) -> np.ndarray:
    t = max(1e-3, float(temperature))
    logits = np.asarray(probs_or_logits, dtype=np.float64) if is_logits else _probs_to_log_probs(probs_or_logits)
    scaled = logits / t
    scaled = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_s = np.exp(scaled)
    return exp_s / np.sum(exp_s, axis=-1, keepdims=True)


def fit_temperature(probs_or_logits: np.ndarray, y_true: np.ndarray, is_logits: bool = False) -> float:
    """Fit scalar temperature T > 0 on validation set by minimizing NLL."""
    logits = np.asarray(probs_or_logits, dtype=np.float64) if is_logits else _probs_to_log_probs(probs_or_logits)
    y = np.asarray(y_true, dtype=np.int64)

    def nll_loss(t: float) -> float:
        p = apply_temperature_scaling(logits, t, is_logits=True)
        idx = np.arange(len(y))
        return float(-np.mean(np.log(np.clip(p[idx, y], 1e-12, 1.0))))

    res = minimize_scalar(nll_loss, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> Tuple[float, dict]:
    """Compute Expected Calibration Error (ECE) and bin statistics for reliability diagrams."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    confidences = np.max(p, axis=1)
    predictions = np.argmax(p, axis=1)
    accuracies = (predictions == y).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_info = []
    n = len(y)

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            ece += (cnt / float(n)) * abs(avg_acc - avg_conf)
            bins_info.append({
                "bin_low": round(float(lo), 4),
                "bin_high": round(float(hi), 4),
                "count": cnt,
                "avg_confidence": round(avg_conf, 4),
                "avg_accuracy": round(avg_acc, 4),
            })
        else:
            bins_info.append({
                "bin_low": round(float(lo), 4),
                "bin_high": round(float(hi), 4),
                "count": 0,
                "avg_confidence": None,
                "avg_accuracy": None,
            })

    return float(ece), {"n_bins": n_bins, "bins": bins_info}


def brier_score_multiclass(probs: np.ndarray, y_true: np.ndarray) -> float:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    one_hot = np.zeros_like(p)
    one_hot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def risk_coverage_curve(probs: np.ndarray, y_true: np.ndarray, thresholds=None) -> list:
    """Evaluate selective classification accuracy vs coverage across confidence thresholds."""
    if thresholds is None:
        thresholds = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    conf = np.max(p, axis=1)
    pred = np.argmax(p, axis=1)
    n = len(y)
    curve = []
    for thr in thresholds:
        mask = conf >= thr
        cov = float(np.mean(mask))
        acc = float(np.mean(pred[mask] == y[mask])) if np.any(mask) else None
        curve.append({
            "threshold": float(thr),
            "accepted": int(np.sum(mask)),
            "total": int(n),
            "coverage": round(cov, 4),
            "selective_accuracy": round(acc, 4) if acc is not None else None,
        })
    return curve


"""Ranking, probability-quality and operating-point metrics (§10.5)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

_EPS = 1e-15


def prevalence(y: np.ndarray) -> float:
    return float(np.mean(y)) if y.size else float("nan")


def ranking_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    """PR-AUC (Average Precision), ROC-AUC and the no-skill AP reference (= prevalence)."""
    n_pos = int(y.sum())
    out = {
        "n_rows": int(y.size),
        "n_positive": n_pos,
        "prevalence": prevalence(y),
        "no_skill_average_precision": prevalence(y),
        "average_precision": None,
        "roc_auc": None,
    }
    if 0 < n_pos < y.size:
        out["average_precision"] = float(average_precision_score(y, p))
        out["roc_auc"] = float(roc_auc_score(y, p))
    return out


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p.astype(np.float64) - y) ** 2))


def log_loss_score(y: np.ndarray, p: np.ndarray) -> float:
    q = np.clip(p.astype(np.float64), _EPS, 1.0 - _EPS)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1.0 - q)))


def reliability_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Equal-frequency reliability bins with counts and positive counts (§10.6)."""
    if y.size == 0:
        return []
    order = np.argsort(p, kind="stable")
    bins = []
    for idx in np.array_split(order, min(n_bins, y.size)):
        if idx.size == 0:
            continue
        yb, pb = y[idx], p[idx]
        bins.append(
            {
                "count": int(idx.size),
                "positives": int(yb.sum()),
                "mean_predicted": float(pb.mean()),
                "observed_rate": float(yb.mean()),
            }
        )
    return bins


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Count-weighted |observed - predicted| over equal-frequency bins."""
    bins = reliability_bins(y, p, n_bins)
    total = sum(b["count"] for b in bins)
    if total == 0:
        return float("nan")
    return float(
        sum(b["count"] * abs(b["observed_rate"] - b["mean_predicted"]) for b in bins) / total
    )


def probability_metrics(y: np.ndarray, p: np.ndarray, *, reference_prevalence: float) -> dict:
    """Brier, log loss, ECE and Brier skill vs. the constant training-prevalence forecast."""
    brier = brier_score(y, p)
    ref_brier = brier_score(y, np.full(y.shape, reference_prevalence))
    return {
        "brier": brier,
        "log_loss": log_loss_score(y, p),
        "ece_equal_frequency_10": expected_calibration_error(y, p),
        "reference_brier_train_prevalence": ref_brier,
        "brier_skill_score": (1.0 - brier / ref_brier) if ref_brier > 0 else None,
    }


def confusion_at_threshold(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    """Confusion matrix and precision/recall/F1 with the rule ``p >= threshold`` => positive."""
    pred = p >= threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "alert_rate": (tp + fp) / y.size if y.size else float("nan"),
    }

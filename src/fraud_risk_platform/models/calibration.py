"""Post-hoc probability calibration fitted strictly on ``VAL_CAL`` (§10.6).

Compares sigmoid (Platt) and isotonic calibrators. Because an isotonic fit is
optimistic in-sample, the method is chosen on deterministic stratified
out-of-fold predictions *within* ``VAL_CAL`` (``random_state`` fixed); the
winner is then refit on all of ``VAL_CAL``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from fraud_risk_platform.models.metrics import (
    brier_score,
    expected_calibration_error,
    log_loss_score,
    reliability_bins,
)

CALIBRATION_METHODS: Final[tuple[str, ...]] = ("sigmoid", "isotonic")
MIN_CALIBRATION_POSITIVES: Final[int] = 50  # §10.3 support floor
_CLIP: Final[float] = 1e-12


class CalibrationSupportError(RuntimeError):
    """Raised when VAL_CAL cannot support calibration (calibration is then unverified)."""


def _logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype=np.float64), _CLIP, 1.0 - _CLIP)
    return np.log(q / (1.0 - q)).reshape(-1, 1)


class SigmoidCalibrator:
    """Platt scaling: logistic regression on the logit of the raw probability."""

    method = "sigmoid"

    def __init__(self) -> None:
        self._lr = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)

    def fit(self, p: np.ndarray, y: np.ndarray) -> SigmoidCalibrator:
        self._lr.fit(_logit(p), y)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        return self._lr.predict_proba(_logit(p))[:, 1]

    def parameters(self) -> dict:
        return {
            "slope": float(self._lr.coef_[0][0]),
            "intercept": float(self._lr.intercept_[0]),
        }


class IsotonicCalibrator:
    """Monotone non-parametric calibration, clipped outside the fitted range."""

    method = "isotonic"

    def __init__(self) -> None:
        self._iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")

    def fit(self, p: np.ndarray, y: np.ndarray) -> IsotonicCalibrator:
        self._iso.fit(np.asarray(p, dtype=np.float64), y)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        return np.asarray(self._iso.predict(np.asarray(p, dtype=np.float64)), dtype=np.float64)

    def parameters(self) -> dict:
        return {"n_thresholds": int(len(self._iso.X_thresholds_))}


def make_calibrator(method: str) -> SigmoidCalibrator | IsotonicCalibrator:
    if method == "sigmoid":
        return SigmoidCalibrator()
    if method == "isotonic":
        return IsotonicCalibrator()
    raise ValueError(
        f"Unknown calibration method {method!r}; expected one of {CALIBRATION_METHODS}"
    )


@dataclass
class CalibrationResult:
    calibrator: SigmoidCalibrator | IsotonicCalibrator
    report: dict


def _score(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "brier": brier_score(y, p),
        "log_loss": log_loss_score(y, p),
        "ece_equal_frequency_10": expected_calibration_error(y, p),
    }


def fit_calibrator(
    raw_p: np.ndarray,
    y: np.ndarray,
    *,
    random_state: int = 42,
    n_folds: int = 5,
    methods: tuple[str, ...] = CALIBRATION_METHODS,
) -> CalibrationResult:
    """Select and fit a calibrator on ``VAL_CAL`` predictions only."""
    n_pos = int(y.sum())
    if n_pos < MIN_CALIBRATION_POSITIVES or n_pos == y.size:
        raise CalibrationSupportError(
            f"VAL_CAL has {n_pos} positives of {y.size}; need >= {MIN_CALIBRATION_POSITIVES} "
            "and both classes. Calibration is unverified."
        )

    folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    oof_scores: dict[str, dict] = {}
    for method in methods:
        oof = np.empty(y.shape, dtype=np.float64)
        for train_idx, test_idx in folds.split(raw_p.reshape(-1, 1), y):
            cal = make_calibrator(method).fit(raw_p[train_idx], y[train_idx])
            oof[test_idx] = cal.predict(raw_p[test_idx])
        oof_scores[method] = _score(y, oof)

    selected = min(
        methods,
        key=lambda m: (oof_scores[m]["brier"], oof_scores[m]["log_loss"], methods.index(m)),
    )
    calibrator = make_calibrator(selected).fit(raw_p, y)
    calibrated = calibrator.predict(raw_p)

    before = _score(y, raw_p)
    after = _score(y, calibrated)
    report = {
        "selected_method": selected,
        "selection_rule": "min out-of-fold Brier within VAL_CAL, tie-break log loss",
        "n_folds": n_folds,
        "random_state": random_state,
        "sample_size": int(y.size),
        "positive_count": n_pos,
        "out_of_fold_scores": oof_scores,
        "in_sample_before": before,
        "in_sample_after": after,
        "ece_improved": bool(after["ece_equal_frequency_10"] <= before["ece_equal_frequency_10"]),
        "brier_improved": bool(after["brier"] <= before["brier"]),
        "parameters": calibrator.parameters(),
        "reliability_bins_before": reliability_bins(y, raw_p),
        "reliability_bins_after": reliability_bins(y, calibrated),
    }
    return CalibrationResult(calibrator=calibrator, report=report)

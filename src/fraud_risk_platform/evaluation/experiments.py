"""Offline experiments for Phase 5: baseline recipes and explainability.

Baselines reuse the released model's exact recipe (Phase 4 ``train`` helpers and
``training_config``), fitted on ``TRAIN`` (early stopping on ``VAL_MODEL``),
refit on ``TRAIN + VAL_MODEL``, calibrated on ``VAL_CAL`` and thresholded on
``VAL_THRESH``. Nothing here reads ``OOT_TEST`` and nothing is ever saved or
published as a model release.
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
from sklearn.metrics import average_precision_score

from fraud_risk_platform.models.calibration import fit_calibrator
from fraud_risk_platform.models.data import GoldTrainingData
from fraud_risk_platform.models.policy import CostAssumptions, threshold_report
from fraud_risk_platform.models.train import TrainingConfig, _make_lightgbm

AMOUNT_FEATURE = "amount_log1p"


@dataclass
class FittedRecipe:
    """In-memory only. Deliberately has no save/publish path."""

    name: str
    columns: tuple[str, ...]
    estimator: lgb.LGBMClassifier
    calibrator: object
    threshold: float
    fit_report: dict

    def predict_calibrated(self, X_full: np.ndarray, union: tuple[str, ...]) -> np.ndarray:
        idx = [union.index(c) for c in self.columns]
        raw = self.estimator.predict_proba(X_full[:, idx])[:, 1]
        return self.calibrator.predict(raw)


def fit_recipe(
    name: str,
    data: GoldTrainingData,
    columns: tuple[str, ...],
    cfg: TrainingConfig,
    costs: CostAssumptions,
) -> FittedRecipe:
    """Fit one LightGBM recipe using only TRAIN/VAL_* splits (never OOT_TEST)."""
    union = data.features
    idx = [union.index(c) for c in columns]
    amount_idx = union.index(AMOUNT_FEATURE)
    tr, vm = data.splits["TRAIN"], data.splits["VAL_MODEL"]
    vc, vt = data.splits["VAL_CAL"], data.splits["VAL_THRESH"]

    gbm = _make_lightgbm(cfg, cfg.lgbm_max_estimators)
    gbm.fit(
        tr.X[:, idx],
        tr.y,
        eval_X=vm.X[:, idx],
        eval_y=vm.y,
        callbacks=[
            lgb.early_stopping(
                cfg.lgbm_early_stopping_rounds, first_metric_only=True, verbose=False
            )
        ],
    )
    best_iter = int(gbm.best_iteration_ or cfg.lgbm_max_estimators)

    X_fit = np.concatenate([tr.X[:, idx], vm.X[:, idx]], axis=0)
    y_fit = np.concatenate([tr.y, vm.y], axis=0)
    est = _make_lightgbm(cfg, best_iter).fit(X_fit, y_fit)
    del X_fit, y_fit

    raw_cal = est.predict_proba(vc.X[:, idx])[:, 1]
    cal = fit_calibrator(
        raw_cal, vc.y, random_state=cfg.random_state, n_folds=cfg.calibration_folds
    )
    cal_thr = cal.calibrator.predict(est.predict_proba(vt.X[:, idx])[:, 1])
    amounts = np.expm1(vt.X[:, amount_idx].astype(np.float64))
    thr = threshold_report(vt.y, cal_thr, amounts, costs)
    return FittedRecipe(
        name=name,
        columns=tuple(columns),
        estimator=est,
        calibrator=cal.calibrator,
        threshold=float(thr["primary"]["threshold"]),
        fit_report={
            "columns": list(columns),
            "n_features": len(columns),
            "lightgbm_best_iteration": best_iter,
            "fit_splits": ["TRAIN", "VAL_MODEL"],
            "calibration_split": "VAL_CAL",
            "calibration_method": cal.report["selected_method"],
            "threshold_split": "VAL_THRESH",
            "threshold": float(thr["primary"]["threshold"]),
            "val_thresh_expected_cost": thr["primary"]["expected_cost"],
        },
    )


def enriched_sample_indices(y: np.ndarray, max_rows: int, seed: int = 42) -> np.ndarray:
    """All positives + a seeded random subset of negatives (sorted, deterministic)."""
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    n_neg = max(min(len(neg), max_rows - len(pos)), 0)
    chosen = rng.choice(neg, size=n_neg, replace=False) if n_neg else neg[:0]
    return np.sort(np.concatenate([pos, chosen]))


def feature_importance(
    estimator,
    calibrator,
    features: tuple[str, ...],
    X: np.ndarray,
    y: np.ndarray,
    *,
    sample_rows: int = 20000,
    n_repeats: int = 3,
    seed: int = 42,
) -> dict:
    """Gain/split importance, permutation AP drop and TreeSHAP on a deterministic sample."""
    idx = enriched_sample_indices(y, sample_rows, seed)
    Xs, ys = X[idx], y[idx]

    def score(M: np.ndarray) -> float:
        p = calibrator.predict(estimator.predict_proba(M)[:, 1])
        return float(average_precision_score(ys, p))

    base = score(Xs)
    rng = np.random.default_rng(seed)
    perm = {}
    for j, name in enumerate(features):
        drops = []
        for _ in range(n_repeats):
            Xp = Xs.copy()
            Xp[:, j] = Xs[rng.permutation(len(Xs)), j]
            drops.append(base - score(Xp))
        perm[name] = {
            "mean_ap_drop": float(np.mean(drops)),
            "std_ap_drop": float(np.std(drops)),
        }

    out: dict = {
        "model_features": list(features),
        "sample": {
            "design": "all OOT positives + seeded random negatives (positive-enriched)",
            "random_state": seed,
            "rows": int(len(idx)),
            "positives": int(ys.sum()),
            "note": "Enriched sample: AP and mean|SHAP| are not at OOT prevalence.",
        },
        "permutation": {
            "metric": "calibrated-probability average precision drop on the sample",
            "baseline_ap": base,
            "n_repeats": n_repeats,
            "by_feature": perm,
        },
        "caveat": (
            "Diagnostic only (§10.7): importance does not prove causality, fairness "
            "or absence of leakage."
        ),
    }
    if hasattr(estimator, "booster_"):
        booster = estimator.booster_
        gain = booster.feature_importance(importance_type="gain")
        split = booster.feature_importance(importance_type="split")
        out["gain"] = {f: float(g) for f, g in zip(features, gain, strict=True)}
        out["split"] = {f: int(s) for f, s in zip(features, split, strict=True)}
        contrib = estimator.predict(Xs, pred_contrib=True)
        mean_abs = np.abs(contrib[:, : len(features)]).mean(axis=0)
        out["tree_shap_mean_abs"] = {f: float(v) for f, v in zip(features, mean_abs, strict=True)}
        out["tree_shap_space"] = "raw log-odds of the uncalibrated LightGBM score"
    else:
        out["gain"] = out["split"] = out["tree_shap_mean_abs"] = None
        out["note"] = "Gain/split/TreeSHAP are only available for tree estimators."
    return out

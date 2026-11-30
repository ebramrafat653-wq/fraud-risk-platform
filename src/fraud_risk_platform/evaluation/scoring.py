"""Scoring, simulated-policy cost, bootstrap uncertainty and slice analysis (§10.5, §11, §12).

All metric definitions are reused from :mod:`fraud_risk_platform.models.metrics`
and the cost rules from :mod:`fraud_risk_platform.models.policy`; nothing here
fits or tunes a threshold.
"""

from __future__ import annotations

from typing import Final

import numpy as np
from sklearn.metrics import average_precision_score

from fraud_risk_platform.models.metrics import (
    confusion_at_threshold,
    probability_metrics,
    ranking_metrics,
    reliability_bins,
)
from fraud_risk_platform.models.policy import SIMULATION_LABEL, CostAssumptions

CONF_KEYS: Final[tuple[str, ...]] = ("tp", "fp", "tn", "fn")


class AccountingError(RuntimeError):
    """Raised when slice/confusion accounting invariants are violated."""


def policy_cost(
    y: np.ndarray,
    p: np.ndarray,
    amounts: np.ndarray,
    costs: CostAssumptions,
    threshold: float,
    *,
    multiplier: float = 1.0,
) -> dict:
    """Simulated cost of the frozen block-if-``p >= threshold`` rule (same rules as Phase 4)."""
    block = p >= threshold
    fraud = y == 1
    legit = ~fraud
    loss = costs.fraud_loss(amounts)
    block_cost = costs.block_cost(multiplier)

    legit_friction = float(np.sum(block & legit)) * block_cost
    fraud_passed_loss = float(loss[fraud & ~block].sum())
    total = legit_friction + fraud_passed_loss
    approve_all = float(loss[fraud].sum())
    block_all = float(np.sum(legit)) * block_cost
    n = y.size
    return {
        "simulation_label": SIMULATION_LABEL,
        "kind": "assumption_derived",
        "legitimate_block_cost_used": block_cost,
        "expected_cost": total,
        "components": {
            "legitimate_friction_cost": legit_friction,
            "estimated_fraud_loss_passed": fraud_passed_loss,
        },
        "baselines": {"no_model_approve_all": approve_all, "block_all": block_all},
        "net_savings_vs_no_model": approve_all - total,
        "net_savings_vs_block_all": block_all - total,
        "approval_rate": float(1.0 - block.mean()) if n else None,
        "block_rate": float(block.mean()) if n else None,
        "fraud_capture_rate": float((block & fraud).sum() / fraud.sum()) if fraud.any() else None,
        "labelled_fraud_amount": float(amounts[fraud].sum()),
        "fraud_amount_blocked": float(amounts[fraud & block].sum()),
        "fraud_amount_passed": float(amounts[fraud & ~block].sum()),
    }


def bootstrap_average_precision(
    y: np.ndarray,
    scores: dict[str, np.ndarray],
    *,
    reference: str,
    n_boot: int = 200,
    seed: int = 42,
) -> dict:
    """Row-bootstrap 95% intervals for AP and paired AP differences vs ``reference``.

    Rows are resampled independently, so entity/step correlation is ignored;
    the intervals are indicative, not exact.
    """
    rng = np.random.default_rng(seed)
    n = y.size
    aps: dict[str, list[float]] = {k: [] for k in scores}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if yb.sum() == 0:
            continue
        for name, s in scores.items():
            aps[name].append(float(average_precision_score(yb, s[idx])))

    def _ci(vals: list[float]) -> list[float] | None:
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None

    out: dict = {
        "method": "row bootstrap, percentile 95% CI (ignores entity correlation)",
        "n_boot": n_boot,
        "seed": seed,
        "average_precision_ci95": {k: _ci(v) for k, v in aps.items()},
        "paired_difference_vs_reference": {},
    }
    ref = aps.get(reference, [])
    for name, vals in aps.items():
        if name == reference or len(vals) != len(ref):
            continue
        diffs = [a - b for a, b in zip(ref, vals, strict=True)]
        out["paired_difference_vs_reference"][name] = {
            "reference": reference,
            "mean_ap_difference": float(np.mean(diffs)) if diffs else None,
            "ci95": _ci(diffs),
        }
    return out


def score_probabilistic_model(
    y: np.ndarray,
    p: np.ndarray,
    amounts: np.ndarray,
    costs: CostAssumptions,
    threshold: float,
    *,
    train_prevalence: float,
) -> dict:
    """Full metric block for a calibrated-probability model at a frozen threshold."""
    return {
        "ranking": ranking_metrics(y, p),
        "probability": probability_metrics(y, p, reference_prevalence=train_prevalence),
        "reliability_bins": reliability_bins(y, p),
        "operating_point": confusion_at_threshold(y, p, threshold),
        "policy_simulation": policy_cost(y, p, amounts, costs, threshold),
        "cost_sensitivity": {
            str(m): policy_cost(y, p, amounts, costs, threshold, multiplier=m)
            for m in costs.sensitivity_multipliers
        },
    }


def score_binary_rule(
    y: np.ndarray, flag: np.ndarray, amounts: np.ndarray, costs: CostAssumptions
) -> dict:
    """Metrics for a 0/1 rule (e.g. source ``isFlaggedFraud``) with the same definitions."""
    s = flag.astype(np.float64)
    return {
        "ranking": ranking_metrics(y, s),
        "operating_point": confusion_at_threshold(y, s, 0.5),
        "policy_simulation": policy_cost(y, s, amounts, costs, 0.5),
        "note": "Binary rule: probability metrics (Brier/ECE) are not defined for it.",
    }


def _slice_metrics(
    y: np.ndarray,
    p: np.ndarray,
    amounts: np.ndarray,
    costs: CostAssumptions,
    threshold: float,
) -> dict:
    conf = confusion_at_threshold(y, p, threshold)
    rank = ranking_metrics(y, p)
    return {
        "n_rows": int(y.size),
        "n_positive": int(y.sum()),
        "prevalence": rank["prevalence"],
        "average_precision": rank["average_precision"],
        "roc_auc": rank["roc_auc"],
        "confusion": {k: conf[k] for k in CONF_KEYS},
        "precision": conf["precision"],
        "recall": conf["recall"],
        "f1": conf["f1"],
        "alert_rate": conf["alert_rate"],
        "expected_cost": policy_cost(y, p, amounts, costs, threshold)["expected_cost"],
    }


def _check_accounting(dim: str, slices: dict[str, dict], overall: dict, n_total: int) -> None:
    n_sum = sum(s["n_rows"] for s in slices.values())
    if n_sum != n_total:
        raise AccountingError(f"{dim}: slice rows {n_sum} != total {n_total}")
    for key in CONF_KEYS:
        total = sum(s["confusion"][key] for s in slices.values())
        if total != overall[key]:
            raise AccountingError(f"{dim}: slice {key} sum {total} != overall {overall[key]}")


def amount_tiers(amounts: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Descriptive quartile tiers of the evaluated split's own amounts (no fitting)."""
    edges = np.quantile(amounts, [0.25, 0.5, 0.75])
    idx = np.digitize(amounts, edges)
    labels = [f"Q{i + 1}" for i in range(4)]
    return np.array([labels[i] for i in idx]), labels


def step_windows(steps: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Early/late halves of the unique OOT steps."""
    unique = np.unique(steps)
    cut = unique[len(unique) // 2]
    return np.where(steps < cut, "early", "late"), ["early", "late"]


def slice_and_error_analysis(
    y: np.ndarray,
    p: np.ndarray,
    amounts: np.ndarray,
    types: np.ndarray,
    steps: np.ndarray,
    costs: CostAssumptions,
    threshold: float,
) -> dict:
    """Disaggregated metrics + FP/FN breakdown with fail-closed accounting invariants."""
    overall_conf = confusion_at_threshold(y, p, threshold)
    tier_vals, tier_labels = amount_tiers(amounts)
    win_vals, win_labels = step_windows(steps)
    dims = {
        "type": (types, sorted(set(types.tolist()))),
        "amount_tier_quartile_of_oot": (tier_vals, tier_labels),
        "step_window": (win_vals, win_labels),
    }
    out: dict = {
        "frozen_threshold": float(threshold),
        "overall_confusion": {k: overall_conf[k] for k in CONF_KEYS},
        "amount_tier_edges": [float(e) for e in np.quantile(amounts, [0.25, 0.5, 0.75])],
        "step_window_cut": int(np.unique(steps)[len(np.unique(steps)) // 2]),
        "slices": {},
    }
    for dim, (values, labels) in dims.items():
        slices = {}
        for lab in labels:
            m = values == lab
            if m.any():
                slices[str(lab)] = _slice_metrics(y[m], p[m], amounts[m], costs, threshold)
        _check_accounting(dim, slices, overall_conf, y.size)
        out["slices"][dim] = slices

    pred = p >= threshold
    fp_mask, fn_mask = pred & (y == 0), ~pred & (y == 1)
    out["error_breakdown"] = {
        "false_positives": {
            "count": int(fp_mask.sum()),
            "amount_total": float(amounts[fp_mask].sum()),
            "by_type": {t: int((fp_mask & (types == t)).sum()) for t in sorted(set(types))},
        },
        "false_negatives": {
            "count": int(fn_mask.sum()),
            "amount_total": float(amounts[fn_mask].sum()),
            "by_type": {t: int((fn_mask & (types == t)).sum()) for t in sorted(set(types))},
        },
    }
    eb = out["error_breakdown"]
    if eb["false_positives"]["count"] != overall_conf["fp"]:
        raise AccountingError("FP breakdown != confusion matrix")
    if eb["false_negatives"]["count"] != overall_conf["fn"]:
        raise AccountingError("FN breakdown != confusion matrix")
    return out

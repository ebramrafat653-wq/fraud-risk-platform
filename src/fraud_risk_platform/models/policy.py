"""Cost-sensitive threshold selection on ``VAL_THRESH`` (§11.2, §11.3, ADR-0008).

Every cost parameter is an *assumption* loaded from
``configs/policy/cost_assumptions.yaml``; results are an illustrative cost
simulation, not measured business economics.

Policy: block when calibrated ``p >= threshold`` else approve.
``C_approve = fraud_loss(amount)`` for fraud rows, ``C_block`` for legitimate
rows blocked; the threshold minimising the total simulated cost on
``VAL_THRESH`` is chosen.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import yaml

from fraud_risk_platform.models.metrics import confusion_at_threshold

COST_ASSUMPTIONS_PATH: Final[Path] = (
    Path(__file__).resolve().parents[3] / "configs" / "policy" / "cost_assumptions.yaml"
)
SIMULATION_LABEL: Final[str] = "ILLUSTRATIVE_COST_SIMULATION"
_REQUIRED_PARAMS: Final[tuple[str, ...]] = (
    "fraud_loss_fraction",
    "fraud_exposure_cap",
    "fixed_fraud_incident_cost",
    "legitimate_block_cost",
    "legitimate_block_cost_cap",
)


class CostAssumptionError(ValueError):
    """Raised when cost assumptions are missing or invalid."""


@dataclass(frozen=True)
class CostAssumptions:
    fraud_loss_fraction: float
    fraud_exposure_cap: float
    fixed_fraud_incident_cost: float
    legitimate_block_cost: float
    legitimate_block_cost_cap: float
    sensitivity_multipliers: tuple[float, ...] = (1.0,)

    def __post_init__(self) -> None:
        for name in _REQUIRED_PARAMS:
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise CostAssumptionError(f"{name} must be a finite non-negative number")
        if self.legitimate_block_cost > self.legitimate_block_cost_cap:
            raise CostAssumptionError("legitimate_block_cost must not exceed its cap")

    def block_cost(self, multiplier: float = 1.0) -> float:
        return min(self.legitimate_block_cost * multiplier, self.legitimate_block_cost_cap)

    def fraud_loss(self, amounts: np.ndarray) -> np.ndarray:
        """``min(max(amount, 0) * fraction, cap) + fixed`` (§11.2)."""
        capped = np.minimum(
            np.maximum(amounts.astype(np.float64), 0.0) * self.fraud_loss_fraction,
            self.fraud_exposure_cap,
        )
        return capped + self.fixed_fraud_incident_cost


def load_cost_assumptions(path: Path | None = None) -> CostAssumptions:
    cfg_path = Path(path) if path is not None else COST_ASSUMPTIONS_PATH
    with cfg_path.open("r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    params = (doc or {}).get("parameters", {})
    missing = [p for p in _REQUIRED_PARAMS if p not in params]
    if missing:
        raise CostAssumptionError(f"Cost assumptions missing parameters: {missing}")
    mults = (doc.get("sensitivity") or {}).get("legitimate_block_cost_multipliers", [1.0])
    return CostAssumptions(
        **{p: float(params[p]["value"]) for p in _REQUIRED_PARAMS},
        sensitivity_multipliers=tuple(float(m) for m in mults),
    )


def select_threshold(
    y: np.ndarray, p: np.ndarray, amounts: np.ndarray, costs: CostAssumptions, *, multiplier=1.0
) -> dict:
    """Pick the cost-minimising ``p >= threshold`` block rule (ties -> fewer blocks)."""
    if y.size == 0:
        raise ValueError("Cannot select a threshold on an empty split")
    if p.min() < 0.0 or p.max() > 1.0 or not np.isfinite(p).all():
        raise ValueError("Calibrated probabilities must be finite and within [0, 1]")

    block_cost = costs.block_cost(multiplier)
    order = np.argsort(-p, kind="stable")
    p_s, y_s = p[order], y[order]
    fraud_cost_s = np.where(y_s == 1, costs.fraud_loss(amounts[order]), 0.0)
    legit_block_s = np.where(y_s == 0, block_cost, 0.0)

    total_fraud_loss = float(fraud_cost_s.sum())
    cum_block = np.cumsum(legit_block_s)
    cum_fraud_stopped = np.cumsum(fraud_cost_s)
    ends = np.flatnonzero(np.concatenate([p_s[1:] != p_s[:-1], [True]]))
    cost_k = cum_block[ends] + (total_fraud_loss - cum_fraud_stopped[ends])

    all_costs = np.concatenate([[total_fraud_loss], cost_k])  # index 0 = block nothing
    best = int(np.argmin(all_costs))
    blocks_nothing = best == 0
    threshold = math.nextafter(1.0, 2.0) if blocks_nothing else float(p_s[ends[best - 1]])

    return {
        "legitimate_block_cost_used": block_cost,
        "threshold": threshold,
        "blocks_nothing": blocks_nothing,
        "expected_cost": float(all_costs[best]),
        "cost_approve_all": total_fraud_loss,
        "cost_block_all": float(cum_block[-1]),
        "confusion": confusion_at_threshold(y, p, threshold),
    }


def threshold_report(
    y: np.ndarray, p: np.ndarray, amounts: np.ndarray, costs: CostAssumptions
) -> dict:
    """Primary threshold (multiplier 1.0) plus a sensitivity analysis (§11.3)."""
    primary = select_threshold(y, p, amounts, costs)
    sensitivity = {
        str(m): select_threshold(y, p, amounts, costs, multiplier=m)
        for m in costs.sensitivity_multipliers
    }
    return {
        "simulation_label": SIMULATION_LABEL,
        "policy": "BLOCK if calibrated p >= threshold else APPROVE (simple threshold baseline)",
        "selected_on_split": "VAL_THRESH",
        "primary": primary,
        "sensitivity_legitimate_block_cost": sensitivity,
    }

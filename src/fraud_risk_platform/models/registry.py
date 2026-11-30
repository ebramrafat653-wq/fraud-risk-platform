"""Feature-contract loading and validation for Phase 4 (§9.1, ADR-0004, ADR-0010).

The active predictor list is exactly ``approved_baseline_predictors`` followed by
``point_in_time_history_features`` from ``configs/features/feature_registry.yaml``
(order preserved). Diagnostic ``diag_*`` balance features and forbidden
target/rule columns are rejected.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import yaml

FEATURE_REGISTRY_PATH: Final[Path] = (
    Path(__file__).resolve().parents[3] / "configs" / "features" / "feature_registry.yaml"
)
DIAGNOSTIC_PREFIX: Final[str] = "diag_"
REQUIRED_LINEAGE_FEATURE: Final[str] = "amount_log1p"


class FeatureContractError(ValueError):
    """Raised when a predictor list violates the approved feature contract."""


@dataclass(frozen=True)
class FeatureContract:
    """Approved, ordered predictor list plus the exclusion sets it was checked against."""

    registry_version: str
    features: tuple[str, ...]
    forbidden_columns: frozenset[str]
    diagnostic_features: frozenset[str]
    approved_baseline: tuple[str, ...] = ()


def validate_feature_list(
    features: list[str] | tuple[str, ...],
    forbidden_columns: frozenset[str],
    diagnostic_features: frozenset[str] = frozenset(),
) -> tuple[str, ...]:
    """Fail closed if ``features`` contains ``diag_*``, target/rule or duplicate columns."""
    names = tuple(features)
    if not names:
        raise FeatureContractError("Feature list is empty")
    if len(set(names)) != len(names):
        dupes = sorted({n for n in names if names.count(n) > 1})
        raise FeatureContractError(f"Duplicate predictor names: {dupes}")
    lowered_forbidden = {c.lower() for c in forbidden_columns}
    bad_forbidden = sorted(n for n in names if n.lower() in lowered_forbidden)
    if bad_forbidden:
        raise FeatureContractError(f"Forbidden target/rule columns in predictors: {bad_forbidden}")
    bad_diag = sorted(
        n for n in names if n.lower().startswith(DIAGNOSTIC_PREFIX) or n in diagnostic_features
    )
    if bad_diag:
        raise FeatureContractError(
            f"Diagnostic-only balance features rejected from baseline predictors: {bad_diag}"
        )
    return names


def load_feature_contract(path: Path | None = None) -> FeatureContract:
    """Load and validate the active predictor list from the feature registry."""
    reg_path = Path(path) if path is not None else FEATURE_REGISTRY_PATH
    with reg_path.open("r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    if not isinstance(doc, dict):
        raise FeatureContractError(f"Feature registry is not a mapping: {reg_path}")

    forbidden = frozenset(doc.get("forbidden_target_and_rule_columns", []))
    diagnostic = frozenset(e["name"] for e in doc.get("diagnostic_balance_features", []))
    names: list[str] = []
    baseline: list[str] = []
    for section in ("approved_baseline_predictors", "point_in_time_history_features"):
        entries = doc.get(section)
        if not entries:
            raise FeatureContractError(f"Registry section missing or empty: {section}")
        names.extend(str(e["name"]) for e in entries)
        if section == "approved_baseline_predictors":
            baseline.extend(str(e["name"]) for e in entries)

    features = validate_feature_list(names, forbidden, diagnostic)
    return FeatureContract(
        registry_version=str(doc.get("feature_registry_version", "")),
        features=features,
        forbidden_columns=forbidden,
        diagnostic_features=diagnostic,
        approved_baseline=tuple(baseline),
    )

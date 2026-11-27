"""
Quality rule registry — loads rules from `configs/quality/quality_rules.yaml`.

Every rule carries a stable rule_id, one action (ALLOW / WARN / QUARANTINE /
REJECT / DRAFT), rationale, and severity (§7.2).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import yaml

#: Path to the quality rules config, resolved relative to the project root.
QUALITY_RULES_PATH: Final[Path] = (
    Path(__file__).resolve().parents[3] / "configs" / "quality" / "quality_rules.yaml"
)

VALID_ACTIONS: Final[set[str]] = {"ALLOW", "WARN", "QUARANTINE", "REJECT", "DRAFT"}


@dataclass(frozen=True)
class QualityRule:
    """A single data-quality rule."""

    rule_id: str
    action: str
    severity: str
    rationale: str
    applies_to: str

    def __post_init__(self) -> None:
        if self.action not in VALID_ACTIONS:
            raise ValueError(
                f"Invalid action {self.action!r} for rule {self.rule_id!r}. "
                f"Expected one of: {sorted(VALID_ACTIONS)}"
            )


def load_quality_rules(path: Path | None = None) -> list[QualityRule]:
    """Load quality rules from the YAML config file.

    Parameters
    ----------
    path:
        Optional override path to the rules YAML. Defaults to
        `configs/quality/quality_rules.yaml` relative to the project root.

    Returns
    -------
    list[QualityRule]
        Parsed rules, in the order declared in the file.
    """
    rules_path = path if path is not None else QUALITY_RULES_PATH
    with rules_path.open("r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)

    if doc is None:
        return []

    rules: list[QualityRule] = []
    for entry in doc.get("rules", []):
        rules.append(
            QualityRule(
                rule_id=entry["rule_id"],
                action=entry["action"],
                severity=entry["severity"],
                rationale=entry["rationale"],
                applies_to=entry["applies_to"],
            )
        )
    return rules


__all__ = ["QualityRule", "load_quality_rules", "QUALITY_RULES_PATH", "VALID_ACTIONS"]

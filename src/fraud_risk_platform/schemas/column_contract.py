"""
Draft column contract for the PaySim source (schema_version "0.1").

Phase 1A ships a DRAFT contract. Freeze to "1.0" (including the final
DECIMAL(p,s)) only after the Colab source audit completes and the observed
statistics are reviewed. No dataset bytes are embedded here.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

#: Draft schema version. Bump to "1.0" only after the Colab audit.
SCHEMA_VERSION: Final[str] = "0.1"

#: Canonical expected PaySim columns in order (§5.1).
EXPECTED_COLUMNS: Final[list[str]] = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
]

#: Default excluded predictors (§5.1, §9.1, ADR-0004).
DEFAULT_EXCLUDED_PREDICTORS: Final[list[str]] = [
    "isFlaggedFraud",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]


class ColumnContract(BaseModel):
    """Pydantic column contract describing the expected PaySim schema."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["0.1"] = Field(
        default="0.1",
        description="Draft contract version; frozen to 1.0 after the Colab audit.",
    )
    expected_columns: list[str] = Field(
        default=EXPECTED_COLUMNS,
        description="Canonical expected PaySim columns in order (§5.1).",
    )
    default_excluded_predictors: list[str] = Field(
        default=DEFAULT_EXCLUDED_PREDICTORS,
        description="Fields excluded from the default predictive feature set.",
    )
    time_field: str = Field(
        default="step",
        description="Synthetic simulation time index (§5.1, ADR-0002).",
    )
    time_semantics: Literal["SYNTHETIC_STEP"] = Field(
        default="SYNTHETIC_STEP",
        description="`step` is synthetic, not a measured UTC timestamp.",
    )
    label_field: str = Field(
        default="isFraud",
        description="Outcome label (§5.1).",
    )
    label_provenance: str = Field(
        default="SIMULATOR_GROUND_TRUTH",
        description="Label provenance (§5.1, §9.1).",
    )
    label_available_at: Literal["UNKNOWN"] = Field(
        default="UNKNOWN",
        description="Label availability may be unknown for synthetic data.",
    )

    def is_excluded_predictor(self, column_name: str) -> bool:
        """Return True if `column_name` is excluded from the default feature set."""
        return column_name in self.default_excluded_predictors

    def as_dict(self) -> dict:
        """Return the contract as a plain dict suitable for JSON serialization."""
        return {
            "schema_version": self.schema_version,
            "expected_columns": self.expected_columns,
            "default_excluded_predictors": self.default_excluded_predictors,
            "time_field": self.time_field,
            "time_semantics": self.time_semantics,
            "label_field": self.label_field,
            "label_provenance": self.label_provenance,
            "label_available_at": self.label_available_at,
        }


#: Singleton draft contract instance.
DRAFT_CONTRACT: Final[ColumnContract] = ColumnContract()


def decimal_from_string(value: str) -> Decimal:
    """Parse a raw string into an exact `Decimal`, preserving trailing zeros.

    Never convert financial amounts to binary float before exact-decimal
    validation (§6 of Phase 1A task).
    """
    return Decimal(value.strip())

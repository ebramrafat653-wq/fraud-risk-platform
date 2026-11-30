"""Strict Pydantic v2 request and response schemas for the scoring API (§13.2).

``ScoreRequest`` accepts *only* the exact 28 active features defined in
``configs/features/feature_registry.yaml``. ``ConfigDict(extra="forbid",
allow_inf_nan=False)`` ensures that any request containing ``diag_*`` balance
artifacts, target/rule fields (``isFraud``, ``label_value``, ``isFlaggedFraud``),
unknown keys, or non-finite floats (NaN/Inf) is rejected with HTTP 422.
"""

from __future__ import annotations

import math
from typing import Final, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

NULLABLE_HISTORY_FEATURES: Final[frozenset[str]] = frozenset(
    {
        "orig_tx_mean_amount_1h",
        "orig_tx_mean_amount_24h",
        "orig_tx_mean_amount_168h",
        "amount_to_orig_mean_24h_ratio",
        "dest_tx_mean_amount_1h",
        "dest_tx_mean_amount_24h",
        "dest_tx_mean_amount_168h",
        "amount_to_dest_mean_24h_ratio",
    }
)


class ScoreRequest(BaseModel):
    """Single-transaction feature payload matching the 28-feature contract."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    # 8 approved stateless request-time baseline predictors
    amount_log1p: float = Field(..., ge=0.0)
    is_amount_zero: float = Field(..., ge=0.0, le=1.0)
    is_type_cash_in: float = Field(..., ge=0.0, le=1.0)
    is_type_cash_out: float = Field(..., ge=0.0, le=1.0)
    is_type_debit: float = Field(..., ge=0.0, le=1.0)
    is_type_payment: float = Field(..., ge=0.0, le=1.0)
    is_type_transfer: float = Field(..., ge=0.0, le=1.0)
    is_dest_merchant: float = Field(..., ge=0.0, le=1.0)

    # 10 origin point-in-time history features (nullable means/ratio for cold-start)
    orig_tx_count_1h: float = Field(..., ge=0.0)
    orig_tx_sum_amount_1h: float = Field(..., ge=0.0)
    orig_tx_mean_amount_1h: float | None = Field(default=None, ge=0.0)
    orig_tx_count_24h: float = Field(..., ge=0.0)
    orig_tx_sum_amount_24h: float = Field(..., ge=0.0)
    orig_tx_mean_amount_24h: float | None = Field(default=None, ge=0.0)
    orig_tx_count_168h: float = Field(..., ge=0.0)
    orig_tx_sum_amount_168h: float = Field(..., ge=0.0)
    orig_tx_mean_amount_168h: float | None = Field(default=None, ge=0.0)
    amount_to_orig_mean_24h_ratio: float | None = Field(default=None, ge=0.0)

    # 10 destination point-in-time history features (nullable means/ratio for cold-start)
    dest_tx_count_1h: float = Field(..., ge=0.0)
    dest_tx_sum_amount_1h: float = Field(..., ge=0.0)
    dest_tx_mean_amount_1h: float | None = Field(default=None, ge=0.0)
    dest_tx_count_24h: float = Field(..., ge=0.0)
    dest_tx_sum_amount_24h: float = Field(..., ge=0.0)
    dest_tx_mean_amount_24h: float | None = Field(default=None, ge=0.0)
    dest_tx_count_168h: float = Field(..., ge=0.0)
    dest_tx_sum_amount_168h: float = Field(..., ge=0.0)
    dest_tx_mean_amount_168h: float | None = Field(default=None, ge=0.0)
    amount_to_dest_mean_24h_ratio: float | None = Field(default=None, ge=0.0)

    def to_feature_list(self, feature_order: tuple[str, ...]) -> list[float]:
        """Convert to an ordered list of floats, mapping ``None`` to ``NaN``."""
        values: list[float] = []
        for name in feature_order:
            val = getattr(self, name)
            values.append(math.nan if val is None else float(val))
        return values


def requests_to_matrix(requests: list[ScoreRequest], feature_order: tuple[str, ...]) -> np.ndarray:
    """Convert one or more validated requests into a ``(N, 28)`` ``float32`` matrix."""
    rows = [req.to_feature_list(feature_order) for req in requests]
    return np.asarray(rows, dtype=np.float32)


class BatchScoreRequest(BaseModel):
    """Batch scoring request payload."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    records: list[ScoreRequest] = Field(..., min_length=1, max_length=10_000)


class HealthResponse(BaseModel):
    """Service health and active model release metadata (§13.1, §13.3)."""

    status: Literal["ok"]
    release_id: str
    manifest_sha256: str
    selected_model: str
    feature_count: int
    frozen_threshold: float
    feature_schema_version: str
    calibration_status: Literal["VERIFIED", "UNVERIFIED"]


class ScoreResponse(BaseModel):
    """Single-transaction fraud score and policy decision (§13.2)."""

    request_id: str
    raw_score: float
    calibrated_probability: float
    calibration_status: Literal["VERIFIED", "UNVERIFIED"]
    decision: Literal["BLOCK", "APPROVE"]
    release_id: str
    threshold_used: float
    feature_schema_version: str
    latency_ms: float


class BatchScoreResponse(BaseModel):
    """Batch scoring response payload."""

    request_id: str
    release_id: str
    threshold_used: float
    count: int
    results: list[ScoreResponse]
    latency_ms: float

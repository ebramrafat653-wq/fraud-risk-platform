"""Real-time fraud scoring API service (Phase 6, DOC-ARCH-000 §13)."""

from fraud_risk_platform.serving.app import create_app
from fraud_risk_platform.serving.schemas import (
    BatchScoreRequest,
    BatchScoreResponse,
    HealthResponse,
    ScoreRequest,
    ScoreResponse,
)

__all__ = [
    "BatchScoreRequest",
    "BatchScoreResponse",
    "HealthResponse",
    "ScoreRequest",
    "ScoreResponse",
    "create_app",
]

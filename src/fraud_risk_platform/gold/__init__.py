"""Gold layer — analytical products and point-in-time feature engineering (§7.3, §9)."""

from .features import (
    APPROVED_BASELINE_PREDICTORS,
    DEDUP_RULE_NAME,
    DIAGNOSTIC_BALANCE_FEATURES,
    FORBIDDEN_TARGET_AND_RULE_COLUMNS,
    GOLD_SCHEMA_VERSION,
    POINT_IN_TIME_HISTORY_FEATURES,
    SUPPORTED_SILVER_SCHEMA_MAJOR,
    GoldFeatureResult,
    build_gold_features,
)

__all__ = [
    "APPROVED_BASELINE_PREDICTORS",
    "DEDUP_RULE_NAME",
    "DIAGNOSTIC_BALANCE_FEATURES",
    "FORBIDDEN_TARGET_AND_RULE_COLUMNS",
    "GOLD_SCHEMA_VERSION",
    "POINT_IN_TIME_HISTORY_FEATURES",
    "SUPPORTED_SILVER_SCHEMA_MAJOR",
    "GoldFeatureResult",
    "build_gold_features",
]

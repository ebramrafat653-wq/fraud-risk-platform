"""Silver layer — typed, normalized, quality-controlled records (§7.2)."""

from .identity import PROJECT_NAMESPACE, make_platform_event_id, make_source_record_id
from .processor import (
    EXIT_BLOCKED,
    EXIT_COMPLETED,
    EXIT_INTERNAL_ERROR,
    EXIT_REJECT,
    SILVER_SCHEMA_VERSION,
    STATUS_COMPLETED,
    STATUS_REJECT,
    SilverResult,
    process_silver,
)

__all__ = [
    "EXIT_BLOCKED",
    "EXIT_COMPLETED",
    "EXIT_INTERNAL_ERROR",
    "EXIT_REJECT",
    "PROJECT_NAMESPACE",
    "SILVER_SCHEMA_VERSION",
    "STATUS_COMPLETED",
    "STATUS_REJECT",
    "SilverResult",
    "make_platform_event_id",
    "make_source_record_id",
    "process_silver",
]

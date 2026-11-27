"""Bronze layer — immutable source snapshot (§7.1)."""

from .snapshot import SourceSnapshot, capture_snapshot, compute_sha256

__all__ = ["SourceSnapshot", "capture_snapshot", "compute_sha256"]

"""Storage layer — publication protocol and root-relative path helpers (§8)."""

from .publication import (
    POINTER_SCHEMA_VERSION,
    ArtifactRecord,
    PointerRecord,
    PointerValidationError,
    PublicationResult,
    load_current_pointer,
    publish_run,
    sha256_file,
    validate_pointer,
    verify_artifacts,
)

__all__ = [
    "ArtifactRecord",
    "POINTER_SCHEMA_VERSION",
    "PointerRecord",
    "PointerValidationError",
    "PublicationResult",
    "load_current_pointer",
    "publish_run",
    "sha256_file",
    "validate_pointer",
    "verify_artifacts",
]

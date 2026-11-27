"""Record identity for Silver records (§6.3).

Default source locator for a file snapshot::

    source_record_id = <source_file_sha256>:<parsed_record_ordinal>

Platform identifier::

    platform_event_id = UUIDv5(<project_namespace>, <source_system>:<source_record_id>)
"""

from __future__ import annotations

import uuid
from typing import Final

#: Fixed project namespace for UUIDv5 derivation of ``platform_event_id``.
PROJECT_NAMESPACE: Final[uuid.UUID] = uuid.UUID("6a7b8c9d-0e1f-2a3b-4c5d-6e7f8a9b0c1d")


def make_source_record_id(*, source_file_sha256: str, parsed_record_ordinal: int) -> str:
    """Return ``source_record_id = <source_file_sha256>:<parsed_record_ordinal>`` (§6.3)."""
    return f"{source_file_sha256}:{parsed_record_ordinal}"


def make_platform_event_id(*, source_system: str, source_record_id: str) -> str:
    """Return ``platform_event_id = UUIDv5(namespace, <source_system>:<source_record_id>)``."""
    return str(uuid.uuid5(PROJECT_NAMESPACE, f"{source_system}:{source_record_id}"))

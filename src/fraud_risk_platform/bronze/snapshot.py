"""Bronze source snapshot capture (§7.1, §8.2, §8.4).

The Bronze layer stores an immutable, byte-identical copy of the approved
source file together with its hash, size, retrieval metadata, parser
configuration, and source-registry id. No business transformations happen
here; the snapshot is the reproducible input for Silver (§7.2).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import sys
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

BRONZE_SCHEMA_VERSION: Final[str] = "1.0"
EXIT_COMPLETED: Final[int] = 0
EXIT_INTERNAL_ERROR: Final[int] = 1
EXIT_REJECT: Final[int] = 2


@dataclass(frozen=True)
class SourceSnapshot:
    """An immutable Bronze source snapshot."""

    source_id: str
    source_file_path: str  # root-relative POSIX path to the immutable copy under data_root
    source_file_name: str
    sha256: str
    byte_size: int
    retrieval_metadata: dict
    parser_config: dict
    source_registry_id: str | None
    bronze_path: str  # root-relative POSIX path to the immutable copy
    captured_at_utc: str
    schema_version: str = BRONZE_SCHEMA_VERSION


def compute_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 hex digest of ``path`` using a fresh file open."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk_size), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _write_json_atomic(target: Path, payload: dict) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        os.replace(tmp_name, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def capture_snapshot(
    *,
    source_path: Path,
    source_id: str,
    data_root: Path,
    source_registry_id: str | None = None,
    parser_config: dict | None = None,
    expected_sha256: str | None = None,
) -> SourceSnapshot:
    """Copy the approved source file into an immutable Bronze snapshot.

    The snapshot is written to
    ``bronze/source=<source_id>/snapshots/<sha256>/<filename>`` relative to
    ``data_root`` (§8.2), verified with a fresh read-back open (size + SHA-256,
    §8.4 step 4), and accompanied by ``snapshot_metadata.json``.
    """
    parser_config = dict(parser_config or {})
    source_path = Path(source_path)
    data_root = Path(data_root)

    if not source_path.is_file():
        raise FileNotFoundError(f"Source file not found: {source_path}")

    sha256 = compute_sha256(source_path)
    byte_size = source_path.stat().st_size

    if expected_sha256 is not None and sha256.lower() != expected_sha256.lower():
        raise ValueError(
            f"Source SHA-256 mismatch for {source_path.name}: "
            f"expected {expected_sha256}, got {sha256}"
        )

    snap_dir = data_root / "bronze" / f"source={source_id}" / "snapshots" / sha256
    snap_dir.mkdir(parents=True, exist_ok=True)
    dest = snap_dir / source_path.name
    if not dest.exists():
        shutil.copy2(source_path, dest)

    # Fresh read-back verification (§8.4 step 4 — required for Drive FUSE safety).
    actual_size = dest.stat().st_size
    if actual_size != byte_size:
        raise RuntimeError(
            f"Bronze read-back size mismatch for {dest}: expected {byte_size}, got {actual_size}"
        )
    readback_sha256 = compute_sha256(dest)
    if readback_sha256 != sha256:
        raise RuntimeError(
            f"Bronze read-back SHA-256 mismatch for {dest}: "
            f"expected {sha256}, got {readback_sha256}"
        )

    bronze_path = dest.relative_to(data_root).as_posix()
    captured_at_utc = datetime.now(UTC).isoformat()

    snapshot = SourceSnapshot(
        source_id=source_id,
        source_file_path=bronze_path,
        source_file_name=source_path.name,
        sha256=sha256,
        byte_size=byte_size,
        retrieval_metadata={
            "retrieved_at_utc": captured_at_utc,
            "storage_location": "FRP_DATA_ROOT",
            "readback_verified": True,
        },
        parser_config=parser_config,
        source_registry_id=source_registry_id,
        bronze_path=bronze_path,
        captured_at_utc=captured_at_utc,
    )

    meta_path = snap_dir / "snapshot_metadata.json"
    if not meta_path.exists():
        _write_json_atomic(meta_path, asdict(snapshot))

    return snapshot


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for Bronze source snapshot capture."""
    parser = argparse.ArgumentParser(description="Capture an immutable Bronze source snapshot")
    parser.add_argument("--input", required=True, help="Path to the raw approved source file")
    parser.add_argument("--source-id", default="paysim", help="Source identifier (default: paysim)")
    parser.add_argument(
        "--data-root",
        default=os.environ.get("FRP_DATA_ROOT"),
        help="Persistent data root (defaults to FRP_DATA_ROOT env var)",
    )
    parser.add_argument(
        "--expected-sha256",
        default=None,
        help="Optional expected SHA-256 digest; fails closed on mismatch",
    )
    parser.add_argument(
        "--source-registry-id",
        default="paysim",
        help="Source registry identifier (default: paysim)",
    )
    args = parser.parse_args(argv)

    if not args.data_root:
        print("ERROR: --data-root or FRP_DATA_ROOT must be set.", file=sys.stderr)
        return EXIT_INTERNAL_ERROR

    try:
        snapshot = capture_snapshot(
            source_path=Path(args.input),
            source_id=args.source_id,
            data_root=Path(args.data_root),
            source_registry_id=args.source_registry_id,
            expected_sha256=args.expected_sha256,
        )
    except ValueError as exc:
        print(f"REJECT: {exc}", file=sys.stderr)
        return EXIT_REJECT
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_INTERNAL_ERROR

    print(json.dumps(asdict(snapshot), indent=2))
    return EXIT_COMPLETED


if __name__ == "__main__":
    sys.exit(main())

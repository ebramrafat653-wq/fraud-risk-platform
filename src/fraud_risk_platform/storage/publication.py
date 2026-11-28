"""Publication protocol for immutable data-layer runs (§8.2–§8.4).

Implements the shared best-effort logical publication protocol used by Silver
and Gold:

1. Stage validated outputs on session disk under a unique ``run_id``.
2. Copy to a new immutable, run-ID-specific path under the persistent root.
3. Read back the committed files with a fresh open/stat and verify byte sizes
   and SHA-256 hashes.
4. Write the immutable manifest only after output verification; read back and
   verify the manifest and its referenced paths/hashes.
5. Update ``<layer>/current.json`` only after the target run is complete and
   verified; then read it back and validate the pointer, target ID, manifest
   hash and referenced artifact hashes.

Readers resolve *only* the pointer via :func:`load_current_pointer` /
:func:`validate_pointer`; they never infer the latest run from a directory
listing, and they fail closed on any invalid or missing target.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import tempfile
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

POINTER_SCHEMA_VERSION: Final[str] = "1.0"
_REQUIRED_POINTER_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "target_run_id",
        "manifest_path",
        "manifest_sha256",
        "pointer_schema_version",
        "promotion_timestamp",
    }
)


class PointerValidationError(RuntimeError):
    """Raised when a ``current.json`` pointer, manifest, or artifact fails validation."""


@dataclass
class ArtifactRecord:
    """A single committed output artifact with root-relative path, size, hash."""

    root: str
    root_relative_path: str
    byte_size: int
    sha256: str
    row_count: int | None = None


@dataclass
class PointerRecord:
    """A ``current.json`` pointer payload (§8.3, §8.4)."""

    target_run_id: str
    manifest_path: str
    manifest_sha256: str
    pointer_schema_version: str = POINTER_SCHEMA_VERSION
    promotion_timestamp: str = ""

    def to_dict(self) -> dict:
        return {
            "target_run_id": self.target_run_id,
            "manifest_path": self.manifest_path,
            "manifest_sha256": self.manifest_sha256,
            "pointer_schema_version": self.pointer_schema_version,
            "promotion_timestamp": self.promotion_timestamp or _utc_now(),
        }


@dataclass
class PublicationResult:
    """Outcome of publishing one run."""

    run_id: str
    run_dir: str
    manifest_path: str
    manifest_sha256: str
    artifacts: list[ArtifactRecord] = field(default_factory=list)
    pointer_written: bool = False
    pointer_validated: bool = False
    error: str | None = None


def _normalize_layer_paths(product_subdir: str) -> tuple[str, str]:
    """Return ``(layer_base, runs_base)`` for canonical §8.2 layout.

    Examples
    --------
    - ``"silver"`` -> ``("silver", "silver/runs")``
    - ``"silver/runs"`` -> ``("silver", "silver/runs")``
    - ``"gold"`` -> ``("gold", "gold/runs")``
    - ``"runs"`` -> ``("", "runs")``
    - ``"releases"`` -> ``("", "releases")`` (model releases, §8.2: pointer at root)
    """
    cleaned = product_subdir.strip("/").replace("\\", "/")
    if cleaned == "runs":
        return "", "runs"
    if cleaned == "releases":
        return "", "releases"
    if cleaned.endswith("/runs"):
        return cleaned[:-5], cleaned
    return cleaned, f"{cleaned}/runs"


def _is_safe_root_relative(rel_path: str) -> bool:
    """Return True iff ``rel_path`` is a safe root-relative POSIX-style path (§8.2)."""
    if not rel_path or rel_path.startswith("/") or rel_path.startswith("\\"):
        return False
    if ":" in rel_path:
        return False
    parts = Path(rel_path.replace("\\", "/")).parts
    return ".." not in parts


def _read_json_fresh(path: Path) -> dict:
    """Read and parse JSON using a fresh file open (never a cached handle)."""
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _write_json_atomic(target: Path, payload: dict) -> None:
    """Write JSON to ``target`` via a temp file then os.replace (§8.4 step 6)."""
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


def verify_artifacts(artifacts: list[ArtifactRecord], root_map: dict[str, Path]) -> list[str]:
    """Re-read each committed artifact with a fresh open and verify size + SHA-256.

    Returns a list of human-readable error messages (empty on success).
    """
    errors: list[str] = []
    for art in artifacts:
        if not _is_safe_root_relative(art.root_relative_path):
            errors.append(f"Unsafe artifact path (must be root-relative): {art.root_relative_path}")
            continue
        root = root_map.get(art.root)
        if root is None:
            errors.append(f"Unknown root {art.root!r} for artifact {art.root_relative_path}")
            continue
        path = root / art.root_relative_path
        if not path.is_file():
            errors.append(f"Artifact missing: {art.root_relative_path}")
            continue
        stat = path.stat()
        if stat.st_size != art.byte_size:
            errors.append(
                f"Size mismatch for {art.root_relative_path}: "
                f"expected {art.byte_size}, got {stat.st_size}"
            )
        actual_hash = sha256_file(path)
        if actual_hash != art.sha256:
            errors.append(
                f"SHA-256 mismatch for {art.root_relative_path}: "
                f"expected {art.sha256}, got {actual_hash}"
            )
    return errors


def validate_pointer(
    pointer_path: Path,
    root_map: dict[str, Path],
    *,
    expected_root: str | None = None,
    supported_pointer_schemas: frozenset[str] = frozenset({POINTER_SCHEMA_VERSION}),
) -> tuple[PointerRecord, dict]:
    """Validate a ``current.json`` pointer fail-closed (§8.4).

    Verifies:
    1. ``pointer_path`` exists and parses as a JSON object with all required fields.
    2. ``pointer_schema_version`` is in ``supported_pointer_schemas``.
    3. ``manifest_path`` is root-relative and points to an existing manifest file.
    4. Fresh read-back SHA-256 of the manifest matches ``manifest_sha256``.
    5. Manifest ``run_id`` matches ``target_run_id``.
    6. Every referenced artifact exists and matches its recorded byte size and SHA-256.

    Raises :class:`PointerValidationError` on any violation.
    """
    pointer_path = Path(pointer_path)
    if not pointer_path.is_file():
        raise PointerValidationError(f"Pointer file missing: {pointer_path}")

    try:
        raw_pointer = _read_json_fresh(pointer_path)
    except Exception as exc:
        raise PointerValidationError(f"Failed to read/parse pointer {pointer_path}: {exc}") from exc

    if not isinstance(raw_pointer, dict):
        raise PointerValidationError(f"Pointer payload must be a JSON object: {pointer_path}")

    missing_fields = sorted(_REQUIRED_POINTER_FIELDS - set(raw_pointer.keys()))
    if missing_fields:
        raise PointerValidationError(
            f"Pointer missing required fields {missing_fields}: {pointer_path}"
        )

    schema_ver = raw_pointer.get("pointer_schema_version")
    if schema_ver not in supported_pointer_schemas:
        raise PointerValidationError(
            f"Unsupported pointer_schema_version {schema_ver!r}; "
            f"supported: {sorted(supported_pointer_schemas)}"
        )

    target_run_id = raw_pointer.get("target_run_id")
    manifest_rel = raw_pointer.get("manifest_path")
    expected_manifest_sha = raw_pointer.get("manifest_sha256")
    if not isinstance(target_run_id, str) or not target_run_id.strip():
        raise PointerValidationError("Pointer target_run_id must be a non-empty string")
    if not isinstance(manifest_rel, str) or not _is_safe_root_relative(manifest_rel):
        raise PointerValidationError(
            f"Pointer manifest_path must be a safe root-relative path: {manifest_rel!r}"
        )
    if not isinstance(expected_manifest_sha, str) or not expected_manifest_sha.strip():
        raise PointerValidationError("Pointer manifest_sha256 must be a non-empty string")

    if expected_root is not None:
        base_root = root_map.get(expected_root)
        if base_root is None:
            raise PointerValidationError(f"Expected root {expected_root!r} not in root_map")
    elif len(root_map) == 1:
        base_root = next(iter(root_map.values()))
    else:
        raise PointerValidationError(
            "expected_root must be specified when root_map has multiple entries"
        )

    manifest_file = base_root / manifest_rel
    if not manifest_file.is_file():
        raise PointerValidationError(f"Manifest file missing: {manifest_rel}")

    actual_manifest_sha = sha256_file(manifest_file)
    if actual_manifest_sha != expected_manifest_sha:
        raise PointerValidationError(
            f"Manifest SHA-256 mismatch for {manifest_rel}: "
            f"pointer expects {expected_manifest_sha}, got {actual_manifest_sha}"
        )

    try:
        manifest = _read_json_fresh(manifest_file)
    except Exception as exc:
        raise PointerValidationError(
            f"Failed to read/parse manifest {manifest_rel}: {exc}"
        ) from exc

    if not isinstance(manifest, dict):
        raise PointerValidationError(f"Manifest payload must be a JSON object: {manifest_rel}")

    if manifest.get("run_id") != target_run_id:
        raise PointerValidationError(
            f"Manifest run_id mismatch: pointer expects {target_run_id!r}, "
            f"manifest has {manifest.get('run_id')!r}"
        )

    raw_artifacts = manifest.get("artifacts")
    if not isinstance(raw_artifacts, list) or len(raw_artifacts) == 0:
        raise PointerValidationError(f"Manifest has no artifacts list: {manifest_rel}")

    artifact_records: list[ArtifactRecord] = []
    for entry in raw_artifacts:
        if not isinstance(entry, dict):
            raise PointerValidationError(f"Invalid artifact entry in manifest: {entry!r}")
        try:
            artifact_records.append(
                ArtifactRecord(
                    root=str(entry["root"]),
                    root_relative_path=str(entry["root_relative_path"]),
                    byte_size=int(entry["byte_size"]),
                    sha256=str(entry["sha256"]),
                    row_count=entry.get("row_count"),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise PointerValidationError(
                f"Malformed artifact record in manifest {manifest_rel}: {exc}"
            ) from exc

    artifact_errors = verify_artifacts(artifact_records, root_map)
    if artifact_errors:
        raise PointerValidationError(
            "Referenced artifact verification failed: " + "; ".join(artifact_errors)
        )

    pointer = PointerRecord(
        target_run_id=target_run_id,
        manifest_path=manifest_rel,
        manifest_sha256=expected_manifest_sha,
        pointer_schema_version=str(schema_ver),
        promotion_timestamp=str(raw_pointer.get("promotion_timestamp", "")),
    )
    return pointer, manifest


def load_current_pointer(
    root_path: Path,
    product_subdir: str = "silver",
    *,
    root_name: str = "FRP_DATA_ROOT",
    supported_pointer_schemas: frozenset[str] = frozenset({POINTER_SCHEMA_VERSION}),
) -> tuple[PointerRecord, dict]:
    """Load and validate ``<root_path>/<layer>/current.json`` fail-closed (§8.2, §8.4)."""
    root_path = Path(root_path)
    layer_base, _ = _normalize_layer_paths(product_subdir)
    pointer_path = (
        root_path / layer_base / "current.json" if layer_base else root_path / "current.json"
    )
    return validate_pointer(
        pointer_path,
        {root_name: root_path},
        expected_root=root_name,
        supported_pointer_schemas=supported_pointer_schemas,
    )


def publish_run(
    *,
    run_id: str,
    root: str,
    root_path: Path,
    staging_dir: Path,
    artifacts: list[ArtifactRecord],
    manifest_extra: dict | None = None,
    product_subdir: str = "silver",
) -> PublicationResult:
    """Publish a staged run to an immutable path and advance ``<layer>/current.json`` (§8.4)."""
    root_path = Path(root_path)
    staging_dir = Path(staging_dir)
    run_id = run_id or str(uuid.uuid4())

    layer_base, runs_base = _normalize_layer_paths(product_subdir)
    run_dir_rel = f"{runs_base}/{run_id}"
    manifest_rel = f"{run_dir_rel}/manifest.json"

    result = PublicationResult(
        run_id=run_id,
        run_dir=run_dir_rel,
        manifest_path=manifest_rel,
        manifest_sha256="",
    )

    commit_dir = root_path / run_dir_rel
    if commit_dir.exists():
        result.error = f"Run directory already exists: {run_dir_rel}"
        return result

    committed_artifacts: list[ArtifactRecord] = []
    try:
        commit_dir.mkdir(parents=True, exist_ok=True)
        for art in artifacts:
            src = staging_dir / art.root_relative_path
            dst = commit_dir / Path(art.root_relative_path).name
            if not src.is_file():
                result.error = f"Staging artifact missing: {src}"
                return result
            shutil.copy2(src, dst)
            stat = dst.stat()
            committed_rel = (Path(run_dir_rel) / dst.name).as_posix()
            committed_artifacts.append(
                ArtifactRecord(
                    root=art.root,
                    root_relative_path=committed_rel,
                    byte_size=stat.st_size,
                    sha256=sha256_file(dst),
                    row_count=art.row_count,
                )
            )
    except Exception as exc:
        result.error = f"Failed to copy outputs to committed path: {exc}"
        return result

    result.artifacts = committed_artifacts
    root_map = {root: root_path}
    verify_errors = verify_artifacts(committed_artifacts, root_map)
    if verify_errors:
        result.error = "Read-back verification failed: " + "; ".join(verify_errors)
        return result

    manifest: dict = {
        "run_id": run_id,
        "root": root,
        "run_dir": run_dir_rel,
        "artifacts": [
            {
                "root": a.root,
                "root_relative_path": a.root_relative_path,
                "byte_size": a.byte_size,
                "sha256": a.sha256,
                "row_count": a.row_count,
            }
            for a in committed_artifacts
        ],
        "manifest_schema_version": POINTER_SCHEMA_VERSION,
        "published_at_utc": _utc_now(),
    }
    if manifest_extra:
        manifest.update(manifest_extra)

    manifest_path = commit_dir / "manifest.json"
    try:
        _write_json_atomic(manifest_path, manifest)
        result.manifest_sha256 = sha256_file(manifest_path)
        post_errors = verify_artifacts(committed_artifacts, root_map)
        if post_errors:
            result.error = "Post-manifest artifact verification failed: " + "; ".join(post_errors)
            return result
    except Exception as exc:
        result.error = f"Failed to write/verify manifest: {exc}"
        return result

    pointer_path = (
        root_path / layer_base / "current.json" if layer_base else root_path / "current.json"
    )
    pointer = PointerRecord(
        target_run_id=run_id,
        manifest_path=manifest_rel,
        manifest_sha256=result.manifest_sha256,
    )
    try:
        _write_json_atomic(pointer_path, pointer.to_dict())
        result.pointer_written = True
    except Exception as exc:
        result.error = f"Failed to write pointer: {exc}"
        return result

    try:
        validated_pointer, _ = validate_pointer(
            pointer_path,
            root_map,
            expected_root=root,
        )
        if validated_pointer.target_run_id != run_id:
            result.error = "Pointer read-back target_run_id mismatch"
            return result
        result.pointer_validated = True
    except PointerValidationError as exc:
        result.error = f"Pointer read-back validation failed: {exc}"
        return result

    return result


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 hex digest of ``path`` using a fresh file open."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk_size), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()

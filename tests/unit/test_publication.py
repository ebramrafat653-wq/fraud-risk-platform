"""Unit and failure-injection tests for storage/publication.py (§8.2–§8.4)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fraud_risk_platform.storage.publication import (
    POINTER_SCHEMA_VERSION,
    ArtifactRecord,
    PointerValidationError,
    load_current_pointer,
    publish_run,
    sha256_file,
    validate_pointer,
)


def _stage_file(staging_dir: Path, name: str, content: bytes) -> ArtifactRecord:
    staging_dir.mkdir(parents=True, exist_ok=True)
    path = staging_dir / name
    path.write_bytes(content)
    return ArtifactRecord(
        root="FRP_DATA_ROOT",
        root_relative_path=name,
        byte_size=len(content),
        sha256=sha256_file(path),
        row_count=1,
    )


def test_publish_and_load_current_pointer_silver_layout(tmp_path: Path) -> None:
    """Published runs live under silver/runs/<run_id> and advance silver/current.json (§8.2)."""
    data_root = tmp_path / "data"
    staging_dir = tmp_path / "staging" / "run_001"
    art = _stage_file(staging_dir, "accepted.parquet", b"parquet-bytes-v1")

    res = publish_run(
        run_id="run_001",
        root="FRP_DATA_ROOT",
        root_path=data_root,
        staging_dir=staging_dir,
        artifacts=[art],
        manifest_extra={"schema_version": "1.0", "layer": "silver"},
        product_subdir="silver",
    )

    assert res.error is None
    assert res.pointer_written is True
    assert res.pointer_validated is True
    assert (data_root / "silver" / "current.json").is_file()
    assert not (data_root / "silver" / "runs" / "current.json").exists()
    assert (data_root / "silver" / "runs" / "run_001" / "manifest.json").is_file()

    pointer, manifest = load_current_pointer(data_root, product_subdir="silver")
    assert pointer.target_run_id == "run_001"
    assert pointer.pointer_schema_version == POINTER_SCHEMA_VERSION
    assert pointer.manifest_path == "silver/runs/run_001/manifest.json"
    assert manifest["run_id"] == "run_001"
    assert manifest["schema_version"] == "1.0"


def test_load_current_pointer_missing_fails_closed(tmp_path: Path) -> None:
    """Missing silver/current.json raises PointerValidationError."""
    with pytest.raises(PointerValidationError, match="Pointer file missing"):
        load_current_pointer(tmp_path / "data", product_subdir="silver")


def test_validate_pointer_corrupt_json_fails_closed(tmp_path: Path) -> None:
    """Corrupt JSON in current.json raises PointerValidationError."""
    data_root = tmp_path / "data"
    ptr = data_root / "silver" / "current.json"
    ptr.parent.mkdir(parents=True, exist_ok=True)
    ptr.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(PointerValidationError, match="Failed to read/parse pointer"):
        load_current_pointer(data_root, product_subdir="silver")


def test_validate_pointer_unsupported_schema_version_fails_closed(tmp_path: Path) -> None:
    """Unsupported pointer_schema_version fails closed."""
    data_root = tmp_path / "data"
    staging = tmp_path / "staging"
    art = _stage_file(staging, "accepted.parquet", b"bytes")
    publish_run(
        run_id="run_schema",
        root="FRP_DATA_ROOT",
        root_path=data_root,
        staging_dir=staging,
        artifacts=[art],
        product_subdir="silver",
    )
    ptr = data_root / "silver" / "current.json"
    payload = json.loads(ptr.read_text(encoding="utf-8"))
    payload["pointer_schema_version"] = "99.0"
    ptr.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(PointerValidationError, match="Unsupported pointer_schema_version"):
        validate_pointer(ptr, {"FRP_DATA_ROOT": data_root}, expected_root="FRP_DATA_ROOT")


def test_validate_pointer_manifest_hash_mismatch_fails_closed(tmp_path: Path) -> None:
    """Tampering with manifest.json after publication triggers SHA-256 failure."""
    data_root = tmp_path / "data"
    staging = tmp_path / "staging"
    art = _stage_file(staging, "accepted.parquet", b"bytes")
    publish_run(
        run_id="run_tamper_manifest",
        root="FRP_DATA_ROOT",
        root_path=data_root,
        staging_dir=staging,
        artifacts=[art],
        product_subdir="silver",
    )
    manifest_file = data_root / "silver" / "runs" / "run_tamper_manifest" / "manifest.json"
    manifest_file.write_text(manifest_file.read_text(encoding="utf-8") + " ", encoding="utf-8")

    with pytest.raises(PointerValidationError, match="Manifest SHA-256 mismatch"):
        load_current_pointer(data_root, product_subdir="silver")


def test_validate_pointer_artifact_hash_mismatch_fails_closed(tmp_path: Path) -> None:
    """Tampering with a committed Parquet artifact triggers hash mismatch failure."""
    data_root = tmp_path / "data"
    staging = tmp_path / "staging"
    art = _stage_file(staging, "accepted.parquet", b"original-bytes")
    publish_run(
        run_id="run_tamper_art",
        root="FRP_DATA_ROOT",
        root_path=data_root,
        staging_dir=staging,
        artifacts=[art],
        product_subdir="silver",
    )
    committed_file = data_root / "silver" / "runs" / "run_tamper_art" / "accepted.parquet"
    committed_file.write_bytes(b"corrupted-byte")

    with pytest.raises(PointerValidationError, match="Referenced artifact verification failed"):
        load_current_pointer(data_root, product_subdir="silver")


def test_failed_publish_never_overwrites_prior_current_json(tmp_path: Path) -> None:
    """A failed publish_run leaves the previously verified silver/current.json intact."""
    data_root = tmp_path / "data"
    staging1 = tmp_path / "staging" / "run_good"
    art1 = _stage_file(staging1, "accepted.parquet", b"good-v1")

    res1 = publish_run(
        run_id="run_good",
        root="FRP_DATA_ROOT",
        root_path=data_root,
        staging_dir=staging1,
        artifacts=[art1],
        product_subdir="silver",
    )
    assert res1.pointer_validated is True

    # Run 2 references a missing staging artifact -> must fail before touching current.json.
    missing_art = ArtifactRecord(
        root="FRP_DATA_ROOT",
        root_relative_path="does_not_exist.parquet",
        byte_size=10,
        sha256="0" * 64,
    )
    res2 = publish_run(
        run_id="run_bad",
        root="FRP_DATA_ROOT",
        root_path=data_root,
        staging_dir=tmp_path / "staging" / "run_bad",
        artifacts=[missing_art],
        product_subdir="silver",
    )
    assert res2.error is not None
    assert res2.pointer_written is False

    # Prior pointer still resolves cleanly to run_good.
    pointer, manifest = load_current_pointer(data_root, product_subdir="silver")
    assert pointer.target_run_id == "run_good"
    assert manifest["run_id"] == "run_good"

"""FastAPI real-time fraud scoring service (Phase 6, DOC-ARCH-000 §13).

Loads the active model release strictly through
``load_current_pointer(models_root, "releases", root_name="FRP_MODELS_ROOT")``
and :func:`fraud_risk_platform.models.bundle.load_bundle` during lifespan
startup. Never hot-reloads, never falls back to a heuristic, and fails closed
on any missing/corrupt artifact or feature-contract mismatch.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import numpy as np
from fastapi import FastAPI, HTTPException, Request

from fraud_risk_platform.common.logging import get_logger
from fraud_risk_platform.models.bundle import (
    MODELS_ROOT_NAME,
    RELEASES_SUBDIR,
    BundleError,
    InferenceBundle,
    load_bundle,
)
from fraud_risk_platform.models.registry import (
    FEATURE_REGISTRY_PATH,
    FeatureContractError,
    load_feature_contract,
)
from fraud_risk_platform.serving.schemas import (
    BatchScoreRequest,
    BatchScoreResponse,
    HealthResponse,
    ScoreRequest,
    ScoreResponse,
    requests_to_matrix,
)
from fraud_risk_platform.storage.publication import (
    PointerValidationError,
    load_current_pointer,
)

logger = get_logger(__name__)

EXPECTED_FEATURE_COUNT: Final[int] = 28


class ServingStartupError(RuntimeError):
    """Raised when the scoring service fails fail-closed startup verification."""


@dataclass(frozen=True)
class LoadedRelease:
    """Verified, immutable in-memory release state loaded at startup."""

    bundle: InferenceBundle
    release_id: str
    manifest_sha256: str
    selected_model: str
    feature_count: int
    frozen_threshold: float
    feature_schema_version: str
    calibration_status: str


def _verify_and_load_release(
    models_root: Path,
    registry_path: Path | None = None,
) -> LoadedRelease:
    """Resolve pointer, verify hashes & 28-feature contract, and run a smoke score."""
    reg_file = Path(registry_path) if registry_path is not None else FEATURE_REGISTRY_PATH
    try:
        contract = load_feature_contract(reg_file)
    except (OSError, FeatureContractError) as exc:
        raise ServingStartupError(f"Feature contract validation failed: {exc}") from exc

    if len(contract.features) != EXPECTED_FEATURE_COUNT:
        raise ServingStartupError(
            f"Expected {EXPECTED_FEATURE_COUNT} active features; registry has "
            f"{len(contract.features)}"
        )

    schema_fields = tuple(ScoreRequest.model_fields.keys())
    if schema_fields != contract.features:
        raise ServingStartupError(
            "ScoreRequest fields do not match the ordered feature registry contract"
        )

    try:
        pointer, manifest = load_current_pointer(
            models_root, RELEASES_SUBDIR, root_name=MODELS_ROOT_NAME
        )
        bundle = load_bundle(models_root)
    except (PointerValidationError, BundleError, OSError) as exc:
        raise ServingStartupError(f"Model release verification failed: {exc}") from exc

    if tuple(bundle.features) != contract.features:
        raise ServingStartupError(
            "Loaded bundle feature list/order does not match the 28-feature registry"
        )

    meta = bundle.metadata
    if meta.get("release_id") != pointer.target_run_id:
        raise ServingStartupError(
            f"Bundle release_id {meta.get('release_id')!r} != pointer {pointer.target_run_id!r}"
        )

    if float(meta.get("threshold", float("nan"))) != float(bundle.threshold):
        raise ServingStartupError("Bundle threshold differs from metadata frozen threshold")

    cal_report = meta.get("calibration") or {}
    if bundle.calibrator is None or not cal_report.get("selected_method"):
        raise ServingStartupError("Calibrator artifact missing or UNVERIFIED")

    # Fail-closed sample-score smoke check (§13.3)
    probe = np.zeros((1, EXPECTED_FEATURE_COUNT), dtype=np.float32)
    raw = bundle.predict_raw(probe)
    cal = bundle.calibrator.predict(raw)
    if not (np.isfinite(raw).all() and np.isfinite(cal).all()):
        raise ServingStartupError("Startup sample-score smoke check produced non-finite output")
    if float(cal[0]) < 0.0 or float(cal[0]) > 1.0:
        raise ServingStartupError("Startup sample-score calibrated probability outside [0, 1]")

    selected_model = str(meta.get("selected_model") or manifest.get("selected_model") or "unknown")
    return LoadedRelease(
        bundle=bundle,
        release_id=pointer.target_run_id,
        manifest_sha256=pointer.manifest_sha256,
        selected_model=selected_model,
        feature_count=len(bundle.features),
        frozen_threshold=float(bundle.threshold),
        feature_schema_version=str(
            meta.get("feature_registry_version") or contract.registry_version
        ),
        calibration_status="VERIFIED",
    )


def _append_decision_audit(
    audit_dir: Path | None,
    responses: list[ScoreResponse],
) -> None:
    """Append-only JSONL decision/audit log (§8.7); never read back for responses."""
    if audit_dir is None:
        return
    day = datetime.now(UTC).strftime("%Y-%m-%d")
    day_dir = audit_dir / f"date={day}"
    day_dir.mkdir(parents=True, exist_ok=True)
    log_file = day_dir / "decisions.jsonl"
    now = datetime.now(UTC).isoformat()
    with log_file.open("a", encoding="utf-8") as fh:
        for resp in responses:
            record = {
                "logged_at_utc": now,
                "request_id": resp.request_id,
                "release_id": resp.release_id,
                "feature_schema_version": resp.feature_schema_version,
                "raw_score": resp.raw_score,
                "calibrated_probability": resp.calibrated_probability,
                "calibration_status": resp.calibration_status,
                "threshold_used": resp.threshold_used,
                "decision": resp.decision,
                "latency_ms": resp.latency_ms,
            }
            fh.write(json.dumps(record) + "\n")


def _get_release(request: Request) -> LoadedRelease:
    release: LoadedRelease | None = getattr(request.app.state, "release", None)
    if release is None:
        raise HTTPException(
            status_code=503,
            detail="Model release is not loaded or failed readiness verification.",
        )
    return release


def _score_matrix(
    release: LoadedRelease,
    X: np.ndarray,
    *,
    request_id: str,
    started: float,
) -> list[ScoreResponse]:
    raw_scores = release.bundle.predict_raw(X)
    cal_probs = release.bundle.calibrator.predict(raw_scores)
    latency_ms = (time.perf_counter() - started) * 1000.0
    threshold = release.frozen_threshold
    results: list[ScoreResponse] = []
    for raw_val, prob_val in zip(raw_scores, cal_probs, strict=True):
        prob = float(prob_val)
        decision = "BLOCK" if prob >= threshold else "APPROVE"
        results.append(
            ScoreResponse(
                request_id=request_id,
                raw_score=float(raw_val),
                calibrated_probability=prob,
                calibration_status=release.calibration_status,
                decision=decision,
                release_id=release.release_id,
                threshold_used=threshold,
                feature_schema_version=release.feature_schema_version,
                latency_ms=round(latency_ms, 3),
            )
        )
    return results


def create_app(
    *,
    models_root: Path | None = None,
    registry_path: Path | None = None,
    decision_log_dir: Path | None = None,
) -> FastAPI:
    """Create a FastAPI scoring application bound to an immutable model release."""
    resolved_models_root = (
        Path(models_root)
        if models_root is not None
        else Path(os.environ["FRP_MODELS_ROOT"])
        if os.environ.get("FRP_MODELS_ROOT")
        else None
    )
    resolved_audit_dir = Path(decision_log_dir) if decision_log_dir is not None else None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if resolved_models_root is None:
            raise ServingStartupError("models_root must be provided or FRP_MODELS_ROOT must be set")
        release = _verify_and_load_release(resolved_models_root, registry_path=registry_path)
        app.state.release = release
        logger.info(
            "Loaded model release %s (model=%s, features=%d, threshold=%.10f)",
            release.release_id,
            release.selected_model,
            release.feature_count,
            release.frozen_threshold,
        )
        yield
        app.state.release = None

    app = FastAPI(
        title="Fraud Risk Platform Scoring API",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        rel = _get_release(request)
        return HealthResponse(
            status="ok",
            release_id=rel.release_id,
            manifest_sha256=rel.manifest_sha256,
            selected_model=rel.selected_model,
            feature_count=rel.feature_count,
            frozen_threshold=rel.frozen_threshold,
            feature_schema_version=rel.feature_schema_version,
            calibration_status=rel.calibration_status,
        )

    @app.post("/score", response_model=ScoreResponse)
    def score_single(payload: ScoreRequest, request: Request) -> ScoreResponse:
        rel = _get_release(request)
        started = time.perf_counter()
        request_id = str(uuid.uuid4())
        X = requests_to_matrix([payload], rel.bundle.features)
        results = _score_matrix(rel, X, request_id=request_id, started=started)
        _append_decision_audit(resolved_audit_dir, results)
        return results[0]

    @app.post("/score/batch", response_model=BatchScoreResponse)
    def score_batch(payload: BatchScoreRequest, request: Request) -> BatchScoreResponse:
        rel = _get_release(request)
        started = time.perf_counter()
        request_id = str(uuid.uuid4())
        X = requests_to_matrix(payload.records, rel.bundle.features)
        results = _score_matrix(rel, X, request_id=request_id, started=started)
        _append_decision_audit(resolved_audit_dir, results)
        total_ms = round((time.perf_counter() - started) * 1000.0, 3)
        return BatchScoreResponse(
            request_id=request_id,
            release_id=rel.release_id,
            threshold_used=rel.frozen_threshold,
            count=len(results),
            results=results,
            latency_ms=total_ms,
        )

    return app


def main() -> None:
    """Run the scoring API via uvicorn (reads ``FRP_MODELS_ROOT``)."""
    import uvicorn

    host = os.environ.get("FRP_API_HOST", "127.0.0.1")
    port = int(os.environ.get("FRP_API_PORT", "8000"))
    app = create_app()
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()

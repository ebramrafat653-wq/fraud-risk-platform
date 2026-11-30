"""Phase 6 tests: FastAPI real-time scoring API, strict schemas, and PSI drift monitoring."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fraud_risk_platform.models.bundle import load_bundle
from fraud_risk_platform.models.train import STATUS_COMPLETED, train_models
from fraud_risk_platform.monitoring.drift import (
    DriftError,
    classify_psi,
    compute_drift_report,
    compute_psi,
)
from fraud_risk_platform.monitoring.drift import (
    main as drift_main,
)
from fraud_risk_platform.serving.app import ServingStartupError, create_app
from fraud_risk_platform.serving.schemas import NULLABLE_HISTORY_FEATURES, ScoreRequest
from fraud_risk_platform.storage.publication import load_current_pointer
from tests.unit.test_models_phase4 import FAST_CFG, FEATURES, make_gold


def _valid_payload(*, cold_start: bool = False) -> dict:
    payload: dict = {
        "amount_log1p": 9.5,
        "is_amount_zero": 0.0,
        "is_type_cash_in": 0.0,
        "is_type_cash_out": 0.0,
        "is_type_debit": 0.0,
        "is_type_payment": 0.0,
        "is_type_transfer": 1.0,
        "is_dest_merchant": 0.0,
        "orig_tx_count_1h": 0.0 if cold_start else 2.0,
        "orig_tx_sum_amount_1h": 0.0 if cold_start else 5000.0,
        "orig_tx_mean_amount_1h": None if cold_start else 2500.0,
        "orig_tx_count_24h": 0.0 if cold_start else 4.0,
        "orig_tx_sum_amount_24h": 0.0 if cold_start else 10000.0,
        "orig_tx_mean_amount_24h": None if cold_start else 2500.0,
        "orig_tx_count_168h": 0.0 if cold_start else 10.0,
        "orig_tx_sum_amount_168h": 0.0 if cold_start else 25000.0,
        "orig_tx_mean_amount_168h": None if cold_start else 2500.0,
        "amount_to_orig_mean_24h_ratio": None if cold_start else 1.5,
        "dest_tx_count_1h": 0.0 if cold_start else 1.0,
        "dest_tx_sum_amount_1h": 0.0 if cold_start else 1200.0,
        "dest_tx_mean_amount_1h": None if cold_start else 1200.0,
        "dest_tx_count_24h": 0.0 if cold_start else 3.0,
        "dest_tx_sum_amount_24h": 0.0 if cold_start else 3600.0,
        "dest_tx_mean_amount_24h": None if cold_start else 1200.0,
        "dest_tx_count_168h": 0.0 if cold_start else 8.0,
        "dest_tx_sum_amount_168h": 0.0 if cold_start else 9600.0,
        "dest_tx_mean_amount_168h": None if cold_start else 1200.0,
        "amount_to_dest_mean_24h_ratio": None if cold_start else 2.1,
    }
    assert tuple(payload.keys()) == FEATURES
    return payload


@pytest.fixture(scope="module")
def released_env(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    base = tmp_path_factory.mktemp("phase6")
    data_root, models_root = base / "data", base / "models"
    data_root.mkdir()
    models_root.mkdir()
    make_gold(data_root, base)
    trained = train_models(
        data_root=data_root,
        models_root=models_root,
        staging_root=base / "stg",
        config=FAST_CFG,
    )
    assert trained.run_status == STATUS_COMPLETED, trained.reject_reason
    pointer, _ = load_current_pointer(models_root, "releases", root_name="FRP_MODELS_ROOT")
    return SimpleNamespace(
        base=base,
        data_root=data_root,
        models_root=models_root,
        trained=trained,
        pointer=pointer,
        bundle=load_bundle(models_root),
    )


# --------------------------------------------------------------- Serving API
def test_health_endpoint_returns_verified_release_metadata(released_env: SimpleNamespace) -> None:
    app = create_app(models_root=released_env.models_root)
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["release_id"] == released_env.trained.run_id
    assert body["manifest_sha256"] == released_env.pointer.manifest_sha256
    assert body["selected_model"] == released_env.trained.selected_model
    assert body["feature_count"] == 28
    assert body["frozen_threshold"] == pytest.approx(released_env.bundle.threshold)
    assert body["calibration_status"] == "VERIFIED"


def test_score_single_matches_offline_bundle_and_writes_audit_log(
    released_env: SimpleNamespace, tmp_path: Path
) -> None:
    audit_dir = tmp_path / "decision_log"
    app = create_app(models_root=released_env.models_root, decision_log_dir=audit_dir)
    payload = _valid_payload(cold_start=False)
    X = np.asarray([[payload[f] for f in FEATURES]], dtype=np.float32)
    expected_raw = float(released_env.bundle.predict_raw(X)[0])
    expected_prob = float(released_env.bundle.predict_proba(X)[0])
    expected_decision = "BLOCK" if expected_prob >= released_env.bundle.threshold else "APPROVE"

    with TestClient(app) as client:
        resp = client.post("/score", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    assert body["release_id"] == released_env.trained.run_id
    assert body["threshold_used"] == pytest.approx(released_env.bundle.threshold)
    assert body["raw_score"] == pytest.approx(expected_raw, rel=1e-6)
    assert body["calibrated_probability"] == pytest.approx(expected_prob, rel=1e-6)
    assert body["decision"] == expected_decision
    assert body["calibration_status"] == "VERIFIED"

    log_files = list(audit_dir.rglob("decisions.jsonl"))
    assert len(log_files) == 1
    logged = json.loads(log_files[0].read_text(encoding="utf-8").strip())
    assert logged["request_id"] == body["request_id"]
    assert logged["decision"] == expected_decision


def test_score_accepts_cold_start_null_ratios_and_matches_nan(
    released_env: SimpleNamespace,
) -> None:
    app = create_app(models_root=released_env.models_root)
    payload = _valid_payload(cold_start=True)
    for col in NULLABLE_HISTORY_FEATURES:
        assert payload[col] is None

    X = np.asarray([[np.nan if payload[f] is None else payload[f] for f in FEATURES]], np.float32)
    expected_prob = float(released_env.bundle.predict_proba(X)[0])

    with TestClient(app) as client:
        resp = client.post("/score", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    assert body["calibrated_probability"] == pytest.approx(expected_prob, rel=1e-6)
    assert 0.0 <= body["calibrated_probability"] <= 1.0


def test_score_batch_matches_offline_bundle(released_env: SimpleNamespace) -> None:
    app = create_app(models_root=released_env.models_root)
    records = [_valid_payload(cold_start=False), _valid_payload(cold_start=True)]
    X = np.asarray(
        [[np.nan if r[f] is None else r[f] for f in FEATURES] for r in records], dtype=np.float32
    )
    expected_probs = released_env.bundle.predict_proba(X)

    with TestClient(app) as client:
        resp = client.post("/score/batch", json={"records": records})
        empty_resp = client.post("/score/batch", json={"records": []})

    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 2
    assert body["release_id"] == released_env.trained.run_id
    for i, item in enumerate(body["results"]):
        assert item["calibrated_probability"] == pytest.approx(float(expected_probs[i]), rel=1e-6)
    assert empty_resp.status_code == 422


@pytest.mark.parametrize(
    "bad_key",
    [
        "diag_orig_balance_delta",
        "diag_orig_balance_error",
        "diag_dest_balance_error",
        "isFraud",
        "label_value",
        "isFlaggedFraud",
        "unexpected_extra_column",
    ],
)
def test_score_rejects_diag_target_and_extra_keys_with_422(
    released_env: SimpleNamespace, bad_key: str
) -> None:
    app = create_app(models_root=released_env.models_root)
    payload = _valid_payload()
    payload[bad_key] = 1.0
    with TestClient(app) as client:
        resp = client.post("/score", json=payload)
    assert resp.status_code == 422


def test_score_rejects_missing_feature_and_non_finite_values(
    released_env: SimpleNamespace,
) -> None:
    app = create_app(models_root=released_env.models_root)
    missing = _valid_payload()
    del missing["amount_log1p"]
    with TestClient(app) as client:
        assert client.post("/score", json=missing).status_code == 422

    # Pydantic model directly rejects NaN/Inf via allow_inf_nan=False
    bad_nan = _valid_payload()
    bad_nan["amount_log1p"] = float("nan")
    with pytest.raises(ValueError):
        ScoreRequest(**bad_nan)


def test_startup_fails_closed_on_missing_or_tampered_release(
    released_env: SimpleNamespace, tmp_path: Path
) -> None:
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()
    app_missing = create_app(models_root=empty_models)
    with pytest.raises(ServingStartupError), TestClient(app_missing):
        pass

    tampered_models = tmp_path / "tampered_models"
    shutil.copytree(released_env.models_root, tampered_models)
    bundle_file = tampered_models / "releases" / released_env.trained.run_id / "model_bundle.joblib"
    bundle_file.write_bytes(bundle_file.read_bytes() + b"corrupt")
    app_tampered = create_app(models_root=tampered_models)
    with pytest.raises(ServingStartupError), TestClient(app_tampered):
        pass


# --------------------------------------------------------------- Drift & PSI
@pytest.mark.parametrize(
    ("psi", "expected"),
    [
        (0.0, "OK"),
        (0.0999, "OK"),
        (0.10, "WARN"),
        (0.2499, "WARN"),
        (0.25, "ALERT"),
        (1.2, "ALERT"),
    ],
)
def test_classify_psi_thresholds(psi: float, expected: str) -> None:
    assert classify_psi(psi) == expected


def test_classify_psi_rejects_invalid_values() -> None:
    with pytest.raises(DriftError):
        classify_psi(-0.01)
    with pytest.raises(DriftError):
        classify_psi(float("nan"))


def test_compute_psi_detects_no_drift_and_severe_drift_and_missingness() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(0.0, 1.0, 10_000)
    same = rng.normal(0.0, 1.0, 10_000)
    shifted = rng.normal(2.5, 1.0, 10_000)

    res_ok = compute_psi(ref, same)
    assert res_ok["severity"] == "OK"
    assert res_ok["psi"] < 0.05

    res_alert = compute_psi(ref, shifted)
    assert res_alert["severity"] == "ALERT"
    assert res_alert["psi"] >= 0.25

    ref_nan = ref.copy()
    ref_nan[:500] = np.nan  # 5% missing
    tgt_nan = same.copy()
    tgt_nan[:6000] = np.nan  # 60% missing
    res_nan = compute_psi(ref_nan, tgt_nan)
    assert res_nan["includes_missing_bin"] is True
    assert res_nan["severity"] == "ALERT"
    assert res_nan["null_rate_delta"] == pytest.approx(0.55, abs=1e-6)


def test_compute_drift_report_end_to_end_and_cli(
    released_env: SimpleNamespace, tmp_path: Path
) -> None:
    report = compute_drift_report(
        data_root=released_env.data_root,
        models_root=released_env.models_root,
        reference_split="TRAIN",
        target_split="OOT_TEST",
        chunk_size=500,
    )
    assert report["reference_split"] == "TRAIN"
    assert report["target_split"] == "OOT_TEST"
    assert report["lineage"]["model_release_id"] == released_env.trained.run_id
    assert report["lineage"]["upstream_gold_run_id"] == "gold_test_run"
    assert set(report["feature_drift"].keys()) == set(FEATURES)
    assert sum(report["feature_severity_counts"].values()) == 28
    assert report["score_drift"]["severity"] in {"OK", "WARN", "ALERT"}
    assert report["overall_severity"] in {"OK", "WARN", "ALERT"}
    assert 0.0 <= report["alert_rate_shift"]["reference_alert_rate"] <= 1.0
    assert 0.0 <= report["alert_rate_shift"]["target_alert_rate"] <= 1.0
    assert report["prevalence_drift"]["reference_prevalence"] > 0.0
    assert report["prevalence_drift"]["target_prevalence"] > 0.0

    out_json = tmp_path / "drift_out.json"
    rc = drift_main(
        [
            "--data-root",
            str(released_env.data_root),
            "--models-root",
            str(released_env.models_root),
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0
    written = json.loads(out_json.read_text(encoding="utf-8"))
    assert written["lineage"]["model_release_id"] == released_env.trained.run_id


def test_drift_report_rejects_gold_lineage_mismatch(
    released_env: SimpleNamespace, tmp_path: Path
) -> None:
    data2 = tmp_path / "data2"
    shutil.copytree(released_env.data_root, data2)
    make_gold(data2, tmp_path / "work", run_id="gold_drifted_run")
    with pytest.raises(DriftError, match="active Gold run"):
        compute_drift_report(data_root=data2, models_root=released_env.models_root)

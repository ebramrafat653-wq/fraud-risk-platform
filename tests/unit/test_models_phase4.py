"""Phase 4 tests: feature contract, split isolation, calibration, threshold, publication."""

from __future__ import annotations

import csv
import dataclasses
import json
from pathlib import Path

import duckdb
import numpy as np
import pytest
import yaml

from fraud_risk_platform.models import train as train_mod
from fraud_risk_platform.models.bundle import BundleError, load_bundle
from fraud_risk_platform.models.calibration import (
    CalibrationSupportError,
    fit_calibrator,
)
from fraud_risk_platform.models.data import (
    GoldDataError,
    build_split_query,
    load_gold_training_data,
)
from fraud_risk_platform.models.policy import (
    CostAssumptionError,
    CostAssumptions,
    select_threshold,
)
from fraud_risk_platform.models.registry import (
    FeatureContractError,
    load_feature_contract,
    validate_feature_list,
)
from fraud_risk_platform.models.train import (
    EXIT_REJECT,
    STATUS_COMPLETED,
    STATUS_REJECT,
    TrainingConfig,
    train_models,
)
from fraud_risk_platform.storage.publication import (
    ArtifactRecord,
    PointerValidationError,
    load_current_pointer,
    publish_run,
    sha256_file,
)

CONTRACT = load_feature_contract()
FEATURES = CONTRACT.features
FAST_CFG = TrainingConfig(
    n_jobs=1,
    lr_max_iter=100,
    lgbm_max_estimators=40,
    lgbm_num_leaves=7,
    lgbm_min_child_samples=20,
    lgbm_early_stopping_rounds=10,
)
SPLIT_SIZES = {"TRAIN": 3000, "VAL_MODEL": 800, "VAL_CAL": 800, "VAL_THRESH": 800}
TYPES = ("cash_in", "cash_out", "debit", "payment", "transfer")
STEP_OFFSET = {"TRAIN": 0, "VAL_MODEL": 100, "VAL_CAL": 200, "VAL_THRESH": 300, "OOT_TEST": 400}
DIAG_COLS = (
    "diag_orig_balance_delta",
    "diag_dest_balance_delta",
    "diag_orig_balance_error",
    "diag_dest_balance_error",
    "diag_amount_to_oldbalance_orig_ratio",
)


def _split_rows(rng: np.random.Generator, split: str, n: int, pos_scale: float) -> list[dict]:
    rows = []
    for i in range(n):
        t = int(rng.integers(0, len(TYPES)))
        row: dict = {
            "source_record_id": f"{split}-{i}",
            "split": split,
            "event_time_index": STEP_OFFSET[split] + i % 50,
        }
        for name in FEATURES:
            row[name] = float(rng.lognormal(1.0, 1.0))
            if ("mean" in name or "ratio" in name) and rng.random() < 0.2:
                row[name] = None
        row["amount_log1p"] = float(max(rng.normal(8, 2), 0.0))
        row["is_amount_zero"] = 0
        for k, tn in enumerate(TYPES):
            row[f"is_type_{tn}"] = int(k == t)
        row["is_dest_merchant"] = int(TYPES[t] == "payment")
        logit = -2.0 + pos_scale * (
            2.0 * (TYPES[t] == "transfer") + 0.4 * (row["amount_log1p"] - 8)
        )
        row["label_value"] = int(rng.random() < 1.0 / (1.0 + np.exp(-logit)))
        for dn in DIAG_COLS:  # deterministic extras: no extra RNG draws
            row[dn] = float(row["label_value"]) * 1e6 + i
        row["type"] = TYPES[t].upper()
        row["amount"] = float(np.expm1(row["amount_log1p"]))
        row["is_flagged_fraud_benchmark"] = int(row["label_value"] == 1 and i % 5 == 0)
        rows.append(row)
    return rows


def make_gold(
    data_root: Path,
    work: Path,
    *,
    oot: str = "normal",
    val_cal_max_positives: int | None = None,
    run_id: str = "gold_test_run",
) -> dict:
    """Publish a synthetic Gold run via publish_run; ``oot`` in normal|garbage|none."""
    rng = np.random.default_rng(0)
    rows: list[dict] = []
    for split, n in SPLIT_SIZES.items():
        split_rows = _split_rows(rng, split, n, 1.0)
        if split == "VAL_CAL" and val_cal_max_positives is not None:
            kept = 0
            for r in split_rows:
                if r["label_value"] == 1:
                    kept += 1
                    if kept > val_cal_max_positives:
                        r["label_value"] = 0
        rows += split_rows
    if oot != "none":
        oot_rows = _split_rows(np.random.default_rng(1), "OOT_TEST", 800, 1.0)
        if oot == "garbage":
            for r in oot_rows:
                r["label_value"] = 1
                for name in FEATURES:
                    r[name] = 1e9
        rows += oot_rows

    stage = work / "gold_stage"
    stage.mkdir(parents=True, exist_ok=True)
    csv_path = stage / "gold.csv"
    columns = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: ("" if v is None else v) for k, v in r.items()})
    parquet = stage / "ml_point_in_time_dataset.parquet"
    con = duckdb.connect()
    con.execute(
        f"COPY (SELECT * FROM read_csv('{csv_path.as_posix()}', header=true, nullstr='')) "
        f"TO '{parquet.as_posix()}' (FORMAT PARQUET)"
    )
    con.close()

    counts = {s: sum(1 for r in rows if r["split"] == s) for s in set(r["split"] for r in rows)}
    meta = {
        "approved_baseline_predictors": list(FEATURES[:8]),
        "point_in_time_history_features": list(FEATURES[8:]),
        "split_boundaries": {
            s: {
                "min_step": min(r["event_time_index"] for r in rows if r["split"] == s),
                "max_step": max(r["event_time_index"] for r in rows if r["split"] == s),
            }
            for s in counts
        },
    }
    meta_path = stage / "feature_metadata.json"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    pub = publish_run(
        run_id=run_id,
        root="FRP_DATA_ROOT",
        root_path=data_root,
        staging_dir=stage,
        artifacts=[
            ArtifactRecord(
                "FRP_DATA_ROOT",
                parquet.name,
                parquet.stat().st_size,
                sha256_file(parquet),
                row_count=len(rows),
            ),
            ArtifactRecord(
                "FRP_DATA_ROOT", meta_path.name, meta_path.stat().st_size, sha256_file(meta_path)
            ),
        ],
        manifest_extra={
            "layer": "gold",
            "schema_version": "1.0",
            "gold_row_count": len(rows),
            "split_row_counts": counts,
            "upstream_silver_run_id": "silver_test",
        },
        product_subdir="gold",
    )
    assert pub.pointer_validated, pub.error
    return {"rows": rows, "counts": counts}


@pytest.fixture
def roots(tmp_path: Path) -> tuple[Path, Path, Path]:
    data, models = tmp_path / "data", tmp_path / "models"
    data.mkdir()
    models.mkdir()
    return data, models, tmp_path


# --------------------------------------------------------------------------- contract
def test_registry_has_28_features_without_diag_or_forbidden() -> None:
    assert len(FEATURES) == 28
    assert not any(f.startswith("diag_") for f in FEATURES)
    assert not (set(FEATURES) & CONTRACT.forbidden_columns)
    assert "isFlaggedFraud" in CONTRACT.forbidden_columns


@pytest.mark.parametrize(
    "bad", ["diag_orig_balance_error", "label_value", "isFraud", "is_flagged_fraud_benchmark"]
)
def test_validate_feature_list_rejects_diag_and_forbidden(bad: str) -> None:
    with pytest.raises(FeatureContractError):
        validate_feature_list([*FEATURES, bad], CONTRACT.forbidden_columns)


def test_validate_feature_list_rejects_duplicates_and_empty() -> None:
    with pytest.raises(FeatureContractError):
        validate_feature_list([FEATURES[0], FEATURES[0]], CONTRACT.forbidden_columns)
    with pytest.raises(FeatureContractError):
        validate_feature_list([], CONTRACT.forbidden_columns)


def _registry_with_extra(tmp_path: Path, extra: str) -> Path:
    from fraud_risk_platform.models.registry import FEATURE_REGISTRY_PATH

    doc = yaml.safe_load(FEATURE_REGISTRY_PATH.read_text(encoding="utf-8"))
    doc["approved_baseline_predictors"].append({"name": extra})
    path = tmp_path / "registry.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    return path


def test_registry_with_diag_feature_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(FeatureContractError):
        load_feature_contract(_registry_with_extra(tmp_path, "diag_dest_balance_error"))


# --------------------------------------------------------------------------- loader / OOT
def test_build_split_query_refuses_oot_and_unknown() -> None:
    for split in ("OOT_TEST", "UNASSIGNED", "bogus"):
        with pytest.raises(GoldDataError):
            build_split_query("x.parquet", FEATURES, split)
    sql = build_split_query("x.parquet", FEATURES, "TRAIN")
    assert "diag_" not in sql
    assert "'TRAIN'" in sql and "<> 'OOT_TEST'" in sql


def test_loader_float32_projection_and_no_oot(roots) -> None:
    data_root, _, work = roots
    gold = make_gold(data_root, work)
    ds = load_gold_training_data(data_root, FEATURES)
    assert set(ds.splits) == set(SPLIT_SIZES)
    assert "OOT_TEST" not in ds.splits
    for name, sd in ds.splits.items():
        assert sd.X.dtype == np.float32
        assert sd.X.shape == (gold["counts"][name], 28)
        assert set(np.unique(sd.y)) <= {0, 1}
    assert np.isnan(ds.splits["TRAIN"].X).any()  # NULL ratios preserved as NaN
    assert float(np.nanmax(ds.splits["TRAIN"].X)) < 1e8  # garbage OOT absent


def test_loader_fails_closed_without_gold_pointer(roots) -> None:
    data_root, _, _ = roots
    with pytest.raises(PointerValidationError):
        load_gold_training_data(data_root, FEATURES)


# --------------------------------------------------------------------------- end to end
def test_train_publishes_and_bundle_roundtrips(roots) -> None:
    data_root, models_root, work = roots
    make_gold(data_root, work)
    res = train_models(
        data_root=data_root, models_root=models_root, staging_root=work / "stg", config=FAST_CFG
    )
    assert res.run_status == STATUS_COMPLETED, res.reject_reason
    assert res.publication and res.publication.pointer_validated
    assert (models_root / "current.json").is_file()
    pointer, _ = load_current_pointer(models_root, "releases", root_name="FRP_MODELS_ROOT")
    assert pointer.target_run_id == res.run_id

    bundle = load_bundle(models_root)
    assert bundle.features == FEATURES
    assert bundle.metadata["split_discipline"]["oot_test_accessed"] is False
    assert bundle.metadata["lineage"]["upstream_gold_run_id"] == "gold_test_run"
    assert bundle.metadata["calibration"]["selected_method"] in {"sigmoid", "isotonic"}
    assert bundle.metadata["selected_model"] in {"logistic_regression", "lightgbm"}
    assert (
        bundle.metadata["threshold_selection"]["simulation_label"] == "ILLUSTRATIVE_COST_SIMULATION"
    )
    probe = load_gold_training_data(data_root, FEATURES).splits["VAL_THRESH"].X[:50]
    p = bundle.predict_proba(probe)
    assert p.shape == (50,) and ((p >= 0) & (p <= 1)).all()
    with pytest.raises(BundleError):
        bundle.predict_proba(probe[:, :27])


def test_oot_test_has_zero_influence(roots, tmp_path: Path) -> None:
    """Garbage / absent OOT_TEST rows must not change any fitted artefact."""
    outputs = {}
    for variant in ("normal", "garbage", "none"):
        base = tmp_path / variant
        data_root, models_root = base / "data", base / "models"
        data_root.mkdir(parents=True)
        models_root.mkdir()
        make_gold(data_root, base, oot=variant)
        res = train_models(
            data_root=data_root, models_root=models_root, staging_root=base / "stg", config=FAST_CFG
        )
        assert res.run_status == STATUS_COMPLETED, res.reject_reason
        probe = load_gold_training_data(data_root, FEATURES).splits["VAL_THRESH"].X[:200]
        outputs[variant] = (res, res.bundle.predict_proba(probe))

    ref_res, ref_p = outputs["normal"]
    for variant in ("garbage", "none"):
        res, p = outputs[variant]
        assert res.threshold == ref_res.threshold
        assert res.selected_model == ref_res.selected_model
        np.testing.assert_array_equal(p, ref_p)
        for key in ("candidates_val_model_uncalibrated", "calibration", "threshold_selection"):
            assert res.metadata[key] == ref_res.metadata[key]


def test_diag_feature_in_registry_rejects_run_without_publishing(roots, tmp_path: Path) -> None:
    data_root, models_root, work = roots
    make_gold(data_root, work)
    reg = _registry_with_extra(tmp_path, "diag_orig_balance_delta")
    res = train_models(
        data_root=data_root,
        models_root=models_root,
        staging_root=work / "stg",
        config=FAST_CFG,
        registry_path=reg,
    )
    assert res.run_status == STATUS_REJECT and res.exit_code == EXIT_REJECT
    assert "FeatureContractError" in (res.reject_reason or "")
    assert not (models_root / "current.json").exists()


def test_failed_run_preserves_previous_current_json(roots, monkeypatch) -> None:
    data_root, models_root, work = roots
    make_gold(data_root, work)
    first = train_models(
        data_root=data_root, models_root=models_root, staging_root=work / "stg", config=FAST_CFG
    )
    assert first.run_status == STATUS_COMPLETED
    before = (models_root / "current.json").read_bytes()

    def boom(*_a, **_k):
        raise RuntimeError("injected calibration failure")

    monkeypatch.setattr(train_mod, "fit_calibrator", boom)
    second = train_models(
        data_root=data_root,
        models_root=models_root,
        staging_root=work / "stg",
        config=FAST_CFG,
        run_id="model_should_not_publish",
    )
    assert second.run_status == STATUS_REJECT
    assert (models_root / "current.json").read_bytes() == before
    assert not (models_root / "releases" / "model_should_not_publish").exists()
    assert load_bundle(models_root).metadata["release_id"] == first.run_id


def test_insufficient_calibration_support_rejects(roots) -> None:
    data_root, models_root, work = roots
    make_gold(data_root, work, val_cal_max_positives=10)
    res = train_models(
        data_root=data_root, models_root=models_root, staging_root=work / "stg", config=FAST_CFG
    )
    assert res.run_status == STATUS_REJECT and res.exit_code == EXIT_REJECT
    assert not (models_root / "current.json").exists()


def test_training_rejects_when_gold_pointer_corrupt(roots) -> None:
    data_root, models_root, work = roots
    make_gold(data_root, work)
    (data_root / "gold" / "current.json").write_text("{not json", encoding="utf-8")
    res = train_models(
        data_root=data_root, models_root=models_root, staging_root=work / "stg", config=FAST_CFG
    )
    assert res.run_status == STATUS_REJECT and res.exit_code == EXIT_REJECT
    assert not (models_root / "current.json").exists()


# --------------------------------------------------------------------------- calibration
def test_calibration_improves_brier_on_miscalibrated_scores() -> None:
    rng = np.random.default_rng(7)
    true_p = rng.beta(0.3, 6.0, 20000)
    y = (rng.random(20000) < true_p).astype(np.int8)
    raw = np.clip(true_p**0.4, 1e-6, 1 - 1e-6)  # systematically overconfident
    res = fit_calibrator(raw, y)
    rep = res.report
    assert rep["selected_method"] in {"sigmoid", "isotonic"}
    assert rep["brier_improved"] and rep["ece_improved"]
    assert rep["positive_count"] == int(y.sum())
    out = res.calibrator.predict(raw)
    assert ((out >= 0) & (out <= 1)).all()


def test_calibration_support_error_with_few_positives() -> None:
    y = np.zeros(1000, dtype=np.int8)
    y[:10] = 1
    with pytest.raises(CalibrationSupportError):
        fit_calibrator(np.linspace(0.001, 0.9, 1000), y)


# --------------------------------------------------------------------------- policy
COSTS = CostAssumptions(1.0, 1e6, 0.0, 10.0, 100.0)


def test_select_threshold_hand_computed() -> None:
    y = np.array([1, 0, 0, 1])
    p = np.array([0.9, 0.8, 0.2, 0.1])
    amounts = np.array([100.0, 50.0, 50.0, 5.0])
    res = select_threshold(y, p, amounts, COSTS)
    assert res["threshold"] == pytest.approx(0.9)
    assert res["expected_cost"] == pytest.approx(5.0)
    assert res["cost_approve_all"] == pytest.approx(105.0)
    assert res["cost_block_all"] == pytest.approx(20.0)
    assert res["confusion"]["tp"] == 1 and res["confusion"]["fp"] == 0


def test_select_threshold_blocks_nothing_when_blocking_is_costly() -> None:
    y = np.array([0, 0, 0, 1])
    p = np.array([0.9, 0.8, 0.7, 0.6])
    res = select_threshold(y, p, np.array([1.0, 1.0, 1.0, 1.0]), COSTS)
    assert res["blocks_nothing"] and res["threshold"] > 1.0
    assert res["confusion"]["tp"] == 0 and res["confusion"]["fp"] == 0


def test_select_threshold_rejects_invalid_probabilities() -> None:
    with pytest.raises(ValueError):
        select_threshold(np.array([1, 0]), np.array([1.2, 0.1]), np.array([1.0, 1.0]), COSTS)


def test_cost_assumptions_validation() -> None:
    with pytest.raises(CostAssumptionError):
        CostAssumptions(1.0, 1e6, 0.0, 200.0, 100.0)  # block cost above cap
    with pytest.raises(CostAssumptionError):
        CostAssumptions(-1.0, 1e6, 0.0, 10.0, 100.0)
    assert dataclasses.is_dataclass(COSTS)


# --------------------------------------------------------------------------- publication layout
def test_release_publication_layout_and_negative_pointer(tmp_path: Path) -> None:
    stage = tmp_path / "stage"
    stage.mkdir()
    f = stage / "a.txt"
    f.write_text("hello", encoding="utf-8")
    art = ArtifactRecord("FRP_MODELS_ROOT", "a.txt", f.stat().st_size, sha256_file(f))
    root = tmp_path / "models"
    res = publish_run(
        run_id="rel1",
        root="FRP_MODELS_ROOT",
        root_path=root,
        staging_dir=stage,
        artifacts=[art],
        product_subdir="releases",
    )
    assert res.pointer_validated, res.error
    assert (root / "current.json").is_file()
    assert (root / "releases" / "rel1" / "manifest.json").is_file()
    (root / "releases" / "rel1" / "a.txt").write_text("tampered", encoding="utf-8")
    with pytest.raises(PointerValidationError):
        load_current_pointer(root, "releases", root_name="FRP_MODELS_ROOT")

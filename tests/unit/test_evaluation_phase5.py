"""Phase 5 tests: frozen threshold, lineage, accounting, diagnostic isolation, publication."""

from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fraud_risk_platform.evaluation import evaluate as ev
from fraud_risk_platform.evaluation.data import OOTDataError, load_oot_test
from fraud_risk_platform.evaluation.evaluate import (
    DIAGNOSTIC_TAG,
    EVAL_ROOT_NAME,
    REPORT_FILES,
    EvaluationConfig,
    LineageError,
    evaluate_release,
    verify_lineage,
)
from fraud_risk_platform.evaluation.experiments import enriched_sample_indices, feature_importance
from fraud_risk_platform.evaluation.scoring import (
    AccountingError,
    _check_accounting,
    bootstrap_average_precision,
    policy_cost,
    slice_and_error_analysis,
)
from fraud_risk_platform.gold.features import DIAGNOSTIC_BALANCE_FEATURES
from fraud_risk_platform.models.bundle import InferenceBundle, load_bundle
from fraud_risk_platform.models.policy import (
    COST_ASSUMPTIONS_PATH,
    CostAssumptions,
    load_cost_assumptions,
    select_threshold,
)
from fraud_risk_platform.models.registry import FEATURE_REGISTRY_PATH
from fraud_risk_platform.models.train import STATUS_COMPLETED, train_models
from fraud_risk_platform.storage.publication import load_current_pointer, sha256_file
from tests.unit.test_models_phase4 import FAST_CFG, FEATURES, make_gold

FAST_EVAL = EvaluationConfig(n_boot=10, importance_sample_rows=1500, permutation_repeats=1)
COSTS = CostAssumptions(1.0, 1e6, 0.0, 10.0, 100.0)


def _snapshot(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): sha256_file(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _reports(eval_root: Path, run_id: str) -> dict[str, dict]:
    def _no_nan(const: str):
        raise AssertionError(f"non-finite JSON constant {const}")

    run_dir = eval_root / "evaluation" / "runs" / run_id
    return {
        f: json.loads((run_dir / f).read_text(encoding="utf-8"), parse_constant=_no_nan)
        for f in REPORT_FILES
    }


@pytest.fixture(scope="module")
def env(tmp_path_factory) -> SimpleNamespace:
    base = tmp_path_factory.mktemp("phase5")
    data, models, evalr = base / "data", base / "models", base / "eval"
    for d in (data, models, evalr):
        d.mkdir()
    make_gold(data, base)
    trained = train_models(
        data_root=data, models_root=models, staging_root=base / "stg", config=FAST_CFG
    )
    assert trained.run_status == STATUS_COMPLETED, trained.reject_reason
    models_before = _snapshot(models)
    data_before = _snapshot(data)
    result = evaluate_release(
        data_root=data,
        models_root=models,
        evaluation_root=evalr,
        staging_root=base / "stg",
        config=FAST_EVAL,
    )
    assert result.run_status == STATUS_COMPLETED, result.reject_reason
    return SimpleNamespace(
        base=base,
        data=data,
        models=models,
        eval=evalr,
        trained=trained,
        result=result,
        models_before=models_before,
        data_before=data_before,
        reports=_reports(evalr, result.run_id),
        bundle=load_bundle(models),
    )


# --------------------------------------------------------------- frozen threshold / primary
def test_primary_eval_uses_frozen_threshold(env) -> None:
    rep = env.reports["oot_evaluation_report.json"]
    thr = env.bundle.threshold
    assert rep["frozen"]["threshold"] == thr == env.trained.threshold
    assert rep["frozen"]["refit_or_recalibrated_on_oot"] is False
    assert rep["released_model"]["operating_point"]["threshold"] == thr
    assert rep["model_release_id"] == env.trained.run_id
    assert rep["split"] == "OOT_TEST"
    assert rep["simulation_label"] == "ILLUSTRATIVE_COST_SIMULATION"
    pol = rep["released_model"]["policy_simulation"]
    assert pol["net_savings_vs_no_model"] == pytest.approx(
        pol["baselines"]["no_model_approve_all"] - pol["expected_cost"]
    )
    for key in ("average_precision", "roc_auc"):
        assert rep["released_model"]["ranking"][key] is not None
    assert rep["released_model"]["probability"]["brier"] >= 0
    assert rep["released_model"]["reliability_bins"]


def test_threshold_metadata_mismatch_is_rejected(env) -> None:
    b = env.bundle
    bad = InferenceBundle(b.features, b.estimator, b.calibrator, b.threshold + 0.01, b.metadata)
    pointer, manifest = load_current_pointer(env.models, "releases", root_name="FRP_MODELS_ROOT")
    gold_ptr, _ = load_current_pointer(env.data, "gold")
    with pytest.raises(LineageError, match="threshold"):
        verify_lineage(
            bad,
            pointer.target_run_id,
            manifest,
            gold_ptr.target_run_id,
            gold_ptr.manifest_sha256,
            FEATURES,
            FEATURE_REGISTRY_PATH,
            COST_ASSUMPTIONS_PATH,
        )


# --------------------------------------------------------------- lineage
def _verify(env, **over):
    pointer, manifest = load_current_pointer(env.models, "releases", root_name="FRP_MODELS_ROOT")
    gold_ptr, _ = load_current_pointer(env.data, "gold")
    args = {
        "bundle": env.bundle,
        "release_id": pointer.target_run_id,
        "release_manifest": manifest,
        "gold_run_id": gold_ptr.target_run_id,
        "gold_manifest_sha256": gold_ptr.manifest_sha256,
        "contract_features": FEATURES,
        "registry_file": FEATURE_REGISTRY_PATH,
        "cost_file": COST_ASSUMPTIONS_PATH,
    }
    args.update(over)
    verify_lineage(**args)


def test_verify_lineage_accepts_matching_state(env) -> None:
    _verify(env)


@pytest.mark.parametrize(
    ("over", "msg"),
    [
        ({"gold_run_id": "gold_other"}, "active Gold run"),
        ({"gold_manifest_sha256": "0" * 64}, "SHA-256"),
        ({"contract_features": tuple(reversed(FEATURES))}, "feature"),
    ],
)
def test_verify_lineage_rejects_mismatch(env, over, msg) -> None:
    with pytest.raises(LineageError, match=msg):
        _verify(env, **over)


def test_verify_lineage_rejects_changed_cost_config(env, tmp_path) -> None:
    changed = tmp_path / "cost.yaml"
    changed.write_text(COST_ASSUMPTIONS_PATH.read_text(encoding="utf-8") + "\n# x\n")
    with pytest.raises(LineageError, match="Cost assumptions"):
        _verify(env, cost_file=changed)


def test_evaluate_rejects_when_active_gold_run_differs(env, tmp_path) -> None:
    data2, models2, eval2 = tmp_path / "data", tmp_path / "models", tmp_path / "eval"
    shutil.copytree(env.data, data2)
    shutil.copytree(env.models, models2)
    eval2.mkdir()
    make_gold(data2, tmp_path / "w", run_id="gold_newer_run")  # advances gold/current.json
    res = evaluate_release(
        data_root=data2, models_root=models2, evaluation_root=eval2, config=FAST_EVAL
    )
    assert res.run_status == "REJECT" and res.exit_code == 2
    assert "LineageError" in (res.reject_reason or "")
    assert not (eval2 / "evaluation" / "current.json").exists()


def test_holdout_is_single_use(env) -> None:
    before = (env.eval / "evaluation" / "current.json").read_bytes()
    res = evaluate_release(
        data_root=env.data,
        models_root=env.models,
        evaluation_root=env.eval,
        config=FAST_EVAL,
        run_id="eval_second_attempt",
    )
    assert res.run_status == "REJECT" and "single-use" in (res.reject_reason or "")
    assert (env.eval / "evaluation" / "current.json").read_bytes() == before
    assert not (env.eval / "evaluation" / "runs" / "eval_second_attempt").exists()


# --------------------------------------------------------------- accounting
def test_slice_accounting_in_published_report(env) -> None:
    sl = env.reports["slice_and_error_analysis.json"]
    rep = env.reports["oot_evaluation_report.json"]
    overall = sl["overall_confusion"]
    op = rep["released_model"]["operating_point"]
    assert overall == {k: op[k] for k in ("tp", "fp", "tn", "fn")}
    n_total = rep["oot_rows"]
    assert sum(overall.values()) == n_total
    assert set(sl["slices"]) == {"type", "amount_tier_quartile_of_oot", "step_window"}
    for dim, slices in sl["slices"].items():
        assert sum(s["n_rows"] for s in slices.values()) == n_total, dim
        for k in overall:
            assert sum(s["confusion"][k] for s in slices.values()) == overall[k], (dim, k)
        for s in slices.values():
            assert sum(s["confusion"].values()) == s["n_rows"]
    eb = sl["error_breakdown"]
    assert eb["false_positives"]["count"] == overall["fp"]
    assert eb["false_negatives"]["count"] == overall["fn"]
    assert sum(eb["false_negatives"]["by_type"].values()) == overall["fn"]


def test_check_accounting_detects_violations() -> None:
    good = {"A": {"n_rows": 3, "confusion": {"tp": 1, "fp": 0, "tn": 2, "fn": 0}}}
    overall = {"tp": 1, "fp": 0, "tn": 2, "fn": 0}
    _check_accounting("d", good, overall, 3)
    with pytest.raises(AccountingError):
        _check_accounting("d", good, overall, 4)
    with pytest.raises(AccountingError):
        _check_accounting("d", good, {**overall, "tp": 2}, 3)


def test_slice_analysis_on_small_arrays() -> None:
    y = np.array([1, 0, 0, 1, 0, 1, 0, 0])
    p = np.array([0.9, 0.1, 0.8, 0.2, 0.05, 0.7, 0.3, 0.01])
    amounts = np.arange(1.0, 9.0)
    types = np.array(["A", "A", "B", "B", "A", "B", "A", "B"])
    steps = np.array([1, 1, 2, 2, 3, 3, 4, 4])
    out = slice_and_error_analysis(y, p, amounts, types, steps, COSTS, 0.5)
    assert out["overall_confusion"] == {"tp": 2, "fp": 1, "tn": 4, "fn": 1}
    assert out["error_breakdown"]["false_negatives"]["amount_total"] == 4.0


def test_policy_cost_matches_phase4_threshold_selection() -> None:
    y = np.array([1, 0, 0, 1])
    p = np.array([0.9, 0.8, 0.2, 0.1])
    amounts = np.array([100.0, 50.0, 50.0, 5.0])
    sel = select_threshold(y, p, amounts, COSTS)
    pc = policy_cost(y, p, amounts, COSTS, sel["threshold"])
    assert pc["expected_cost"] == pytest.approx(sel["expected_cost"])
    assert pc["baselines"]["no_model_approve_all"] == pytest.approx(sel["cost_approve_all"])
    assert pc["baselines"]["block_all"] == pytest.approx(sel["cost_block_all"])
    assert pc["labelled_fraud_amount"] == pc["fraud_amount_blocked"] + pc["fraud_amount_passed"]


# --------------------------------------------------------------- baselines / diagnostics
def test_baselines_present_and_lift_consistent(env) -> None:
    b = env.reports["baseline_comparisons.json"]
    rt = b["request_time_only_8_features"]
    assert rt["fit_report"]["n_features"] == 8
    assert rt["fit_report"]["fit_splits"] == ["TRAIN", "VAL_MODEL"]
    assert rt["fit_report"]["calibration_split"] == "VAL_CAL"
    assert rt["fit_report"]["threshold_split"] == "VAL_THRESH"
    rel = b["released_model_28"]["ranking"]["average_precision"]
    lift = b["lift_of_history_features_over_request_time_only"]
    assert lift["average_precision_diff"] == pytest.approx(rel - rt["ranking"]["average_precision"])
    assert b["type_only_diagnostic"]["fit_report"]["n_features"] == 5
    flag = b["simulator_rule_isFlaggedFraud"]
    assert flag["operating_point"]["fp"] == 0  # synthetic flags only mark fraud
    assert flag["operating_point"]["tp"] > 0
    assert b["no_model_reference"]["kind"] == "approve-all"
    ci = env.reports["oot_evaluation_report.json"]["released_model"]["uncertainty"]
    assert "released_28" in ci["average_precision_ci95"]


def test_diagnostic_experiment_is_isolated_and_tagged(env) -> None:
    b = env.reports["baseline_comparisons.json"]
    diag = b["diagnostic_balance_artifact"]
    assert diag["tag"] == DIAGNOSTIC_TAG == "DIAGNOSTIC_ONLY_LEAKAGE_ARTIFACT"
    assert diag["fit_report"]["n_features"] == 28 + len(DIAGNOSTIC_BALANCE_FEATURES)
    assert "diag_balance_artifact" not in b["released_model_28"]
    # released model and the models layer are byte-for-byte untouched
    assert env.bundle.features == FEATURES
    assert not any(f.startswith("diag_") for f in env.bundle.features)
    assert _snapshot(env.models) == env.models_before
    assert _snapshot(env.data) == env.data_before
    run_dir = env.eval / "evaluation" / "runs" / env.result.run_id
    saved = sorted(p.name for p in run_dir.iterdir())
    assert saved == sorted([*REPORT_FILES, "manifest.json"])  # no model files anywhere
    assert not list(env.eval.rglob("*.joblib")) and not list(env.eval.rglob("*.pkl"))


# --------------------------------------------------------------- explainability
def test_feature_importance_report(env) -> None:
    fi = env.reports["feature_importance.json"]
    names = set(FEATURES)
    assert set(fi["permutation"]["by_feature"]) == names
    assert set(fi["gain"]) == set(fi["split"]) == set(fi["tree_shap_mean_abs"]) == names
    assert fi["sample"]["random_state"] == 42
    assert fi["sample"]["positives"] == env.reports["oot_evaluation_report.json"]["oot_positives"]


def test_importance_sample_and_bootstrap_are_deterministic(env) -> None:
    y = (np.arange(1000) % 10 == 0).astype(np.int8)
    a, b = enriched_sample_indices(y, 300), enriched_sample_indices(y, 300)
    np.testing.assert_array_equal(a, b)
    assert int(y[a].sum()) == int(y.sum())
    rng = np.random.default_rng(0)
    s = {"m": rng.random(1000), "r": rng.random(1000)}
    assert bootstrap_average_precision(y, s, reference="m", n_boot=15) == (
        bootstrap_average_precision(y, s, reference="m", n_boot=15)
    )
    X = np.random.default_rng(1).random((60, len(FEATURES))).astype(np.float32)
    yy = (np.arange(60) % 6 == 0).astype(np.int8)
    r1 = feature_importance(
        env.bundle.estimator,
        env.bundle.calibrator,
        FEATURES,
        X,
        yy,
        sample_rows=60,
        n_repeats=1,
    )
    r2 = feature_importance(
        env.bundle.estimator,
        env.bundle.calibrator,
        FEATURES,
        X,
        yy,
        sample_rows=60,
        n_repeats=1,
    )
    assert r1 == r2


# --------------------------------------------------------------- OOT loader
def test_load_oot_test_reads_only_holdout(env) -> None:
    pointer, manifest = load_current_pointer(env.data, "gold")
    rel = next(
        a["root_relative_path"]
        for a in manifest["artifacts"]
        if a["root_relative_path"].endswith(".parquet")
    )
    oot = load_oot_test(
        env.data / rel, FEATURES, expected_rows=manifest["split_row_counts"]["OOT_TEST"]
    )
    assert oot.n_rows == manifest["split_row_counts"]["OOT_TEST"] == 800
    assert oot.X.dtype == np.float32 and oot.X.shape == (800, len(FEATURES))
    assert int(oot.steps.min()) >= 400
    with pytest.raises(OOTDataError):
        load_oot_test(env.data / rel, FEATURES, expected_rows=799)
    with pytest.raises(OOTDataError):
        load_oot_test(env.data / rel, FEATURES, expected_bounds={"min_step": 0, "max_step": 1})
    with pytest.raises(OOTDataError):
        load_oot_test(env.data / rel, (*FEATURES, "not_a_column"))


# --------------------------------------------------------------- atomic publication
def test_publication_pointer_and_manifest(env) -> None:
    pub = env.result.publication
    assert pub and pub.pointer_validated and not pub.error
    pointer, manifest = load_current_pointer(env.eval, "evaluation", root_name=EVAL_ROOT_NAME)
    assert pointer.target_run_id == env.result.run_id
    assert {Path(a["root_relative_path"]).name for a in manifest["artifacts"]} == set(REPORT_FILES)
    assert manifest["model_release_id"] == env.trained.run_id
    assert manifest["upstream_gold_run_id"] == "gold_test_run"
    assert manifest["frozen_threshold"] == env.bundle.threshold


def test_failed_evaluation_never_advances_pointer(env, monkeypatch, tmp_path) -> None:
    def boom(*_a, **_k):
        raise RuntimeError("injected evaluation failure")

    monkeypatch.setattr(ev, "fit_recipe", boom)
    # fresh evaluation root: nothing published at all
    fresh = tmp_path / "fresh_eval"
    fresh.mkdir()
    res = evaluate_release(
        data_root=env.data, models_root=env.models, evaluation_root=fresh, config=FAST_EVAL
    )
    assert res.run_status == "REJECT" and res.exit_code == 1
    assert not (fresh / "evaluation").exists()

    # existing evaluation root: current.json unchanged even when re-evaluation is allowed
    before = (env.eval / "evaluation" / "current.json").read_bytes()
    res2 = evaluate_release(
        data_root=env.data,
        models_root=env.models,
        evaluation_root=env.eval,
        config=FAST_EVAL,
        allow_reevaluation=True,
        run_id="eval_will_fail",
    )
    assert res2.run_status == "REJECT"
    assert (env.eval / "evaluation" / "current.json").read_bytes() == before
    assert not (env.eval / "evaluation" / "runs" / "eval_will_fail").exists()


def test_cost_assumptions_loaded_by_reference(env) -> None:
    rep = env.reports["oot_evaluation_report.json"]
    assert rep["cost_assumptions_sha256"] == sha256_file(COST_ASSUMPTIONS_PATH)
    assert dataclasses.is_dataclass(load_cost_assumptions())

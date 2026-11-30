"""Phase 5 orchestration: one final out-of-time evaluation of the frozen release.

Fail-closed sequence:

1. Resolve the active model release (``current.json`` at the models root) and the
   active Gold run (``gold/current.json``); verify lineage, feature contract,
   frozen-threshold consistency and that cost/feature configs are unchanged.
2. Refuse a second evaluation of the same release (the holdout is single-use)
   unless explicitly allowed.
3. Score the frozen bundle on ``OOT_TEST`` (no refit, no threshold change),
   evaluate baselines/diagnostics, slices and explainability.
4. Publish four JSON reports atomically to ``<evaluation_root>/evaluation/``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import numpy as np

from fraud_risk_platform.evaluation.data import OOTDataError, load_oot_test
from fraud_risk_platform.evaluation.experiments import (
    AMOUNT_FEATURE,
    FittedRecipe,
    feature_importance,
    fit_recipe,
)
from fraud_risk_platform.evaluation.scoring import (
    AccountingError,
    bootstrap_average_precision,
    score_binary_rule,
    score_probabilistic_model,
    slice_and_error_analysis,
)
from fraud_risk_platform.gold.features import DIAGNOSTIC_BALANCE_FEATURES
from fraud_risk_platform.models.bundle import (
    MODELS_ROOT_NAME,
    RELEASES_SUBDIR,
    BundleError,
    InferenceBundle,
    load_bundle,
)
from fraud_risk_platform.models.calibration import CalibrationSupportError
from fraud_risk_platform.models.data import (
    GoldDataError,
    load_gold_training_data,
    resolve_gold,
)
from fraud_risk_platform.models.metrics import prevalence
from fraud_risk_platform.models.policy import (
    COST_ASSUMPTIONS_PATH,
    CostAssumptionError,
    load_cost_assumptions,
)
from fraud_risk_platform.models.registry import (
    FEATURE_REGISTRY_PATH,
    FeatureContractError,
    load_feature_contract,
)
from fraud_risk_platform.models.train import (
    TrainingConfig,
    _check_support,
)
from fraud_risk_platform.storage.publication import (
    ArtifactRecord,
    PointerValidationError,
    PublicationResult,
    load_current_pointer,
    publish_run,
    sha256_file,
)

EVAL_SCHEMA_VERSION: Final[str] = "1.0"
EVAL_ROOT_NAME: Final[str] = "FRP_EVALUATION_ROOT"
EVAL_SUBDIR: Final[str] = "evaluation"
DIAGNOSTIC_TAG: Final[str] = "DIAGNOSTIC_ONLY_LEAKAGE_ARTIFACT"
REPORT_FILES: Final[tuple[str, ...]] = (
    "oot_evaluation_report.json",
    "baseline_comparisons.json",
    "slice_and_error_analysis.json",
    "feature_importance.json",
)

EXIT_COMPLETED: Final[int] = 0
EXIT_INTERNAL_ERROR: Final[int] = 1
EXIT_REJECT: Final[int] = 2
STATUS_COMPLETED: Final[str] = "COMPLETED"
STATUS_REJECT: Final[str] = "REJECT"


class LineageError(RuntimeError):
    """Raised when the model release does not match the active Gold run or configs."""


@dataclass(frozen=True)
class EvaluationConfig:
    n_boot: int = 200
    importance_sample_rows: int = 20000
    permutation_repeats: int = 3
    random_state: int = 42


@dataclass
class EvaluationResult:
    run_id: str
    run_status: str
    exit_code: int = EXIT_COMPLETED
    reject_reason: str | None = None
    model_release_id: str = ""
    gold_run_id: str = ""
    reports: dict = field(default_factory=dict)
    publication: PublicationResult | None = None


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def verify_lineage(
    bundle: InferenceBundle,
    release_id: str,
    release_manifest: dict,
    gold_run_id: str,
    gold_manifest_sha256: str,
    contract_features: tuple[str, ...],
    registry_file: Path,
    cost_file: Path,
) -> None:
    """Raise :class:`LineageError` unless the release matches the active Gold run and configs."""
    meta = bundle.metadata
    lineage = meta.get("lineage", {})
    if meta.get("release_id") != release_id:
        raise LineageError(
            f"bundle release_id {meta.get('release_id')!r} != pointer {release_id!r}"
        )
    if lineage.get("upstream_gold_run_id") != gold_run_id:
        raise LineageError(
            f"Model trained on Gold run {lineage.get('upstream_gold_run_id')!r} "
            f"but active Gold run is {gold_run_id!r}"
        )
    if lineage.get("upstream_gold_manifest_sha256") != gold_manifest_sha256:
        raise LineageError("Gold manifest SHA-256 differs from the one recorded in the model")
    if release_manifest.get("upstream_gold_run_id") != gold_run_id:
        raise LineageError("Release manifest upstream_gold_run_id differs from active Gold run")
    if release_manifest.get("upstream_gold_manifest_sha256") != gold_manifest_sha256:
        raise LineageError("Release manifest Gold hash differs from active Gold manifest")
    if tuple(bundle.features) != tuple(contract_features):
        raise LineageError("Bundle feature list/order differs from the feature registry")
    if float(meta.get("threshold", float("nan"))) != float(bundle.threshold):
        raise LineageError("Frozen threshold in metadata differs from the bundle threshold")
    if meta.get("feature_registry_sha256") != sha256_file(registry_file):
        raise LineageError("Feature registry changed since the model release")
    if meta.get("cost_assumptions_sha256") != sha256_file(cost_file):
        raise LineageError("Cost assumptions changed since the model release")


def _check_not_already_evaluated(evaluation_root: Path, release_id: str) -> None:
    pointer_path = evaluation_root / EVAL_SUBDIR / "current.json"
    if not pointer_path.exists():
        return
    _, manifest = load_current_pointer(evaluation_root, EVAL_SUBDIR, root_name=EVAL_ROOT_NAME)
    if manifest.get("model_release_id") == release_id:
        raise LineageError(
            f"OOT_TEST was already evaluated for release {release_id} "
            f"(evaluation run {manifest.get('run_id')}); the holdout is single-use. "
            "Pass allow_reevaluation=True only for a documented reason."
        )


def _lift(primary: dict, other: dict) -> dict:
    def g(d, *path):
        for k in path:
            d = d[k]
        return d

    return {
        "average_precision_diff": g(primary, "ranking", "average_precision")
        - g(other, "ranking", "average_precision"),
        "roc_auc_diff": g(primary, "ranking", "roc_auc") - g(other, "ranking", "roc_auc"),
        "expected_cost_diff": g(primary, "policy_simulation", "expected_cost")
        - g(other, "policy_simulation", "expected_cost"),
        "recall_diff": g(primary, "operating_point", "recall")
        - g(other, "operating_point", "recall"),
        "precision_diff": g(primary, "operating_point", "precision")
        - g(other, "operating_point", "precision"),
    }


def evaluate_release(
    *,
    data_root: Path,
    models_root: Path,
    evaluation_root: Path,
    staging_root: Path | None = None,
    run_id: str | None = None,
    config: EvaluationConfig | None = None,
    registry_path: Path | None = None,
    cost_path: Path | None = None,
    allow_reevaluation: bool = False,
    publish: bool = True,
) -> EvaluationResult:
    """Run the single final evaluation of the active model release."""
    cfg = config or EvaluationConfig()
    data_root, models_root = Path(data_root), Path(models_root)
    evaluation_root = Path(evaluation_root)
    run_id = run_id or f"eval_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    registry_file = Path(registry_path) if registry_path else FEATURE_REGISTRY_PATH
    cost_file = Path(cost_path) if cost_path else COST_ASSUMPTIONS_PATH

    temp_staging: Path | None = None
    if staging_root is not None:
        run_staging = Path(staging_root) / run_id
    else:
        temp_staging = Path(tempfile.mkdtemp(prefix=f"frp_eval_{run_id}_"))
        run_staging = temp_staging / "out"
    run_staging.mkdir(parents=True, exist_ok=True)

    release_id = gold_id = ""
    try:
        # 1. Strict pointer & lineage verification (fail closed).
        pointer, release_manifest = load_current_pointer(
            models_root, RELEASES_SUBDIR, root_name=MODELS_ROOT_NAME
        )
        release_id = pointer.target_run_id
        bundle = load_bundle(models_root)
        parquet_path, gold_id, gold_sha, gold_manifest, gold_meta = resolve_gold(data_root)
        contract = load_feature_contract(registry_file)
        costs = load_cost_assumptions(cost_file)
        verify_lineage(
            bundle,
            release_id,
            release_manifest,
            gold_id,
            gold_sha,
            contract.features,
            registry_file,
            cost_file,
        )
        if not allow_reevaluation:
            _check_not_already_evaluated(evaluation_root, release_id)

        released_cfg = TrainingConfig(**bundle.metadata["training_config"])
        union = (*contract.features, *DIAGNOSTIC_BALANCE_FEATURES)
        if set(DIAGNOSTIC_BALANCE_FEATURES) != set(contract.diagnostic_features):
            raise FeatureContractError("Gold diagnostic columns differ from the registry")
        type_only = tuple(f for f in contract.approved_baseline if f.startswith("is_type_"))
        if AMOUNT_FEATURE not in contract.features or not type_only:
            raise FeatureContractError("Registry lacks amount_log1p or type flags for baselines")

        # 2. Read OOT_TEST once (projection only); train splits for baselines (OOT never loaded).
        boundaries = gold_meta.get("split_boundaries", {}).get("OOT_TEST")
        oot = load_oot_test(
            parquet_path,
            union,
            expected_rows=gold_manifest.get("split_row_counts", {}).get("OOT_TEST"),
            expected_bounds=boundaries,
        )
        train_data = load_gold_training_data(data_root, union)
        _check_support(train_data)
        train_prev = prevalence(train_data.splits["TRAIN"].y)
        y = oot.y

        # 3. Primary evaluation: frozen bundle, frozen threshold, no refit.
        X_main = oot.columns(bundle.features)
        p_main = bundle.predict_proba(X_main)
        primary = score_probabilistic_model(
            y, p_main, oot.amount, costs, bundle.threshold, train_prevalence=train_prev
        )

        # 4. Baselines & diagnostics (fit on TRAIN/VAL_* only; never saved).
        recipes: dict[str, FittedRecipe] = {
            "request_time_only_8": fit_recipe(
                "request_time_only_8", train_data, contract.approved_baseline, released_cfg, costs
            ),
            "type_only_diagnostic": fit_recipe(
                "type_only_diagnostic", train_data, type_only, released_cfg, costs
            ),
            "diag_balance_artifact": fit_recipe(
                "diag_balance_artifact", train_data, union, released_cfg, costs
            ),
        }
        scores = {"released_28": p_main}
        baseline_blocks: dict[str, dict] = {}
        for name, rec in recipes.items():
            p = rec.predict_calibrated(oot.X, union)
            scores[name] = p
            block = score_probabilistic_model(
                y, p, oot.amount, costs, rec.threshold, train_prevalence=train_prev
            )
            block["fit_report"] = rec.fit_report
            baseline_blocks[name] = block
        flag_block = score_binary_rule(y, oot.flag, oot.amount, costs)
        scores["isFlaggedFraud_rule"] = oot.flag.astype(np.float64)
        diag_block = baseline_blocks.pop("diag_balance_artifact")
        diag_block["tag"] = DIAGNOSTIC_TAG
        diag_block["warning"] = (
            "Includes diag_* balance features excluded by ADR-0004/ADR-0010. Explains simulator "
            "artifacts only; never an approved model, never saved or published as a release."
        )

        boot = bootstrap_average_precision(
            y, scores, reference="released_28", n_boot=cfg.n_boot, seed=cfg.random_state
        )
        primary["uncertainty"] = boot

        # 5. Slices/errors and explainability for the released model.
        slices = slice_and_error_analysis(
            y, p_main, oot.amount, oot.types, oot.steps, costs, bundle.threshold
        )
        importance = feature_importance(
            bundle.estimator,
            bundle.calibrator,
            bundle.features,
            X_main,
            y,
            sample_rows=cfg.importance_sample_rows,
            n_repeats=cfg.permutation_repeats,
            seed=cfg.random_state,
        )

        # 6. Reports.
        header = {
            "evaluation_schema_version": EVAL_SCHEMA_VERSION,
            "evaluation_run_id": run_id,
            "created_at_utc": datetime.now(UTC).isoformat(),
            "model_release_id": release_id,
            "model_manifest_sha256": pointer.manifest_sha256,
            "selected_model": bundle.metadata.get("selected_model"),
            "upstream_gold_run_id": gold_id,
            "upstream_gold_manifest_sha256": gold_sha,
            "feature_registry_sha256": sha256_file(registry_file),
            "cost_assumptions_sha256": sha256_file(cost_file),
            "split": "OOT_TEST",
        }
        oot_report = {
            **header,
            "frozen": {
                "threshold": float(bundle.threshold),
                "threshold_source": "model release (selected on VAL_THRESH); not re-tuned",
                "refit_or_recalibrated_on_oot": False,
            },
            "oot_rows": oot.n_rows,
            "oot_positives": int(y.sum()),
            "oot_step_range": [int(oot.steps.min()), int(oot.steps.max())],
            "train_prevalence_reference": train_prev,
            "metric_categories": {
                "measured": ["ranking", "probability", "reliability_bins", "operating_point"],
                "simulated_policy": ["policy_simulation"],
                "estimated_cost": ["policy_simulation.components", "cost_sensitivity"],
            },
            "simulation_label": "ILLUSTRATIVE_COST_SIMULATION",
            "released_model": primary,
        }
        baselines_report = {
            **header,
            "released_model_28": {
                k: primary[k] for k in ("ranking", "operating_point", "policy_simulation")
            },
            "simulator_rule_isFlaggedFraud": flag_block,
            "request_time_only_8_features": baseline_blocks["request_time_only_8"],
            "type_only_diagnostic": baseline_blocks["type_only_diagnostic"],
            "no_model_reference": {
                "kind": "approve-all",
                "expected_cost": primary["policy_simulation"]["baselines"]["no_model_approve_all"],
                "block_all_expected_cost": primary["policy_simulation"]["baselines"]["block_all"],
            },
            "lift_of_history_features_over_request_time_only": _lift(
                primary, baseline_blocks["request_time_only_8"]
            ),
            "diagnostic_balance_artifact": diag_block,
            "diagnostic_balance_artifact_vs_released": _lift(diag_block, primary),
        }
        slices_report = {**header, **slices}
        importance_report = {**header, **importance}
        reports = {
            "oot_evaluation_report.json": oot_report,
            "baseline_comparisons.json": baselines_report,
            "slice_and_error_analysis.json": slices_report,
            "feature_importance.json": importance_report,
        }
        result = EvaluationResult(
            run_id=run_id,
            run_status=STATUS_COMPLETED,
            model_release_id=release_id,
            gold_run_id=gold_id,
            reports=reports,
        )

        # 7. Atomic publication.
        if publish:
            artifacts = []
            for fname, payload in reports.items():
                fpath = run_staging / fname
                fpath.write_text(
                    json.dumps(_json_safe(payload), indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                artifacts.append(
                    ArtifactRecord(
                        root=EVAL_ROOT_NAME,
                        root_relative_path=fname,
                        byte_size=fpath.stat().st_size,
                        sha256=sha256_file(fpath),
                    )
                )
            publication = publish_run(
                run_id=run_id,
                root=EVAL_ROOT_NAME,
                root_path=evaluation_root,
                staging_dir=run_staging,
                artifacts=artifacts,
                manifest_extra={
                    "layer": "evaluation",
                    "schema_version": EVAL_SCHEMA_VERSION,
                    "run_status": STATUS_COMPLETED,
                    "model_release_id": release_id,
                    "model_manifest_sha256": pointer.manifest_sha256,
                    "upstream_gold_run_id": gold_id,
                    "upstream_gold_manifest_sha256": gold_sha,
                    "frozen_threshold": float(bundle.threshold),
                    "oot_rows": oot.n_rows,
                    "simulation_label": "ILLUSTRATIVE_COST_SIMULATION",
                },
                product_subdir=EVAL_SUBDIR,
            )
            result.publication = publication
            if publication.error or not publication.pointer_validated:
                result.run_status = STATUS_REJECT
                result.exit_code = EXIT_INTERNAL_ERROR
                result.reject_reason = f"Evaluation publication failed: {publication.error}"
        return result

    except (
        PointerValidationError,
        LineageError,
        BundleError,
        GoldDataError,
        OOTDataError,
        FeatureContractError,
        CostAssumptionError,
        CalibrationSupportError,
        AccountingError,
    ) as exc:
        return EvaluationResult(
            run_id=run_id,
            run_status=STATUS_REJECT,
            exit_code=EXIT_REJECT,
            reject_reason=f"{type(exc).__name__}: {exc}",
            model_release_id=release_id,
            gold_run_id=gold_id,
        )
    except Exception as exc:  # noqa: BLE001 - fail closed on any systemic error
        return EvaluationResult(
            run_id=run_id,
            run_status=STATUS_REJECT,
            exit_code=EXIT_INTERNAL_ERROR,
            reject_reason=f"Internal error during evaluation: {exc}",
            model_release_id=release_id,
            gold_run_id=gold_id,
        )
    finally:
        if temp_staging is not None and temp_staging.exists():
            shutil.rmtree(temp_staging, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    """CLI: ``python -m fraud_risk_platform.evaluation.evaluate``."""
    parser = argparse.ArgumentParser(description="Phase 5: final OOT_TEST evaluation")
    parser.add_argument("--data-root", default=os.environ.get("FRP_DATA_ROOT"))
    parser.add_argument("--models-root", default=os.environ.get("FRP_MODELS_ROOT"))
    parser.add_argument(
        "--evaluation-root",
        default=os.environ.get("FRP_EVALUATION_ROOT") or os.environ.get("FRP_EVIDENCE_ROOT"),
        help="Root for evaluation/runs/<id> and evaluation/current.json",
    )
    parser.add_argument(
        "--staging-root", default="/content/staging" if Path("/content").exists() else None
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument(
        "--allow-reevaluation",
        action="store_true",
        help="Permit a second OOT_TEST evaluation of an already-evaluated release",
    )
    args = parser.parse_args(argv)

    if not (args.data_root and args.models_root and args.evaluation_root):
        print(
            "ERROR: --data-root, --models-root and --evaluation-root (or FRP_* env) required.",
            file=sys.stderr,
        )
        return EXIT_INTERNAL_ERROR

    result = evaluate_release(
        data_root=Path(args.data_root),
        models_root=Path(args.models_root),
        evaluation_root=Path(args.evaluation_root),
        staging_root=Path(args.staging_root) if args.staging_root else None,
        run_id=args.run_id,
        config=EvaluationConfig(n_boot=args.n_boot),
        allow_reevaluation=args.allow_reevaluation,
    )
    pub = result.publication
    summary = {
        "run_id": result.run_id,
        "run_status": result.run_status,
        "reject_reason": result.reject_reason,
        "model_release_id": result.model_release_id,
        "upstream_gold_run_id": result.gold_run_id,
        "manifest_path": pub.manifest_path if pub else None,
        "manifest_sha256": pub.manifest_sha256 if pub else None,
        "pointer_validated": pub.pointer_validated if pub else False,
    }
    print(json.dumps(summary, indent=2))
    return result.exit_code


if __name__ == "__main__":
    sys.exit(main())

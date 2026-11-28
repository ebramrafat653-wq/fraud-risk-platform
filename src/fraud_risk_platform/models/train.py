"""Phase 4 training pipeline: models, calibration, cost-sensitive threshold, publication.

Protocol (§10.2, §10.3, §10.6, §11.3):

1. Resolve Gold strictly via ``gold/current.json``; load only ``TRAIN``,
   ``VAL_MODEL``, ``VAL_CAL``, ``VAL_THRESH`` (``OOT_TEST`` is never read).
2. Fit candidates (logistic-regression baseline, LightGBM) on ``TRAIN``; select
   the winner on ``VAL_MODEL`` by uncalibrated PR-AUC (then ROC-AUC).
3. Refit the winner on ``TRAIN + VAL_MODEL`` with the frozen recipe (LightGBM
   uses the early-stopping iteration chosen on ``VAL_MODEL``).
4. Fit the calibrator on ``VAL_CAL`` predictions only.
5. Choose the cost-minimising threshold on calibrated ``VAL_THRESH`` only.
6. Publish the frozen bundle atomically to ``<models_root>/current.json``.

Any failure returns a REJECT result *before* publication, so the previous
``current.json`` is never touched.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import duckdb
import joblib
import lightgbm as lgb
import numpy as np
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fraud_risk_platform.models.bundle import (
    BUNDLE_FILENAME,
    METADATA_FILENAME,
    MODELS_ROOT_NAME,
    RELEASES_SUBDIR,
    InferenceBundle,
    save_bundle,
)
from fraud_risk_platform.models.calibration import CalibrationSupportError, fit_calibrator
from fraud_risk_platform.models.data import (
    FINAL_HOLDOUT_SPLIT,
    GoldDataError,
    GoldTrainingData,
    load_gold_training_data,
)
from fraud_risk_platform.models.metrics import (
    prevalence,
    probability_metrics,
    ranking_metrics,
)
from fraud_risk_platform.models.policy import (
    COST_ASSUMPTIONS_PATH,
    CostAssumptionError,
    load_cost_assumptions,
    threshold_report,
)
from fraud_risk_platform.models.registry import (
    FEATURE_REGISTRY_PATH,
    REQUIRED_LINEAGE_FEATURE,
    FeatureContractError,
    load_feature_contract,
)
from fraud_risk_platform.storage.publication import (
    ArtifactRecord,
    PointerValidationError,
    PublicationResult,
    publish_run,
    sha256_file,
)

MODEL_SCHEMA_VERSION: Final[str] = "1.0"
CANDIDATE_ORDER: Final[tuple[str, ...]] = ("logistic_regression", "lightgbm")
MIN_POSITIVES: Final[dict[str, int]] = {
    "TRAIN": 100,
    "VAL_MODEL": 50,
    "VAL_CAL": 50,
    "VAL_THRESH": 50,
}

EXIT_COMPLETED: Final[int] = 0
EXIT_INTERNAL_ERROR: Final[int] = 1
EXIT_REJECT: Final[int] = 2
STATUS_COMPLETED: Final[str] = "COMPLETED"
STATUS_REJECT: Final[str] = "REJECT"


@dataclass(frozen=True)
class TrainingConfig:
    """Frozen modelling recipe; recorded verbatim in the bundle metadata."""

    random_state: int = 42
    n_jobs: int = -1
    refit_on_train_plus_val_model: bool = True
    lr_max_iter: int = 300
    lgbm_max_estimators: int = 2000
    lgbm_learning_rate: float = 0.05
    lgbm_num_leaves: int = 63
    lgbm_min_child_samples: int = 100
    lgbm_subsample: float = 0.8
    lgbm_colsample_bytree: float = 0.8
    lgbm_reg_lambda: float = 1.0
    lgbm_early_stopping_rounds: int = 50
    calibration_folds: int = 5


@dataclass
class TrainingResult:
    run_id: str
    run_status: str
    exit_code: int = EXIT_COMPLETED
    reject_reason: str | None = None
    selected_model: str = ""
    threshold: float | None = None
    upstream_gold_run_id: str = ""
    metadata: dict = field(default_factory=dict)
    bundle: InferenceBundle | None = None
    publication: PublicationResult | None = None


def _make_logistic_regression(cfg: TrainingConfig) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=cfg.lr_max_iter,
                    solver="lbfgs",
                    random_state=cfg.random_state,
                ),
            ),
        ]
    )


def _make_lightgbm(cfg: TrainingConfig, n_estimators: int) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="binary",
        metric="average_precision",
        n_estimators=n_estimators,
        learning_rate=cfg.lgbm_learning_rate,
        num_leaves=cfg.lgbm_num_leaves,
        min_child_samples=cfg.lgbm_min_child_samples,
        subsample=cfg.lgbm_subsample,
        subsample_freq=1,
        colsample_bytree=cfg.lgbm_colsample_bytree,
        reg_lambda=cfg.lgbm_reg_lambda,
        random_state=cfg.random_state,
        deterministic=True,
        force_row_wise=True,
        n_jobs=cfg.n_jobs,
        verbosity=-1,
    )


def _check_support(data: GoldTrainingData) -> None:
    """Numeric positive-class support floors (§10.3); never fall back to random splits."""
    for split, floor in MIN_POSITIVES.items():
        sd = data.splits.get(split)
        if sd is None:
            raise GoldDataError(f"Required split {split} was not loaded")
        if sd.n_positive < floor:
            raise GoldDataError(
                f"Split {split} has {sd.n_positive} positives; support floor is {floor}"
            )
    if FINAL_HOLDOUT_SPLIT in data.splits:
        raise GoldDataError("OOT_TEST must not be loaded during Phase 4")


def _check_registry_matches_gold(features: tuple[str, ...], gold_meta: dict) -> None:
    if not gold_meta:
        return
    expected = tuple(gold_meta.get("approved_baseline_predictors", [])) + tuple(
        gold_meta.get("point_in_time_history_features", [])
    )
    if expected and expected != features:
        raise GoldDataError("Feature registry predictor list differs from Gold feature_metadata")


def _fit_candidates(
    data: GoldTrainingData, cfg: TrainingConfig
) -> tuple[dict[str, dict], dict[str, int]]:
    """Fit every candidate on TRAIN; score uncalibrated on VAL_MODEL."""
    tr, vm = data.splits["TRAIN"], data.splits["VAL_MODEL"]
    metrics: dict[str, dict] = {}
    extras: dict[str, int] = {}

    lr = _make_logistic_regression(cfg).fit(tr.X, tr.y)
    metrics["logistic_regression"] = ranking_metrics(vm.y, lr.predict_proba(vm.X)[:, 1])

    gbm = _make_lightgbm(cfg, cfg.lgbm_max_estimators)
    gbm.fit(
        tr.X,
        tr.y,
        eval_X=vm.X,
        eval_y=vm.y,
        callbacks=[
            lgb.early_stopping(
                cfg.lgbm_early_stopping_rounds, first_metric_only=True, verbose=False
            )
        ],
    )
    best_iter = int(gbm.best_iteration_ or cfg.lgbm_max_estimators)
    extras["lightgbm_best_iteration"] = best_iter
    metrics["lightgbm"] = ranking_metrics(vm.y, gbm.predict_proba(vm.X)[:, 1])
    return metrics, extras


def _select_winner(candidate_metrics: dict[str, dict]) -> str:
    def key(name: str) -> tuple:
        m = candidate_metrics[name]
        ap = m["average_precision"] if m["average_precision"] is not None else -1.0
        auc = m["roc_auc"] if m["roc_auc"] is not None else -1.0
        return (-ap, -auc, CANDIDATE_ORDER.index(name))

    return min(candidate_metrics, key=key)


def _refit_winner(name: str, data: GoldTrainingData, cfg: TrainingConfig, best_iter: int):
    tr, vm = data.splits["TRAIN"], data.splits["VAL_MODEL"]
    if cfg.refit_on_train_plus_val_model:
        X = np.concatenate([tr.X, vm.X], axis=0)
        y = np.concatenate([tr.y, vm.y], axis=0)
    else:
        X, y = tr.X, tr.y
    if name == "logistic_regression":
        return _make_logistic_regression(cfg).fit(X, y)
    return _make_lightgbm(cfg, best_iter).fit(X, y)


def _library_versions() -> dict:
    return {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "lightgbm": lgb.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
        "duckdb": duckdb.__version__,
    }


def _reject(run_id: str, reason: str, code: int, upstream: str = "") -> TrainingResult:
    return TrainingResult(
        run_id=run_id,
        run_status=STATUS_REJECT,
        exit_code=code,
        reject_reason=reason,
        upstream_gold_run_id=upstream,
    )


def train_models(
    *,
    data_root: Path,
    models_root: Path,
    staging_root: Path | None = None,
    run_id: str | None = None,
    config: TrainingConfig | None = None,
    registry_path: Path | None = None,
    cost_path: Path | None = None,
    publish: bool = True,
) -> TrainingResult:
    """Run the full Phase 4 protocol and (optionally) publish the model release."""
    cfg = config or TrainingConfig()
    data_root, models_root = Path(data_root), Path(models_root)
    run_id = (
        run_id or f"model_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    )
    registry_file = Path(registry_path) if registry_path else FEATURE_REGISTRY_PATH
    cost_file = Path(cost_path) if cost_path else COST_ASSUMPTIONS_PATH

    temp_staging: Path | None = None
    if staging_root is not None:
        run_staging = Path(staging_root) / run_id
        run_staging.mkdir(parents=True, exist_ok=True)
    else:
        temp_staging = Path(tempfile.mkdtemp(prefix=f"frp_model_{run_id}_"))
        run_staging = temp_staging / "out"
        run_staging.mkdir(parents=True, exist_ok=True)

    upstream = ""
    try:
        contract = load_feature_contract(registry_file)
        costs = load_cost_assumptions(cost_file)
        if REQUIRED_LINEAGE_FEATURE not in contract.features:
            raise FeatureContractError(f"{REQUIRED_LINEAGE_FEATURE} required for cost simulation")

        data = load_gold_training_data(data_root, contract.features)
        upstream = data.gold_run_id
        _check_support(data)
        _check_registry_matches_gold(contract.features, data.gold_feature_metadata)

        tr, vm = data.splits["TRAIN"], data.splits["VAL_MODEL"]
        vc, vt = data.splits["VAL_CAL"], data.splits["VAL_THRESH"]
        train_prevalence = prevalence(tr.y)

        # 2. Candidates on TRAIN, selection on VAL_MODEL.
        candidate_metrics, extras = _fit_candidates(data, cfg)
        winner = _select_winner(candidate_metrics)
        best_iter = extras["lightgbm_best_iteration"]

        # 3. Refit frozen recipe on TRAIN + VAL_MODEL.
        estimator = _refit_winner(winner, data, cfg, best_iter)

        # 4. Calibrator on VAL_CAL only.
        raw_cal = estimator.predict_proba(vc.X)[:, 1]
        calibration = fit_calibrator(
            raw_cal, vc.y, random_state=cfg.random_state, n_folds=cfg.calibration_folds
        )
        calibrator = calibration.calibrator

        # 5. Threshold on calibrated VAL_THRESH only.
        raw_thr = estimator.predict_proba(vt.X)[:, 1]
        cal_thr = calibrator.predict(raw_thr)
        amount_idx = contract.features.index(REQUIRED_LINEAGE_FEATURE)
        amounts = np.expm1(vt.X[:, amount_idx].astype(np.float64))
        thr_report = threshold_report(vt.y, cal_thr, amounts, costs)
        threshold = float(thr_report["primary"]["threshold"])

        meta = data.gold_feature_metadata
        metadata = {
            "model_schema_version": MODEL_SCHEMA_VERSION,
            "release_id": run_id,
            "created_at_utc": datetime.now(UTC).isoformat(),
            "selected_model": winner,
            "features": list(contract.features),
            "feature_count": len(contract.features),
            "feature_registry_version": contract.registry_version,
            "feature_registry_sha256": sha256_file(registry_file),
            "excluded_diagnostic_features": sorted(contract.diagnostic_features),
            "forbidden_columns": sorted(contract.forbidden_columns),
            "threshold": threshold,
            "threshold_semantics": "block/flag when calibrated probability >= threshold",
            "lineage": {
                "upstream_gold_run_id": data.gold_run_id,
                "upstream_gold_manifest_sha256": data.gold_manifest_sha256,
                "gold_schema_version": data.gold_manifest.get("schema_version"),
                "gold_row_count": data.gold_manifest.get("gold_row_count"),
                "upstream_silver_run_id": data.gold_manifest.get("upstream_silver_run_id"),
                "upstream_silver_manifest_sha256": data.gold_manifest.get(
                    "upstream_silver_manifest_sha256"
                ),
            },
            "split_discipline": {
                "oot_test_accessed": False,
                "splits_loaded": list(data.splits),
                "split_boundaries": meta.get("split_boundaries", {}),
                "split_row_counts": {k: v.n_rows for k, v in data.splits.items()},
                "split_positive_counts": {k: v.n_positive for k, v in data.splits.items()},
                "split_prevalence": {k: prevalence(v.y) for k, v in data.splits.items()},
                "train_prevalence_reference": train_prevalence,
            },
            "training_config": asdict(cfg),
            "candidates_val_model_uncalibrated": candidate_metrics,
            "lightgbm_best_iteration": best_iter,
            "selection_rule": "max VAL_MODEL average precision, tie-break ROC-AUC, then order",
            "refit_on_train_plus_val_model": cfg.refit_on_train_plus_val_model,
            "calibration": {
                **calibration.report,
                "fitted_on_split": "VAL_CAL",
                "split_boundaries": meta.get("split_boundaries", {}).get("VAL_CAL"),
            },
            "val_thresh_uncalibrated": {
                "ranking": ranking_metrics(vt.y, raw_thr),
                "probability": probability_metrics(
                    vt.y, raw_thr, reference_prevalence=train_prevalence
                ),
            },
            "val_thresh_calibrated": {
                "ranking": ranking_metrics(vt.y, cal_thr),
                "probability": probability_metrics(
                    vt.y, cal_thr, reference_prevalence=train_prevalence
                ),
            },
            "threshold_selection": thr_report,
            "cost_assumptions_sha256": sha256_file(cost_file),
            "cost_assumptions": {
                k: v for k, v in asdict(costs).items() if k != "sensitivity_multipliers"
            },
            "diagnostic_baselines": "Deferred to Phase 5 evaluation (isFlaggedFraud, type-only).",
            "library_versions": _library_versions(),
        }
        bundle = InferenceBundle(
            features=contract.features,
            estimator=estimator,
            calibrator=calibrator,
            threshold=threshold,
            metadata=metadata,
        )
        result = TrainingResult(
            run_id=run_id,
            run_status=STATUS_COMPLETED,
            selected_model=winner,
            threshold=threshold,
            upstream_gold_run_id=data.gold_run_id,
            metadata=metadata,
            bundle=bundle,
        )
        del data, tr, vm, vc, vt

        # 6. Atomic publication (only reached when every check above passed).
        if publish:
            bundle_path, meta_path = save_bundle(bundle, run_staging)
            artifacts = [
                ArtifactRecord(
                    root=MODELS_ROOT_NAME,
                    root_relative_path=BUNDLE_FILENAME,
                    byte_size=bundle_path.stat().st_size,
                    sha256=sha256_file(bundle_path),
                ),
                ArtifactRecord(
                    root=MODELS_ROOT_NAME,
                    root_relative_path=METADATA_FILENAME,
                    byte_size=meta_path.stat().st_size,
                    sha256=sha256_file(meta_path),
                ),
            ]
            publication = publish_run(
                run_id=run_id,
                root=MODELS_ROOT_NAME,
                root_path=models_root,
                staging_dir=run_staging,
                artifacts=artifacts,
                manifest_extra={
                    "layer": "models",
                    "schema_version": MODEL_SCHEMA_VERSION,
                    "run_status": STATUS_COMPLETED,
                    "selected_model": winner,
                    "threshold": threshold,
                    "feature_count": len(contract.features),
                    "upstream_gold_run_id": result.upstream_gold_run_id,
                    "upstream_gold_manifest_sha256": metadata["lineage"][
                        "upstream_gold_manifest_sha256"
                    ],
                    "simulation_label": thr_report["simulation_label"],
                },
                product_subdir=RELEASES_SUBDIR,
            )
            result.publication = publication
            if publication.error or not publication.pointer_validated:
                result.run_status = STATUS_REJECT
                result.exit_code = EXIT_INTERNAL_ERROR
                result.reject_reason = f"Model publication failed: {publication.error}"
        return result

    except (
        PointerValidationError,
        FeatureContractError,
        GoldDataError,
        CalibrationSupportError,
        CostAssumptionError,
    ) as exc:
        return _reject(run_id, f"{type(exc).__name__}: {exc}", EXIT_REJECT, upstream)
    except Exception as exc:  # noqa: BLE001 - fail closed on any systemic error
        return _reject(
            run_id, f"Internal error during training: {exc}", EXIT_INTERNAL_ERROR, upstream
        )
    finally:
        if temp_staging is not None and temp_staging.exists():
            shutil.rmtree(temp_staging, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    """CLI: ``python -m fraud_risk_platform.models.train``."""
    parser = argparse.ArgumentParser(description="Phase 4: train, calibrate and publish a model")
    parser.add_argument("--data-root", default=os.environ.get("FRP_DATA_ROOT"))
    parser.add_argument("--models-root", default=os.environ.get("FRP_MODELS_ROOT"))
    parser.add_argument(
        "--staging-root",
        default="/content/staging" if Path("/content").exists() else None,
        help="Fast local staging directory (session disk, never Drive)",
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args(argv)

    if not args.data_root or not args.models_root:
        print(
            "ERROR: --data-root/FRP_DATA_ROOT and --models-root/FRP_MODELS_ROOT required.",
            file=sys.stderr,
        )
        return EXIT_INTERNAL_ERROR

    result = train_models(
        data_root=Path(args.data_root),
        models_root=Path(args.models_root),
        staging_root=Path(args.staging_root) if args.staging_root else None,
        run_id=args.run_id,
        config=TrainingConfig(random_state=args.random_state, n_jobs=args.n_jobs),
    )
    pub = result.publication
    summary = {
        "run_id": result.run_id,
        "run_status": result.run_status,
        "reject_reason": result.reject_reason,
        "selected_model": result.selected_model,
        "threshold": result.threshold,
        "upstream_gold_run_id": result.upstream_gold_run_id,
        "manifest_path": pub.manifest_path if pub else None,
        "manifest_sha256": pub.manifest_sha256 if pub else None,
        "pointer_validated": pub.pointer_validated if pub else False,
    }
    print(json.dumps(summary, indent=2))
    return result.exit_code


if __name__ == "__main__":
    sys.exit(main())

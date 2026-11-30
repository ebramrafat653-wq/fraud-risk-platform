"""Population Stability Index (PSI), alert-rate, and prevalence drift monitoring.

Loads Gold splits memory-safely via DuckDB column projection (``float32``),
verifies active model-to-Gold lineage fail-closed, computes PSI across all 28
active features using reference-split quantile edges, scores calibrated
probabilities in memory-safe chunks, and reports score PSI, alert-rate shift,
and label prevalence drift.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import duckdb
import numpy as np

from fraud_risk_platform.models.bundle import (
    MODELS_ROOT_NAME,
    RELEASES_SUBDIR,
    InferenceBundle,
    load_bundle,
)
from fraud_risk_platform.models.data import resolve_gold
from fraud_risk_platform.models.registry import FEATURE_REGISTRY_PATH, load_feature_contract
from fraud_risk_platform.storage.publication import load_current_pointer

PSI_WARN_THRESHOLD: Final[float] = 0.10
PSI_ALERT_THRESHOLD: Final[float] = 0.25
DRIFT_SCHEMA_VERSION: Final[str] = "1.0"
VALID_SPLITS: Final[frozenset[str]] = frozenset(
    {"TRAIN", "VAL_MODEL", "VAL_CAL", "VAL_THRESH", "OOT_TEST"}
)
_SEVERITY_RANK: Final[dict[str, int]] = {"OK": 0, "WARN": 1, "ALERT": 2}


class DriftError(RuntimeError):
    """Raised when drift monitoring fails lineage, split, or data validation."""


def classify_psi(psi: float) -> str:
    """Classify PSI severity: OK (< 0.10), WARN ([0.10, 0.25)), ALERT (>= 0.25)."""
    if not math.isfinite(psi) or psi < 0.0:
        raise DriftError(f"Invalid PSI value: {psi}")
    if psi < PSI_WARN_THRESHOLD:
        return "OK"
    if psi < PSI_ALERT_THRESHOLD:
        return "WARN"
    return "ALERT"


def compute_psi(
    reference: np.ndarray,
    target: np.ndarray,
    *,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> dict:
    """Compute Population Stability Index using ``reference`` quantile bin edges.

    Missing values (``NaN``) are tracked in a dedicated missing bin when present
    in either distribution so cold-start missingness shifts are captured.
    """
    ref = np.asarray(reference, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    if ref.size == 0 or tgt.size == 0:
        raise DriftError("Reference and target arrays must be non-empty for PSI computation")

    ref_nan = np.isnan(ref)
    tgt_nan = np.isnan(tgt)
    ref_valid = ref[~ref_nan]
    tgt_valid = tgt[~tgt_nan]

    ref_counts: list[int] = []
    tgt_counts: list[int] = []

    if ref_valid.size > 0:
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        raw_edges = np.quantile(ref_valid, quantiles)
        interior_edges = np.unique(raw_edges[1:-1])
        n_value_bins = int(interior_edges.size + 1)
        ref_idx = np.searchsorted(interior_edges, ref_valid, side="right")
        tgt_idx = np.searchsorted(interior_edges, tgt_valid, side="right")
        ref_counts.extend(np.bincount(ref_idx, minlength=n_value_bins).tolist())
        tgt_counts.extend(np.bincount(tgt_idx, minlength=n_value_bins).tolist())
    elif tgt_valid.size > 0:
        ref_counts.append(0)
        tgt_counts.append(int(tgt_valid.size))

    has_missing = bool(ref_nan.any() or tgt_nan.any())
    if has_missing:
        ref_counts.append(int(ref_nan.sum()))
        tgt_counts.append(int(tgt_nan.sum()))

    ref_prop = np.asarray(ref_counts, dtype=np.float64) / float(ref.size)
    tgt_prop = np.asarray(tgt_counts, dtype=np.float64) / float(tgt.size)
    ref_safe = np.clip(ref_prop, eps, None)
    tgt_safe = np.clip(tgt_prop, eps, None)
    psi_val = float(np.sum((tgt_safe - ref_safe) * np.log(tgt_safe / ref_safe)))
    psi_val = max(psi_val, 0.0)

    ref_null_rate = float(ref_nan.mean())
    tgt_null_rate = float(tgt_nan.mean())
    return {
        "psi": psi_val,
        "severity": classify_psi(psi_val),
        "n_bins_used": len(ref_counts),
        "includes_missing_bin": has_missing,
        "ref_null_rate": ref_null_rate,
        "target_null_rate": tgt_null_rate,
        "null_rate_delta": tgt_null_rate - ref_null_rate,
    }


def _lit(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _load_split_projection(
    parquet_path: Path,
    features: tuple[str, ...],
    split: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Load one Gold split with DuckDB column projection (``float32`` features + ``int8`` label)."""
    if split not in VALID_SPLITS:
        raise DriftError(f"Unknown split {split!r}; expected one of {sorted(VALID_SPLITS)}")
    path_str = str(Path(parquet_path).resolve()).replace("\\", "/")
    con = duckdb.connect(database=":memory:")
    try:
        cols_sql = ", ".join(
            f"COALESCE(CAST({_q(f)} AS FLOAT), 'NaN'::FLOAT) AS {_q(f)}" for f in features
        )
        query = (
            f"SELECT CAST({_q('label_value')} AS TINYINT) AS {_q('label_value')}, {cols_sql} "
            f"FROM read_parquet({_lit(path_str)}) WHERE {_q('split')} = {_lit(split)}"
        )
        arrays = con.execute(query).fetchnumpy()
    finally:
        con.close()

    y = np.asarray(arrays["label_value"], dtype=np.int8)
    if y.size == 0:
        raise DriftError(f"Split {split!r} is empty in Gold dataset")
    X = np.empty((y.size, len(features)), dtype=np.float32)
    for j, name in enumerate(features):
        X[:, j] = np.asarray(arrays[name], dtype=np.float32)
    return X, y


def _predict_chunked(
    bundle: InferenceBundle,
    X: np.ndarray,
    *,
    chunk_size: int = 250_000,
) -> np.ndarray:
    """Score calibrated probabilities in bounded chunks for Colab memory safety."""
    n = X.shape[0]
    if n <= chunk_size:
        return bundle.predict_proba(X).astype(np.float64, copy=False)
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        out[start:end] = bundle.predict_proba(X[start:end])
    return out


def compute_drift_report(
    *,
    data_root: Path,
    models_root: Path,
    reference_split: str = "TRAIN",
    target_split: str = "OOT_TEST",
    n_bins: int = 10,
    registry_path: Path | None = None,
    chunk_size: int = 250_000,
) -> dict:
    """Compute feature PSI, calibrated score PSI, alert-rate shift, and prevalence drift."""
    data_root, models_root = Path(data_root), Path(models_root)
    reg_file = Path(registry_path) if registry_path is not None else FEATURE_REGISTRY_PATH

    contract = load_feature_contract(reg_file)
    parquet_path, gold_run_id, gold_sha, _, _ = resolve_gold(data_root)
    model_pointer, _ = load_current_pointer(
        models_root, RELEASES_SUBDIR, root_name=MODELS_ROOT_NAME
    )
    bundle = load_bundle(models_root)

    # Strict lineage check between released model and active Gold run
    lineage = bundle.metadata.get("lineage", {})
    if lineage.get("upstream_gold_run_id") != gold_run_id:
        raise DriftError(
            f"Model trained on Gold run {lineage.get('upstream_gold_run_id')!r} "
            f"but active Gold run is {gold_run_id!r}"
        )
    if lineage.get("upstream_gold_manifest_sha256") != gold_sha:
        raise DriftError("Active Gold manifest SHA-256 differs from model lineage")
    if tuple(bundle.features) != contract.features:
        raise DriftError("Model bundle features do not match the 28-feature registry")

    X_ref, y_ref = _load_split_projection(parquet_path, contract.features, reference_split)
    X_tgt, y_tgt = _load_split_projection(parquet_path, contract.features, target_split)

    feature_drift: dict[str, dict] = {}
    severity_counts = {"OK": 0, "WARN": 0, "ALERT": 0}
    for j, name in enumerate(contract.features):
        res = compute_psi(X_ref[:, j], X_tgt[:, j], n_bins=n_bins)
        feature_drift[name] = res
        severity_counts[res["severity"]] += 1

    p_ref = _predict_chunked(bundle, X_ref, chunk_size=chunk_size)
    p_tgt = _predict_chunked(bundle, X_tgt, chunk_size=chunk_size)
    score_drift = compute_psi(p_ref, p_tgt, n_bins=n_bins)

    threshold = float(bundle.threshold)
    ref_alert_rate = float(np.mean(p_ref >= threshold))
    tgt_alert_rate = float(np.mean(p_tgt >= threshold))

    ref_prev = float(np.mean(y_ref))
    tgt_prev = float(np.mean(y_tgt))

    all_severities = [score_drift["severity"], *(v["severity"] for v in feature_drift.values())]
    overall_severity = max(all_severities, key=lambda s: _SEVERITY_RANK[s])

    return {
        "drift_schema_version": DRIFT_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "reference_split": reference_split,
        "target_split": target_split,
        "n_bins": n_bins,
        "thresholds": {
            "ok_below": PSI_WARN_THRESHOLD,
            "warn_below": PSI_ALERT_THRESHOLD,
            "alert_at_or_above": PSI_ALERT_THRESHOLD,
        },
        "lineage": {
            "model_release_id": model_pointer.target_run_id,
            "model_manifest_sha256": model_pointer.manifest_sha256,
            "upstream_gold_run_id": gold_run_id,
            "upstream_gold_manifest_sha256": gold_sha,
        },
        "row_counts": {
            "reference": int(y_ref.size),
            "target": int(y_tgt.size),
        },
        "overall_severity": overall_severity,
        "feature_severity_counts": severity_counts,
        "score_drift": score_drift,
        "alert_rate_shift": {
            "frozen_threshold": threshold,
            "reference_alert_rate": ref_alert_rate,
            "target_alert_rate": tgt_alert_rate,
            "absolute_delta": tgt_alert_rate - ref_alert_rate,
            "relative_ratio": (tgt_alert_rate / ref_alert_rate) if ref_alert_rate > 0 else None,
        },
        "prevalence_drift": {
            "reference_positives": int(y_ref.sum()),
            "target_positives": int(y_tgt.sum()),
            "reference_prevalence": ref_prev,
            "target_prevalence": tgt_prev,
            "absolute_shift": tgt_prev - ref_prev,
            "relative_ratio": (tgt_prev / ref_prev) if ref_prev > 0 else None,
        },
        "feature_drift": feature_drift,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI: ``python -m fraud_risk_platform.monitoring.drift``."""
    parser = argparse.ArgumentParser(
        description="Compute PSI feature/score drift, alert-rate shift, and prevalence drift"
    )
    parser.add_argument("--data-root", default=os.environ.get("FRP_DATA_ROOT"))
    parser.add_argument("--models-root", default=os.environ.get("FRP_MODELS_ROOT"))
    parser.add_argument("--reference-split", default="TRAIN")
    parser.add_argument("--target-split", default="OOT_TEST")
    parser.add_argument("--n-bins", type=int, default=10)
    parser.add_argument("--output", default=None, help="Optional JSON file path to write report")
    args = parser.parse_args(argv)

    if not args.data_root or not args.models_root:
        print(
            "ERROR: --data-root/FRP_DATA_ROOT and --models-root/FRP_MODELS_ROOT required.",
            file=sys.stderr,
        )
        return 1

    report = compute_drift_report(
        data_root=Path(args.data_root),
        models_root=Path(args.models_root),
        reference_split=args.reference_split,
        target_split=args.target_split,
        n_bins=args.n_bins,
    )
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Gold point-in-time feature engineering pipeline (§7.3, §7.5, §7.6, §9).

Reads the active Silver run strictly via
:func:`fraud_risk_platform.storage.publication.load_current_pointer` (never by
directory listing), validates Silver ``schema_version`` compatibility (§7.5),
applies deterministic first-by-``source_record_id`` business-key deduplication
(§7.6), computes strictly causal point-in-time rolling features using DuckDB
``RANGE BETWEEN <W> PRECEDING AND 1 PRECEDING`` on ``event_time_index`` (§9.2),
strictly excludes ``isFraud`` and ``isFlaggedFraud`` from all features (§9.1),
separates diagnostic-only balance columns under ``diag_*`` (ADR-0004/ADR-0010),
streams Parquet output via local ``staging_root`` with DuckDB disk spilling,
and publishes atomically via
:func:`fraud_risk_platform.storage.publication.publish_run` to
``gold/current.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Final

import duckdb

from fraud_risk_platform.storage.publication import (
    ArtifactRecord,
    PointerValidationError,
    PublicationResult,
    load_current_pointer,
    publish_run,
    sha256_file,
)

GOLD_SCHEMA_VERSION: Final[str] = "1.0"
SUPPORTED_SILVER_SCHEMA_MAJOR: Final[int] = 1
DEDUP_RULE_NAME: Final[str] = "first_by_source_record_id"

EXIT_COMPLETED: Final[int] = 0
EXIT_INTERNAL_ERROR: Final[int] = 1
EXIT_REJECT: Final[int] = 2

STATUS_COMPLETED: Final[str] = "COMPLETED"
STATUS_REJECT: Final[str] = "REJECT"

SPLIT_FRACTIONS: Final[dict[str, Fraction]] = {
    "TRAIN": Fraction(3, 5),
    "VAL_MODEL": Fraction(7, 10),
    "VAL_CAL": Fraction(4, 5),
    "VAL_THRESH": Fraction(9, 10),
    "OOT_TEST": Fraction(1, 1),
}

APPROVED_BASELINE_PREDICTORS: Final[tuple[str, ...]] = (
    "amount_log1p",
    "is_amount_zero",
    "is_type_cash_in",
    "is_type_cash_out",
    "is_type_debit",
    "is_type_payment",
    "is_type_transfer",
    "is_dest_merchant",
)

POINT_IN_TIME_HISTORY_FEATURES: Final[tuple[str, ...]] = (
    "orig_tx_count_1h",
    "orig_tx_sum_amount_1h",
    "orig_tx_mean_amount_1h",
    "orig_tx_count_24h",
    "orig_tx_sum_amount_24h",
    "orig_tx_mean_amount_24h",
    "orig_tx_count_168h",
    "orig_tx_sum_amount_168h",
    "orig_tx_mean_amount_168h",
    "amount_to_orig_mean_24h_ratio",
    "dest_tx_count_1h",
    "dest_tx_sum_amount_1h",
    "dest_tx_mean_amount_1h",
    "dest_tx_count_24h",
    "dest_tx_sum_amount_24h",
    "dest_tx_mean_amount_24h",
    "dest_tx_count_168h",
    "dest_tx_sum_amount_168h",
    "dest_tx_mean_amount_168h",
    "amount_to_dest_mean_24h_ratio",
)

DIAGNOSTIC_BALANCE_FEATURES: Final[tuple[str, ...]] = (
    "diag_orig_balance_delta",
    "diag_dest_balance_delta",
    "diag_orig_balance_error",
    "diag_dest_balance_error",
    "diag_amount_to_oldbalance_orig_ratio",
)

FORBIDDEN_TARGET_AND_RULE_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "isFraud",
        "label_value",
        "isFlaggedFraud",
        "is_flagged_fraud_benchmark",
    }
)


@dataclass
class GoldFeatureResult:
    """Outcome of a Gold point-in-time feature build and publication run."""

    run_id: str
    run_status: str
    upstream_silver_run_id: str = ""
    upstream_silver_schema_version: str = ""
    silver_accepted_count: int = 0
    excluded_duplicate_candidates: int = 0
    gold_row_count: int = 0
    amount_total_decimal: str = "0.00"
    split_boundaries: dict[str, dict[str, int]] = field(default_factory=dict)
    split_row_counts: dict[str, int] = field(default_factory=dict)
    reject_reason: str | None = None
    publication: PublicationResult | None = None
    exit_code: int = EXIT_COMPLETED


def _sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _check_silver_schema_version(schema_version: str | None) -> tuple[bool, str | None]:
    """Fail closed if Silver ``schema_version`` is outside ``MAJOR.MINOR`` range (§7.5)."""
    if not isinstance(schema_version, str) or "." not in schema_version:
        return False, f"Invalid or missing Silver schema_version: {schema_version!r}"
    parts = schema_version.strip().split(".")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        return False, f"Malformed Silver schema_version (expected MAJOR.MINOR): {schema_version!r}"
    major = int(parts[0])
    if major != SUPPORTED_SILVER_SCHEMA_MAJOR:
        return False, (
            f"Unsupported Silver schema_version {schema_version!r}; "
            f"Gold requires MAJOR == {SUPPORTED_SILVER_SCHEMA_MAJOR}"
        )
    return True, None


def _compute_step_split_cutoffs(unique_steps: list[int]) -> dict[str, tuple[int, int]]:
    """Compute inclusive ``(min_step, max_step)`` per split from sorted unique steps (§10.2)."""
    n = len(unique_steps)
    if n == 0:
        return {}
    b1 = round(n * SPLIT_FRACTIONS["TRAIN"])
    b2 = round(n * SPLIT_FRACTIONS["VAL_MODEL"])
    b3 = round(n * SPLIT_FRACTIONS["VAL_CAL"])
    b4 = round(n * SPLIT_FRACTIONS["VAL_THRESH"])

    slices = {
        "TRAIN": unique_steps[:b1],
        "VAL_MODEL": unique_steps[b1:b2],
        "VAL_CAL": unique_steps[b2:b3],
        "VAL_THRESH": unique_steps[b3:b4],
        "OOT_TEST": unique_steps[b4:],
    }
    return {name: (steps[0], steps[-1]) for name, steps in slices.items() if steps}


def _find_silver_accepted_artifact(manifest: dict, data_root: Path) -> Path:
    """Locate the ``accepted.parquet`` artifact from a validated Silver manifest."""
    for art in manifest.get("artifacts", []):
        rel = str(art.get("root_relative_path", ""))
        if rel.endswith("accepted.parquet"):
            return data_root / rel
    raise ValueError("Silver manifest does not contain an accepted.parquet artifact")


def build_gold_features(
    *,
    data_root: Path,
    run_id: str | None = None,
    staging_root: Path | None = None,
    expected_row_count: int | None = None,
    publish: bool = True,
) -> GoldFeatureResult:
    """Build Gold point-in-time features from the active verified Silver run.

    Resolves Silver strictly via ``silver/current.json``, validates pointer,
    manifest hash, artifact hashes, and Silver ``schema_version``, computes
    strictly causal rolling windows on ``event_time_index`` using DuckDB disk
    spilling under ``staging_root``, verifies row-count and Decimal amount
    reconciliation, and publishes atomically to ``gold/current.json``.
    """
    data_root = Path(data_root)
    run_id = run_id or f"gold_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"

    # 1. Resolve & validate Silver strictly through silver/current.json (§8.4).
    try:
        silver_pointer, silver_manifest = load_current_pointer(data_root, product_subdir="silver")
    except PointerValidationError as exc:
        return GoldFeatureResult(
            run_id=run_id,
            run_status=STATUS_REJECT,
            reject_reason=f"Silver pointer validation failed: {exc}",
            exit_code=EXIT_REJECT,
        )

    upstream_run_id = silver_pointer.target_run_id
    silver_schema_ver = silver_manifest.get("schema_version")

    # 2. Enforce Silver schema_version compatibility (§7.5).
    ok_ver, ver_err = _check_silver_schema_version(silver_schema_ver)
    if not ok_ver:
        return GoldFeatureResult(
            run_id=run_id,
            run_status=STATUS_REJECT,
            upstream_silver_run_id=upstream_run_id,
            upstream_silver_schema_version=str(silver_schema_ver),
            reject_reason=ver_err,
            exit_code=EXIT_REJECT,
        )

    try:
        silver_accepted_path = _find_silver_accepted_artifact(silver_manifest, data_root)
    except ValueError as exc:
        return GoldFeatureResult(
            run_id=run_id,
            run_status=STATUS_REJECT,
            upstream_silver_run_id=upstream_run_id,
            upstream_silver_schema_version=str(silver_schema_ver),
            reject_reason=str(exc),
            exit_code=EXIT_REJECT,
        )

    temp_staging_created: Path | None = None
    if staging_root is not None:
        run_staging_dir = Path(staging_root) / run_id
        duckdb_tmp_dir = Path(staging_root) / "duckdb_tmp" / run_id
        run_staging_dir.mkdir(parents=True, exist_ok=True)
        duckdb_tmp_dir.mkdir(parents=True, exist_ok=True)
    else:
        temp_staging_created = Path(tempfile.mkdtemp(prefix=f"frp_gold_{run_id}_"))
        run_staging_dir = temp_staging_created / "out"
        duckdb_tmp_dir = temp_staging_created / "duckdb_tmp"
        run_staging_dir.mkdir(parents=True, exist_ok=True)
        duckdb_tmp_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")
    try:
        # Spill DuckDB window sorts to fast local session disk (never Drive).
        tmp_sql = _sql_literal(str(duckdb_tmp_dir.resolve()).replace("\\", "/"))
        con.execute(f"SET temp_directory = {tmp_sql}")
        con.execute("SET preserve_insertion_order = false")

        silver_sql = _sql_literal(str(silver_accepted_path.resolve()).replace("\\", "/"))
        con.execute(f"CREATE VIEW silver_accepted AS SELECT * FROM read_parquet({silver_sql})")

        silver_accepted_count = int(
            con.execute("SELECT COUNT(*) FROM silver_accepted").fetchone()[0]
        )

        # 3. Business-key deduplication (§7.6): first-by-source_record_id.
        con.execute(
            """
            CREATE TABLE dedup_events AS
            SELECT * EXCLUDE (_bk_rn)
            FROM (
                SELECT
                    *,
                    ROW_NUMBER() OVER (
                        PARTITION BY step, type, amount, nameOrig, nameDest
                        ORDER BY source_record_id ASC
                    ) AS _bk_rn
                FROM silver_accepted
            )
            WHERE _bk_rn = 1
            """
        )

        gold_row_count = int(con.execute("SELECT COUNT(*) FROM dedup_events").fetchone()[0])
        excluded_dups = silver_accepted_count - gold_row_count

        if expected_row_count is not None and gold_row_count != expected_row_count:
            return GoldFeatureResult(
                run_id=run_id,
                run_status=STATUS_REJECT,
                upstream_silver_run_id=upstream_run_id,
                upstream_silver_schema_version=str(silver_schema_ver),
                silver_accepted_count=silver_accepted_count,
                excluded_duplicate_candidates=excluded_dups,
                gold_row_count=gold_row_count,
                reject_reason=(
                    f"Expected Gold row count mismatch: expected {expected_row_count}, "
                    f"got {gold_row_count} (silver_accepted={silver_accepted_count}, "
                    f"excluded_duplicates={excluded_dups})"
                ),
                exit_code=EXIT_REJECT,
            )

        # 4. Chronological split boundaries (§10.2) from sorted unique event_time_index.
        unique_steps = [
            int(r[0])
            for r in con.execute(
                "SELECT DISTINCT event_time_index FROM dedup_events ORDER BY event_time_index"
            ).fetchall()
        ]
        split_cutoffs = _compute_step_split_cutoffs(unique_steps)
        split_case_clauses = [
            f"WHEN event_time_index BETWEEN {lo} AND {hi} THEN {_sql_literal(name)}"
            for name, (lo, hi) in split_cutoffs.items()
        ]
        split_case_sql = (
            "CASE " + " ".join(split_case_clauses) + " ELSE 'UNASSIGNED' END"
            if split_case_clauses
            else "'UNASSIGNED'"
        )

        # 5. Strictly causal point-in-time rolling windows (§9.2):
        #    RANGE BETWEEN <W> PRECEDING AND 1 PRECEDING on event_time_index.
        #    Guarantees history_time < current_step (zero same-step or future leakage).
        #    isFraud and isFlaggedFraud are NEVER referenced in any feature expression.
        gold_stage_path = run_staging_dir / "ml_point_in_time_dataset.parquet"
        gold_stage_sql = _sql_literal(str(gold_stage_path.resolve()).replace("\\", "/"))

        con.execute(
            f"""
            COPY (
                WITH orig_feats AS (
                    SELECT
                        source_record_id,
                        COUNT(*) OVER (
                            PARTITION BY nameOrig
                            ORDER BY event_time_index
                            RANGE BETWEEN 1 PRECEDING AND 1 PRECEDING
                        ) AS orig_tx_count_1h,
                        COALESCE(SUM(CAST(amount AS DOUBLE)) OVER (
                            PARTITION BY nameOrig
                            ORDER BY event_time_index
                            RANGE BETWEEN 1 PRECEDING AND 1 PRECEDING
                        ), 0.0) AS orig_tx_sum_amount_1h,
                        AVG(CAST(amount AS DOUBLE)) OVER (
                            PARTITION BY nameOrig
                            ORDER BY event_time_index
                            RANGE BETWEEN 1 PRECEDING AND 1 PRECEDING
                        ) AS orig_tx_mean_amount_1h,
                        COUNT(*) OVER (
                            PARTITION BY nameOrig
                            ORDER BY event_time_index
                            RANGE BETWEEN 24 PRECEDING AND 1 PRECEDING
                        ) AS orig_tx_count_24h,
                        COALESCE(SUM(CAST(amount AS DOUBLE)) OVER (
                            PARTITION BY nameOrig
                            ORDER BY event_time_index
                            RANGE BETWEEN 24 PRECEDING AND 1 PRECEDING
                        ), 0.0) AS orig_tx_sum_amount_24h,
                        AVG(CAST(amount AS DOUBLE)) OVER (
                            PARTITION BY nameOrig
                            ORDER BY event_time_index
                            RANGE BETWEEN 24 PRECEDING AND 1 PRECEDING
                        ) AS orig_tx_mean_amount_24h,
                        COUNT(*) OVER (
                            PARTITION BY nameOrig
                            ORDER BY event_time_index
                            RANGE BETWEEN 168 PRECEDING AND 1 PRECEDING
                        ) AS orig_tx_count_168h,
                        COALESCE(SUM(CAST(amount AS DOUBLE)) OVER (
                            PARTITION BY nameOrig
                            ORDER BY event_time_index
                            RANGE BETWEEN 168 PRECEDING AND 1 PRECEDING
                        ), 0.0) AS orig_tx_sum_amount_168h,
                        AVG(CAST(amount AS DOUBLE)) OVER (
                            PARTITION BY nameOrig
                            ORDER BY event_time_index
                            RANGE BETWEEN 168 PRECEDING AND 1 PRECEDING
                        ) AS orig_tx_mean_amount_168h
                    FROM dedup_events
                ),
                dest_feats AS (
                    SELECT
                        source_record_id,
                        COUNT(*) OVER (
                            PARTITION BY nameDest
                            ORDER BY event_time_index
                            RANGE BETWEEN 1 PRECEDING AND 1 PRECEDING
                        ) AS dest_tx_count_1h,
                        COALESCE(SUM(CAST(amount AS DOUBLE)) OVER (
                            PARTITION BY nameDest
                            ORDER BY event_time_index
                            RANGE BETWEEN 1 PRECEDING AND 1 PRECEDING
                        ), 0.0) AS dest_tx_sum_amount_1h,
                        AVG(CAST(amount AS DOUBLE)) OVER (
                            PARTITION BY nameDest
                            ORDER BY event_time_index
                            RANGE BETWEEN 1 PRECEDING AND 1 PRECEDING
                        ) AS dest_tx_mean_amount_1h,
                        COUNT(*) OVER (
                            PARTITION BY nameDest
                            ORDER BY event_time_index
                            RANGE BETWEEN 24 PRECEDING AND 1 PRECEDING
                        ) AS dest_tx_count_24h,
                        COALESCE(SUM(CAST(amount AS DOUBLE)) OVER (
                            PARTITION BY nameDest
                            ORDER BY event_time_index
                            RANGE BETWEEN 24 PRECEDING AND 1 PRECEDING
                        ), 0.0) AS dest_tx_sum_amount_24h,
                        AVG(CAST(amount AS DOUBLE)) OVER (
                            PARTITION BY nameDest
                            ORDER BY event_time_index
                            RANGE BETWEEN 24 PRECEDING AND 1 PRECEDING
                        ) AS dest_tx_mean_amount_24h,
                        COUNT(*) OVER (
                            PARTITION BY nameDest
                            ORDER BY event_time_index
                            RANGE BETWEEN 168 PRECEDING AND 1 PRECEDING
                        ) AS dest_tx_count_168h,
                        COALESCE(SUM(CAST(amount AS DOUBLE)) OVER (
                            PARTITION BY nameDest
                            ORDER BY event_time_index
                            RANGE BETWEEN 168 PRECEDING AND 1 PRECEDING
                        ), 0.0) AS dest_tx_sum_amount_168h,
                        AVG(CAST(amount AS DOUBLE)) OVER (
                            PARTITION BY nameDest
                            ORDER BY event_time_index
                            RANGE BETWEEN 168 PRECEDING AND 1 PRECEDING
                        ) AS dest_tx_mean_amount_168h
                    FROM dedup_events
                )
                SELECT
                    -- Lineage & identifiers
                    e.source_record_id,
                    e.platform_event_id,
                    e.source_system,
                    e.source_file_sha256,
                    e.source_row_number,
                    e.step,
                    e.event_time_index,
                    e.time_semantics,
                    {split_case_sql} AS split,
                    e.type,
                    -- Exact Decimal money preserved for reconciliation (§6.2)
                    e.amount,
                    -- Approved stateless request-time baseline predictors (§9.1, §9.4)
                    ln(1.0 + CAST(e.amount AS DOUBLE)) AS amount_log1p,
                    CASE WHEN e.amount = 0 THEN 1 ELSE 0 END AS is_amount_zero,
                    CASE WHEN e.type = 'CASH_IN' THEN 1 ELSE 0 END AS is_type_cash_in,
                    CASE WHEN e.type = 'CASH_OUT' THEN 1 ELSE 0 END AS is_type_cash_out,
                    CASE WHEN e.type = 'DEBIT' THEN 1 ELSE 0 END AS is_type_debit,
                    CASE WHEN e.type = 'PAYMENT' THEN 1 ELSE 0 END AS is_type_payment,
                    CASE WHEN e.type = 'TRANSFER' THEN 1 ELSE 0 END AS is_type_transfer,
                    CASE WHEN left(e.nameDest, 1) = 'M' THEN 1 ELSE 0 END AS is_dest_merchant,
                    -- Point-in-time entity-history features (history_time < current_step, §9.2)
                    o.orig_tx_count_1h,
                    o.orig_tx_sum_amount_1h,
                    o.orig_tx_mean_amount_1h,
                    o.orig_tx_count_24h,
                    o.orig_tx_sum_amount_24h,
                    o.orig_tx_mean_amount_24h,
                    o.orig_tx_count_168h,
                    o.orig_tx_sum_amount_168h,
                    o.orig_tx_mean_amount_168h,
                    CASE
                        WHEN o.orig_tx_mean_amount_24h IS NOT NULL
                             AND o.orig_tx_mean_amount_24h > 0
                        THEN CAST(e.amount AS DOUBLE) / o.orig_tx_mean_amount_24h
                        ELSE NULL
                    END AS amount_to_orig_mean_24h_ratio,
                    d.dest_tx_count_1h,
                    d.dest_tx_sum_amount_1h,
                    d.dest_tx_mean_amount_1h,
                    d.dest_tx_count_24h,
                    d.dest_tx_sum_amount_24h,
                    d.dest_tx_mean_amount_24h,
                    d.dest_tx_count_168h,
                    d.dest_tx_sum_amount_168h,
                    d.dest_tx_mean_amount_168h,
                    CASE
                        WHEN d.dest_tx_mean_amount_24h IS NOT NULL
                             AND d.dest_tx_mean_amount_24h > 0
                        THEN CAST(e.amount AS DOUBLE) / d.dest_tx_mean_amount_24h
                        ELSE NULL
                    END AS amount_to_dest_mean_24h_ratio,
                    -- Diagnostic-only PaySim balance features (ADR-0004/ADR-0010 excluded)
                    CAST(e.newbalanceOrig - e.oldbalanceOrg AS DECIMAL(18, 2))
                        AS diag_orig_balance_delta,
                    CAST(e.newbalanceDest - e.oldbalanceDest AS DECIMAL(18, 2))
                        AS diag_dest_balance_delta,
                    CAST(e.oldbalanceOrg - e.amount - e.newbalanceOrig AS DECIMAL(18, 2))
                        AS diag_orig_balance_error,
                    CAST(e.oldbalanceDest + e.amount - e.newbalanceDest AS DECIMAL(18, 2))
                        AS diag_dest_balance_error,
                    CASE
                        WHEN e.oldbalanceOrg IS NOT NULL AND e.oldbalanceOrg > 0
                        THEN CAST(e.amount AS DOUBLE) / CAST(e.oldbalanceOrg AS DOUBLE)
                        ELSE NULL
                    END AS diag_amount_to_oldbalance_orig_ratio,
                    -- Label & benchmark metadata ONLY (strictly excluded from feature inputs)
                    e.label_value,
                    e.isFlaggedFraud AS is_flagged_fraud_benchmark,
                    {_sql_literal(GOLD_SCHEMA_VERSION)} AS gold_schema_version,
                    {_sql_literal(upstream_run_id)} AS upstream_silver_run_id
                FROM dedup_events e
                JOIN orig_feats o ON e.source_record_id = o.source_record_id
                JOIN dest_feats d ON e.source_record_id = d.source_record_id
            ) TO {gold_stage_sql} (FORMAT PARQUET)
            """
        )

        # 6. Verify Parquet row count & exact Decimal amount reconciliation (§6.2, Gate P3).
        pq_count, pq_amount_sum = con.execute(
            f"SELECT COUNT(*), COALESCE(SUM(amount), 0) FROM read_parquet({gold_stage_sql})"
        ).fetchone()
        pq_count = int(pq_count)
        dedup_amount_sum = con.execute(
            "SELECT COALESCE(SUM(amount), 0) FROM dedup_events"
        ).fetchone()[0]

        if pq_count != gold_row_count:
            return GoldFeatureResult(
                run_id=run_id,
                run_status=STATUS_REJECT,
                upstream_silver_run_id=upstream_run_id,
                upstream_silver_schema_version=str(silver_schema_ver),
                silver_accepted_count=silver_accepted_count,
                excluded_duplicate_candidates=excluded_dups,
                gold_row_count=pq_count,
                reject_reason=(
                    f"Parquet row count mismatch: expected {gold_row_count}, wrote {pq_count}"
                ),
                exit_code=EXIT_REJECT,
            )

        if Decimal(str(pq_amount_sum)) != Decimal(str(dedup_amount_sum)):
            return GoldFeatureResult(
                run_id=run_id,
                run_status=STATUS_REJECT,
                upstream_silver_run_id=upstream_run_id,
                upstream_silver_schema_version=str(silver_schema_ver),
                silver_accepted_count=silver_accepted_count,
                excluded_duplicate_candidates=excluded_dups,
                gold_row_count=pq_count,
                reject_reason=(
                    f"Decimal amount reconciliation failed: "
                    f"gold={pq_amount_sum} vs silver_dedup={dedup_amount_sum}"
                ),
                exit_code=EXIT_REJECT,
            )

        split_counts_rows = con.execute(
            f"SELECT split, COUNT(*) FROM read_parquet({gold_stage_sql}) GROUP BY split"
        ).fetchall()
        split_row_counts = {str(r[0]): int(r[1]) for r in split_counts_rows}
        split_boundaries_dict = {
            name: {"min_step": lo, "max_step": hi} for name, (lo, hi) in split_cutoffs.items()
        }
        amount_total_str = str(Decimal(str(pq_amount_sum)).quantize(Decimal("0.01")))

        # 7. Write feature metadata artifact & publish atomically via publish_run (§8.4).
        feature_metadata = {
            "gold_run_id": run_id,
            "gold_schema_version": GOLD_SCHEMA_VERSION,
            "upstream_silver_run_id": upstream_run_id,
            "upstream_silver_manifest_sha256": silver_pointer.manifest_sha256,
            "upstream_silver_schema_version": str(silver_schema_ver),
            "dedup_rule": DEDUP_RULE_NAME,
            "silver_accepted_count": silver_accepted_count,
            "excluded_duplicate_candidates": excluded_dups,
            "gold_row_count": pq_count,
            "amount_total_decimal": amount_total_str,
            "causal_window_rule": "RANGE BETWEEN <W> PRECEDING AND 1 PRECEDING on event_time_index",
            "approved_baseline_predictors": list(APPROVED_BASELINE_PREDICTORS),
            "point_in_time_history_features": list(POINT_IN_TIME_HISTORY_FEATURES),
            "diagnostic_balance_features": list(DIAGNOSTIC_BALANCE_FEATURES),
            "diagnostic_balance_policy": (
                "EXCLUDED from default baseline predictors per ADR-0004 & ADR-0010; "
                "retained strictly for Phase 4 diagnostic-only balance-artifact analysis."
            ),
            "forbidden_target_and_rule_columns": sorted(FORBIDDEN_TARGET_AND_RULE_COLUMNS),
            "split_boundaries": split_boundaries_dict,
            "split_row_counts": split_row_counts,
            "generated_at_utc": datetime.now(UTC).isoformat(),
        }
        meta_stage_path = run_staging_dir / "feature_metadata.json"
        meta_stage_path.write_text(
            json.dumps(feature_metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        publication: PublicationResult | None = None
        if publish:
            staged_artifacts = [
                ArtifactRecord(
                    root="FRP_DATA_ROOT",
                    root_relative_path="ml_point_in_time_dataset.parquet",
                    byte_size=gold_stage_path.stat().st_size,
                    sha256=sha256_file(gold_stage_path),
                    row_count=pq_count,
                ),
                ArtifactRecord(
                    root="FRP_DATA_ROOT",
                    root_relative_path="feature_metadata.json",
                    byte_size=meta_stage_path.stat().st_size,
                    sha256=sha256_file(meta_stage_path),
                    row_count=None,
                ),
            ]
            manifest_extra = {
                "layer": "gold",
                "schema_version": GOLD_SCHEMA_VERSION,
                "upstream_silver_run_id": upstream_run_id,
                "upstream_silver_manifest_sha256": silver_pointer.manifest_sha256,
                "upstream_silver_schema_version": str(silver_schema_ver),
                "dedup_rule": DEDUP_RULE_NAME,
                "silver_accepted_count": silver_accepted_count,
                "excluded_duplicate_candidates": excluded_dups,
                "gold_row_count": pq_count,
                "amount_total_decimal": amount_total_str,
                "split_row_counts": split_row_counts,
                "run_status": STATUS_COMPLETED,
            }
            publication = publish_run(
                run_id=run_id,
                root="FRP_DATA_ROOT",
                root_path=data_root,
                staging_dir=run_staging_dir,
                artifacts=staged_artifacts,
                manifest_extra=manifest_extra,
                product_subdir="gold",
            )
            if publication.error or not publication.pointer_validated:
                return GoldFeatureResult(
                    run_id=run_id,
                    run_status=STATUS_REJECT,
                    upstream_silver_run_id=upstream_run_id,
                    upstream_silver_schema_version=str(silver_schema_ver),
                    silver_accepted_count=silver_accepted_count,
                    excluded_duplicate_candidates=excluded_dups,
                    gold_row_count=pq_count,
                    amount_total_decimal=amount_total_str,
                    reject_reason=f"Gold publication failed: {publication.error}",
                    publication=publication,
                    exit_code=EXIT_INTERNAL_ERROR,
                )

        return GoldFeatureResult(
            run_id=run_id,
            run_status=STATUS_COMPLETED,
            upstream_silver_run_id=upstream_run_id,
            upstream_silver_schema_version=str(silver_schema_ver),
            silver_accepted_count=silver_accepted_count,
            excluded_duplicate_candidates=excluded_dups,
            gold_row_count=pq_count,
            amount_total_decimal=amount_total_str,
            split_boundaries=split_boundaries_dict,
            split_row_counts=split_row_counts,
            publication=publication,
            exit_code=EXIT_COMPLETED,
        )

    except Exception as exc:  # noqa: BLE001 — fail closed on systemic error
        return GoldFeatureResult(
            run_id=run_id,
            run_status=STATUS_REJECT,
            upstream_silver_run_id=upstream_run_id,
            upstream_silver_schema_version=str(silver_schema_ver),
            reject_reason=f"Internal error during Gold feature build: {exc}",
            exit_code=EXIT_INTERNAL_ERROR,
        )
    finally:
        con.close()
        if duckdb_tmp_dir.exists():
            shutil.rmtree(duckdb_tmp_dir, ignore_errors=True)
        if temp_staging_created is not None and temp_staging_created.exists():
            shutil.rmtree(temp_staging_created, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for Gold point-in-time feature engineering (Phase 3)."""
    parser = argparse.ArgumentParser(
        description="Build Gold point-in-time feature dataset from active Silver run"
    )
    parser.add_argument(
        "--data-root",
        default=os.environ.get("FRP_DATA_ROOT"),
        help="Persistent data root (defaults to FRP_DATA_ROOT env var)",
    )
    parser.add_argument(
        "--staging-root",
        default="/content/staging" if Path("/content").exists() else None,
        help="Fast local staging root for DuckDB temp_directory and Parquet staging",
    )
    parser.add_argument("--run-id", default=None, help="Optional explicit Gold run ID")
    parser.add_argument(
        "--expected-row-count",
        type=int,
        default=None,
        help="Optional expected Gold row count (e.g. 6362620); rejects on mismatch",
    )
    args = parser.parse_args(argv)

    if not args.data_root:
        print("ERROR: --data-root or FRP_DATA_ROOT must be set.", file=sys.stderr)
        return EXIT_INTERNAL_ERROR

    result = build_gold_features(
        data_root=Path(args.data_root),
        run_id=args.run_id,
        staging_root=Path(args.staging_root) if args.staging_root else None,
        expected_row_count=args.expected_row_count,
        publish=True,
    )

    summary = {
        "run_id": result.run_id,
        "run_status": result.run_status,
        "upstream_silver_run_id": result.upstream_silver_run_id,
        "upstream_silver_schema_version": result.upstream_silver_schema_version,
        "silver_accepted_count": result.silver_accepted_count,
        "excluded_duplicate_candidates": result.excluded_duplicate_candidates,
        "gold_row_count": result.gold_row_count,
        "amount_total_decimal": result.amount_total_decimal,
        "split_boundaries": result.split_boundaries,
        "split_row_counts": result.split_row_counts,
        "reject_reason": result.reject_reason,
        "manifest_path": result.publication.manifest_path if result.publication else None,
        "manifest_sha256": result.publication.manifest_sha256 if result.publication else None,
        "pointer_validated": result.publication.pointer_validated if result.publication else False,
    }
    print(json.dumps(summary, indent=2))
    return result.exit_code


if __name__ == "__main__":
    sys.exit(main())

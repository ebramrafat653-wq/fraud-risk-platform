"""Silver processing: typed, normalized, quality-controlled records (§7.2).

Parses a Bronze snapshot in DuckDB (``all_varchar=true``), casts fields against
the explicit Silver schema (preserving ``DECIMAL(18, 2)`` for monetary values
per §6.2), applies quality rules (ALLOW / WARN / QUARANTINE / REJECT), computes
deterministic ``source_record_id`` and ``platform_event_id`` (UUIDv5, §6.3) in
vectorized SQL, streams accepted and quarantined outputs directly to Parquet via
``COPY ... TO ... (FORMAT PARQUET)`` without materializing rows in Python RAM,
and publishes via :func:`fraud_risk_platform.storage.publication.publish_run`.

Row-level issues go to ``quarantined.parquet``; systemic contract failures
(schema mismatch, duplicate source locators, row-count accounting mismatch)
cause a run-level ``REJECT`` that never stages, never writes a manifest, and
never advances ``silver/current.json``.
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
from pathlib import Path
from typing import Final

import duckdb

from fraud_risk_platform.bronze.snapshot import compute_sha256
from fraud_risk_platform.silver.identity import PROJECT_NAMESPACE
from fraud_risk_platform.storage.publication import (
    ArtifactRecord,
    PublicationResult,
    publish_run,
    sha256_file,
)

SILVER_SCHEMA_VERSION: Final[str] = "1.0"

EXIT_COMPLETED: Final[int] = 0
EXIT_INTERNAL_ERROR: Final[int] = 1
EXIT_REJECT: Final[int] = 2
EXIT_BLOCKED: Final[int] = 3

STATUS_COMPLETED: Final[str] = "COMPLETED"
STATUS_REJECT: Final[str] = "REJECT"
STATUS_BLOCKED: Final[str] = "BLOCKED"
STATUS_INCOMPLETE: Final[str] = "INCOMPLETE"

DEFAULT_TRANSACTION_TYPES: Final[frozenset[str]] = frozenset(
    {
        "CASH_IN",
        "CASH_OUT",
        "DEBIT",
        "PAYMENT",
        "TRANSFER",
    }
)
ALLOWED_LABELS: Final[frozenset[str]] = frozenset({"0", "1"})

EXPECTED_SOURCE_COLUMNS: Final[list[str]] = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
]


@dataclass
class SilverResult:
    """Outcome of a Silver processing and publication run."""

    run_id: str
    run_status: str
    accepted_count: int
    quarantined_count: int
    parsed_source_count: int
    source_file_sha256: str = ""
    schema_version: str = SILVER_SCHEMA_VERSION
    reject_reason: str | None = None
    quality_summary: dict[str, int] = field(default_factory=dict)
    publication: PublicationResult | None = None
    exit_code: int = EXIT_COMPLETED


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _sql_literal(value: str) -> str:
    """Escape a string literal safely for DuckDB SQL."""
    return "'" + value.replace("'", "''") + "'"


def _uuidv5_sql(name_expr: str) -> str:
    """Return a DuckDB SQL expression computing RFC 4122 UUIDv5 for PROJECT_NAMESPACE.

    Matches :func:`fraud_risk_platform.silver.identity.make_platform_event_id`
    bit-for-bit without pulling rows into Python.
    """
    ns_hex = PROJECT_NAMESPACE.hex
    digest = f"sha1(from_hex('{ns_hex}') || encode({name_expr}))"
    return (
        f"concat("
        f"substr({digest}, 1, 8), '-', "
        f"substr({digest}, 9, 4), '-5', "
        f"substr({digest}, 14, 3), '-', "
        f"CASE substr({digest}, 17, 1) "
        f"WHEN '0' THEN '8' WHEN '4' THEN '8' WHEN '8' THEN '8' WHEN 'c' THEN '8' "
        f"WHEN '1' THEN '9' WHEN '5' THEN '9' WHEN '9' THEN '9' WHEN 'd' THEN '9' "
        f"WHEN '2' THEN 'a' WHEN '6' THEN 'a' WHEN 'a' THEN 'a' WHEN 'e' THEN 'a' "
        f"ELSE 'b' END, "
        f"substr({digest}, 18, 3), '-', "
        f"substr({digest}, 21, 12))"
    )


def _validate_source_schema(con: duckdb.DuckDBPyConnection) -> tuple[bool, str | None]:
    """Return ``(ok, reason)``: whether the source schema matches expectations.

    Rule QR-SCHEMA-MISMATCH (§7.2 REJECT): unsupported required schema is a
    run-level contract failure.
    """
    observed = con.execute("DESCRIBE SELECT * FROM raw").fetchall()
    observed_names = [row[0] for row in observed]
    if observed_names != EXPECTED_SOURCE_COLUMNS:
        return False, (f"Schema mismatch: expected {EXPECTED_SOURCE_COLUMNS}, got {observed_names}")
    return True, None


def _build_classified_tables(
    con: duckdb.DuckDBPyConnection,
    *,
    source_file_sha256: str,
    source_system: str,
    transaction_types: frozenset[str],
    run_id: str,
    schema_version: str,
    run_timestamp_utc: str,
) -> tuple[int, int, dict[str, int]]:
    """Build ``accepted_out`` and ``quarantined_out`` tables inside DuckDB.

    Returns ``(accepted_count, quarantined_count, quality_summary)``.
    No row data is materialized into Python memory.
    """
    allowed_types_sql = ", ".join(_sql_literal(t) for t in sorted(transaction_types))

    con.execute(
        f"""
        CREATE OR REPLACE TABLE classified AS
        SELECT
            *,
            TRY_CAST(trim("amount") AS DECIMAL(18, 2)) AS amount_cast,
            CASE
                WHEN "amount" IS NULL OR trim("amount") = ''
                     OR TRY_CAST(trim("amount") AS DECIMAL(18, 2)) IS NULL
                     OR TRY_CAST(trim("amount") AS DECIMAL(18, 2)) < 0
                THEN 1 ELSE 0
            END AS amount_bad,
            CASE
                WHEN "step" IS NULL OR trim("step") = ''
                     OR NOT regexp_matches(trim("step"), '^-?[0-9]+$')
                THEN 1 ELSE 0
            END AS step_bad,
            CASE
                WHEN "type" IS NULL OR trim("type") NOT IN ({allowed_types_sql})
                THEN 1 ELSE 0
            END AS type_unknown,
            CASE
                WHEN "isFraud" IS NULL OR trim("isFraud") NOT IN ('0', '1')
                THEN 1 ELSE 0
            END AS label_invalid,
            CASE
                WHEN source_record_id IS NULL OR trim(source_record_id) = ''
                THEN 1 ELSE 0
            END AS id_null
        FROM numbered
        """
    )

    # Row-level quarantine predicate.
    con.execute(
        """
        CREATE OR REPLACE TABLE quarantined_raw AS
        SELECT *
        FROM classified
        WHERE amount_bad = 1
           OR step_bad = 1
           OR type_unknown = 1
           OR label_invalid = 1
           OR id_null = 1
        """
    )

    # Accepted rows = classified rows passing all quarantine predicates.
    # Compute business-key collision flag (WARN, retained in Silver per §7.2, §7.6).
    con.execute(
        """
        CREATE OR REPLACE TABLE accepted_raw AS
        WITH valid AS (
            SELECT *
            FROM classified
            WHERE amount_bad = 0
              AND step_bad = 0
              AND type_unknown = 0
              AND label_invalid = 0
              AND id_null = 0
        )
        SELECT
            *,
            CASE
                WHEN COUNT(*) OVER (
                    PARTITION BY trim("step"), trim("type"), trim("amount"),
                                 trim("nameOrig"), trim("nameDest")
                ) > 1
                THEN 1 ELSE 0
            END AS bizkey_collision
        FROM valid
        """
    )

    # Per-rule quality counts using double-quoted column identifiers.
    quality_summary: dict[str, int] = {
        "QR-AMOUNT-NONFINITE": int(
            con.execute("SELECT COUNT(*) FROM quarantined_raw WHERE amount_bad = 1").fetchone()[0]
        ),
        "QR-LABEL-INVALID": int(
            con.execute("SELECT COUNT(*) FROM quarantined_raw WHERE label_invalid = 1").fetchone()[
                0
            ]
        ),
        "QR-STEP-NONINTEGRAL": int(
            con.execute("SELECT COUNT(*) FROM quarantined_raw WHERE step_bad = 1").fetchone()[0]
        ),
        "QR-TYPE-UNKNOWN": int(
            con.execute("SELECT COUNT(*) FROM quarantined_raw WHERE type_unknown = 1").fetchone()[0]
        ),
        "QR-NULL-REQUIRED-IDENTIFIER": int(
            con.execute("SELECT COUNT(*) FROM quarantined_raw WHERE id_null = 1").fetchone()[0]
        ),
        "QR-BUSINESS-KEY-COLLISION_WARN": int(
            con.execute("SELECT COUNT(*) FROM accepted_raw WHERE bizkey_collision = 1").fetchone()[
                0
            ]
        ),
        "QR-AMOUNT-ZERO_WARN": int(
            con.execute("SELECT COUNT(*) FROM accepted_raw WHERE amount_cast = 0").fetchone()[0]
        ),
    }

    sha_lit = _sql_literal(source_file_sha256)
    sys_lit = _sql_literal(source_system)
    run_lit = _sql_literal(run_id)
    ver_lit = _sql_literal(schema_version)
    ts_lit = _sql_literal(run_timestamp_utc)
    uuid5_expr = _uuidv5_sql(f"concat({sys_lit}, ':', source_record_id)")

    # Typed Silver output table: DECIMAL(18,2) money (§6.2), event_time_index = step (ADR-0002).
    con.execute(
        f"""
        CREATE OR REPLACE TABLE accepted_out AS
        SELECT
            source_record_id,
            {uuid5_expr} AS platform_event_id,
            {sys_lit} AS source_system,
            {sha_lit} AS source_file_sha256,
            source_row_number,
            CAST(trim("step") AS BIGINT) AS step,
            CAST(trim("step") AS BIGINT) AS event_time_index,
            'SYNTHETIC_STEP' AS time_semantics,
            trim("type") AS type,
            CAST(amount_cast AS DECIMAL(18, 2)) AS amount,
            trim("nameOrig") AS nameOrig,
            TRY_CAST(trim("oldbalanceOrg") AS DECIMAL(18, 2)) AS oldbalanceOrg,
            TRY_CAST(trim("newbalanceOrig") AS DECIMAL(18, 2)) AS newbalanceOrig,
            trim("nameDest") AS nameDest,
            TRY_CAST(trim("oldbalanceDest") AS DECIMAL(18, 2)) AS oldbalanceDest,
            TRY_CAST(trim("newbalanceDest") AS DECIMAL(18, 2)) AS newbalanceDest,
            CAST(trim("isFraud") AS INTEGER) AS isFraud,
            TRY_CAST(trim("isFlaggedFraud") AS INTEGER) AS isFlaggedFraud,
            'isFraud' AS label_name,
            CAST(trim("isFraud") AS INTEGER) AS label_value,
            'SIMULATOR_GROUND_TRUTH' AS label_provenance,
            CAST(NULL AS VARCHAR) AS label_available_at,
            {ts_lit} AS ingestion_time_utc,
            {run_lit} AS processing_run_id,
            {ver_lit} AS schema_version,
            bizkey_collision,
            CASE
                WHEN bizkey_collision = 1 OR amount_cast = 0 THEN 'WARN'
                ELSE 'ALLOW'
            END AS quality_action
        FROM accepted_raw
        ORDER BY source_row_number
        """
    )

    con.execute(
        f"""
        CREATE OR REPLACE TABLE quarantined_out AS
        SELECT
            source_record_id,
            {sys_lit} AS source_system,
            {sha_lit} AS source_file_sha256,
            source_row_number,
            "step",
            "type",
            "amount",
            "nameOrig",
            "oldbalanceOrg",
            "newbalanceOrig",
            "nameDest",
            "oldbalanceDest",
            "newbalanceDest",
            "isFraud",
            "isFlaggedFraud",
            {run_lit} AS processing_run_id,
            {ver_lit} AS schema_version,
            {ts_lit} AS decision_timestamp_utc,
            'QUARANTINE' AS quality_action,
            concat_ws(
                ',',
                CASE WHEN amount_bad = 1 THEN 'QR-AMOUNT-NONFINITE' END,
                CASE WHEN step_bad = 1 THEN 'QR-STEP-NONINTEGRAL' END,
                CASE WHEN type_unknown = 1 THEN 'QR-TYPE-UNKNOWN' END,
                CASE WHEN label_invalid = 1 THEN 'QR-LABEL-INVALID' END,
                CASE WHEN id_null = 1 THEN 'QR-NULL-REQUIRED-IDENTIFIER' END
            ) AS quarantine_reason
        FROM quarantined_raw
        ORDER BY source_row_number
        """
    )

    accepted_count = int(con.execute("SELECT COUNT(*) FROM accepted_out").fetchone()[0])
    quarantined_count = int(con.execute("SELECT COUNT(*) FROM quarantined_out").fetchone()[0])
    return accepted_count, quarantined_count, quality_summary


def process_silver(
    *,
    source_path: Path,
    source_id: str,
    data_root: Path,
    run_id: str | None = None,
    staging_root: Path | None = None,
    source_system: str = "paysim",
    transaction_types: frozenset[str] | None = None,
    source_registry_id: str | None = None,
    parser_config: dict | None = None,
    schema_version: str = SILVER_SCHEMA_VERSION,
    expected_row_count: int | None = None,
    publish: bool = True,
) -> SilverResult:
    """Run the full Silver acceptance/quarantine/reject pipeline (§7.2, §8.4).

    Streams validated outputs directly to Parquet via DuckDB on ``staging_root``
    (session disk) and publishes immutably under ``<data_root>/silver/runs/<run_id>``
    before advancing ``<data_root>/silver/current.json``.

    On a run-level ``REJECT`` no Parquet files are committed, no manifest is
    written, and ``silver/current.json`` is never modified.
    """
    source_path = Path(source_path)
    data_root = Path(data_root)
    transaction_types = transaction_types or DEFAULT_TRANSACTION_TYPES
    run_id = (
        run_id or f"silver_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    )
    run_timestamp_utc = _utc_now()

    if not source_path.is_file():
        return SilverResult(
            run_id=run_id,
            run_status=STATUS_REJECT,
            accepted_count=0,
            quarantined_count=0,
            parsed_source_count=0,
            reject_reason=f"Source file not found: {source_path}",
            exit_code=EXIT_INTERNAL_ERROR,
        )

    source_file_sha256 = compute_sha256(source_path)
    con = duckdb.connect(database=":memory:")
    temp_staging_created: Path | None = None

    try:
        clean_input = str(source_path.resolve()).replace("\\", "/")
        con.execute(
            f"CREATE TABLE raw AS "
            f"SELECT * FROM read_csv_auto({_sql_literal(clean_input)}, "
            f"all_varchar=true, hive_partitioning=false)"
        )
        parsed_source_count = int(con.execute("SELECT COUNT(*) FROM raw").fetchone()[0])

        # --- Systemic check 1: Schema match (QR-SCHEMA-MISMATCH -> REJECT) ----
        ok, reason = _validate_source_schema(con)
        if not ok:
            return SilverResult(
                run_id=run_id,
                run_status=STATUS_REJECT,
                accepted_count=0,
                quarantined_count=0,
                parsed_source_count=parsed_source_count,
                source_file_sha256=source_file_sha256,
                schema_version=schema_version,
                reject_reason=reason,
                exit_code=EXIT_REJECT,
                quality_summary={"QR-SCHEMA-MISMATCH": 1},
            )

        # --- Systemic check 2: Expected row count (optional, e.g. 6,362,620) --
        if expected_row_count is not None and parsed_source_count != expected_row_count:
            return SilverResult(
                run_id=run_id,
                run_status=STATUS_REJECT,
                accepted_count=0,
                quarantined_count=0,
                parsed_source_count=parsed_source_count,
                source_file_sha256=source_file_sha256,
                schema_version=schema_version,
                reject_reason=(
                    f"Expected row count mismatch: expected {expected_row_count}, "
                    f"parsed {parsed_source_count}"
                ),
                exit_code=EXIT_REJECT,
                quality_summary={"QR-ROW-COUNT-MISMATCH": 1},
            )

        # Number rows deterministically and assign source_record_id.
        sha_lit = _sql_literal(source_file_sha256)
        con.execute(
            f"""
            CREATE TABLE numbered AS
            SELECT
                *,
                CAST(row_number() OVER () AS BIGINT) AS source_row_number,
                concat({sha_lit}, ':', CAST(row_number() OVER () AS VARCHAR)) AS source_record_id
            FROM raw
            """
        )

        # --- Systemic check 3: Duplicate source_record_id (REJECT) ------------
        dup = int(
            con.execute(
                "SELECT COUNT(*) FROM ("
                "SELECT source_record_id FROM numbered "
                "GROUP BY source_record_id HAVING COUNT(*) > 1"
                ")"
            ).fetchone()[0]
        )
        if dup > 0:
            return SilverResult(
                run_id=run_id,
                run_status=STATUS_REJECT,
                accepted_count=0,
                quarantined_count=0,
                parsed_source_count=parsed_source_count,
                source_file_sha256=source_file_sha256,
                schema_version=schema_version,
                reject_reason=(
                    f"Duplicate source locators detected ({dup}); "
                    f"run rejected per QR-DUPLICATE_SOURCE_LOCATOR"
                ),
                exit_code=EXIT_REJECT,
                quality_summary={"QR-DUPLICATE_SOURCE_LOCATOR": dup},
            )

        accepted_count, quarantined_count, quality_summary = _build_classified_tables(
            con,
            source_file_sha256=source_file_sha256,
            source_system=source_system,
            transaction_types=transaction_types,
            run_id=run_id,
            schema_version=schema_version,
            run_timestamp_utc=run_timestamp_utc,
        )

        # --- Gate P2 accounting invariant -------------------------------------
        if accepted_count + quarantined_count != parsed_source_count:
            return SilverResult(
                run_id=run_id,
                run_status=STATUS_REJECT,
                accepted_count=accepted_count,
                quarantined_count=quarantined_count,
                parsed_source_count=parsed_source_count,
                source_file_sha256=source_file_sha256,
                schema_version=schema_version,
                reject_reason=(
                    f"Accounting failure: accepted({accepted_count}) + "
                    f"quarantined({quarantined_count}) != "
                    f"parsed_source_count({parsed_source_count})"
                ),
                exit_code=EXIT_REJECT,
                quality_summary=quality_summary,
            )

        publication: PublicationResult | None = None
        if publish:
            if staging_root is not None:
                run_staging_dir = Path(staging_root) / run_id
                run_staging_dir.mkdir(parents=True, exist_ok=True)
            else:
                temp_staging_created = Path(tempfile.mkdtemp(prefix=f"frp_silver_{run_id}_"))
                run_staging_dir = temp_staging_created

            accepted_stage = run_staging_dir / "accepted.parquet"
            quarantined_stage = run_staging_dir / "quarantined.parquet"

            acc_sql_path = _sql_literal(str(accepted_stage.resolve()).replace("\\", "/"))
            quar_sql_path = _sql_literal(str(quarantined_stage.resolve()).replace("\\", "/"))

            con.execute(f"COPY accepted_out TO {acc_sql_path} (FORMAT PARQUET)")
            con.execute(f"COPY quarantined_out TO {quar_sql_path} (FORMAT PARQUET)")

            # Verify written Parquet row counts match in-memory counts before committing.
            pq_acc_count = int(
                con.execute(f"SELECT COUNT(*) FROM read_parquet({acc_sql_path})").fetchone()[0]
            )
            pq_quar_count = int(
                con.execute(f"SELECT COUNT(*) FROM read_parquet({quar_sql_path})").fetchone()[0]
            )
            if pq_acc_count != accepted_count or pq_quar_count != quarantined_count:
                return SilverResult(
                    run_id=run_id,
                    run_status=STATUS_REJECT,
                    accepted_count=accepted_count,
                    quarantined_count=quarantined_count,
                    parsed_source_count=parsed_source_count,
                    source_file_sha256=source_file_sha256,
                    schema_version=schema_version,
                    reject_reason=(
                        f"Staged Parquet row count mismatch: "
                        f"accepted({pq_acc_count} vs {accepted_count}), "
                        f"quarantined({pq_quar_count} vs {quarantined_count})"
                    ),
                    exit_code=EXIT_REJECT,
                    quality_summary=quality_summary,
                )

            staged_artifacts = [
                ArtifactRecord(
                    root="FRP_DATA_ROOT",
                    root_relative_path="accepted.parquet",
                    byte_size=accepted_stage.stat().st_size,
                    sha256=sha256_file(accepted_stage),
                    row_count=accepted_count,
                ),
                ArtifactRecord(
                    root="FRP_DATA_ROOT",
                    root_relative_path="quarantined.parquet",
                    byte_size=quarantined_stage.stat().st_size,
                    sha256=sha256_file(quarantined_stage),
                    row_count=quarantined_count,
                ),
            ]

            manifest_extra = {
                "layer": "silver",
                "schema_version": schema_version,
                "source_id": source_id,
                "source_system": source_system,
                "source_file_sha256": source_file_sha256,
                "source_registry_id": source_registry_id,
                "parser_config": dict(parser_config or {"all_varchar": True}),
                "parsed_source_count": parsed_source_count,
                "accepted_count": accepted_count,
                "quarantined_count": quarantined_count,
                "expected_row_count": expected_row_count,
                "quality_summary": quality_summary,
                "run_status": STATUS_COMPLETED,
            }

            publication = publish_run(
                run_id=run_id,
                root="FRP_DATA_ROOT",
                root_path=data_root,
                staging_dir=run_staging_dir,
                artifacts=staged_artifacts,
                manifest_extra=manifest_extra,
                product_subdir="silver",
            )
            if publication.error or not publication.pointer_validated:
                return SilverResult(
                    run_id=run_id,
                    run_status=STATUS_REJECT,
                    accepted_count=accepted_count,
                    quarantined_count=quarantined_count,
                    parsed_source_count=parsed_source_count,
                    source_file_sha256=source_file_sha256,
                    schema_version=schema_version,
                    reject_reason=f"Publication failed: {publication.error}",
                    quality_summary=quality_summary,
                    publication=publication,
                    exit_code=EXIT_INTERNAL_ERROR,
                )

        return SilverResult(
            run_id=run_id,
            run_status=STATUS_COMPLETED,
            accepted_count=accepted_count,
            quarantined_count=quarantined_count,
            parsed_source_count=parsed_source_count,
            source_file_sha256=source_file_sha256,
            schema_version=schema_version,
            quality_summary=quality_summary,
            publication=publication,
            exit_code=EXIT_COMPLETED,
        )

    except Exception as exc:  # noqa: BLE001 — systemic failure -> REJECT
        return SilverResult(
            run_id=run_id,
            run_status=STATUS_REJECT,
            accepted_count=0,
            quarantined_count=0,
            parsed_source_count=0,
            source_file_sha256=source_file_sha256,
            schema_version=schema_version,
            reject_reason=f"Internal error during Silver processing: {exc}",
            exit_code=EXIT_INTERNAL_ERROR,
        )
    finally:
        con.close()
        if temp_staging_created is not None and temp_staging_created.exists():
            shutil.rmtree(temp_staging_created, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for Silver ingestion and publication."""
    parser = argparse.ArgumentParser(description="Silver ingestion and publication (Phase 2)")
    parser.add_argument("--input", required=True, help="Path to the Bronze snapshot CSV")
    parser.add_argument("--source-id", default="paysim", help="Source identifier (default: paysim)")
    parser.add_argument(
        "--data-root",
        default=os.environ.get("FRP_DATA_ROOT"),
        help="Persistent data root (defaults to FRP_DATA_ROOT env var)",
    )
    parser.add_argument(
        "--staging-root",
        default="/content/staging" if Path("/content").exists() else None,
        help="Ephemeral session staging directory (defaults to /content/staging in Colab or temp)",
    )
    parser.add_argument("--run-id", default=None, help="Optional explicit run ID")
    parser.add_argument(
        "--expected-row-count",
        type=int,
        default=None,
        help="Optional expected source row count (e.g. 6362620); rejects on mismatch",
    )
    parser.add_argument(
        "--source-registry-id",
        default="paysim",
        help="Source registry identifier (default: paysim)",
    )
    parser.add_argument(
        "--schema-version",
        default=SILVER_SCHEMA_VERSION,
        help=f"Silver schema version (default: {SILVER_SCHEMA_VERSION})",
    )
    args = parser.parse_args(argv)

    if not args.data_root:
        print("ERROR: --data-root or FRP_DATA_ROOT must be set.", file=sys.stderr)
        return EXIT_INTERNAL_ERROR

    result = process_silver(
        source_path=Path(args.input),
        source_id=args.source_id,
        data_root=Path(args.data_root),
        run_id=args.run_id,
        staging_root=Path(args.staging_root) if args.staging_root else None,
        source_registry_id=args.source_registry_id,
        schema_version=args.schema_version,
        expected_row_count=args.expected_row_count,
        publish=True,
    )

    summary = {
        "run_id": result.run_id,
        "run_status": result.run_status,
        "schema_version": result.schema_version,
        "source_file_sha256": result.source_file_sha256,
        "parsed_source_count": result.parsed_source_count,
        "accepted_count": result.accepted_count,
        "quarantined_count": result.quarantined_count,
        "quality_summary": result.quality_summary,
        "reject_reason": result.reject_reason,
        "manifest_path": result.publication.manifest_path if result.publication else None,
        "manifest_sha256": result.publication.manifest_sha256 if result.publication else None,
        "pointer_validated": result.publication.pointer_validated if result.publication else False,
    }
    print(json.dumps(summary, indent=2))
    return result.exit_code


if __name__ == "__main__":
    sys.exit(main())

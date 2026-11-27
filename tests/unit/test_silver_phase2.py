"""Phase 2 tests for Bronze snapshot, Silver processor, identity, accounting, and Gate P2."""

from __future__ import annotations

import csv
from decimal import Decimal
from pathlib import Path

import duckdb
import yaml

from fraud_risk_platform.bronze.snapshot import (
    EXIT_COMPLETED as BRONZE_EXIT_OK,
)
from fraud_risk_platform.bronze.snapshot import (
    EXIT_REJECT as BRONZE_EXIT_REJECT,
)
from fraud_risk_platform.bronze.snapshot import (
    capture_snapshot,
    compute_sha256,
)
from fraud_risk_platform.bronze.snapshot import (
    main as bronze_main,
)
from fraud_risk_platform.quality.rule_registry import load_quality_rules
from fraud_risk_platform.silver.identity import (
    make_platform_event_id,
    make_source_record_id,
)
from fraud_risk_platform.silver.processor import (
    EXIT_COMPLETED,
    EXIT_REJECT,
    STATUS_COMPLETED,
    STATUS_REJECT,
    process_silver,
)
from fraud_risk_platform.silver.processor import (
    main as silver_main,
)
from fraud_risk_platform.storage.publication import load_current_pointer

HEADER = [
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


def _write_csv(path: Path, rows: list[list[str]], header: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header or HEADER)
        writer.writerows(rows)


def test_identity_deterministic_and_matches_duckdb_parquet(tmp_path: Path) -> None:
    """source_record_id and platform_event_id match Python UUIDv5 bit-for-bit."""
    csv_path = tmp_path / "paysim_small.csv"
    _write_csv(
        csv_path,
        [
            ["42", "PAYMENT", "100.50", "C1", "1000.00", "899.50", "M1", "0.00", "0.00", "0", "0"],
            ["99", "TRANSFER", "0.00", "C2", "0.00", "0.00", "C3", "0.00", "0.00", "1", "0"],
        ],
    )
    data_root = tmp_path / "data"
    staging_root = tmp_path / "staging"
    res = process_silver(
        source_path=csv_path,
        source_id="paysim",
        data_root=data_root,
        run_id="run_id_check",
        staging_root=staging_root,
        expected_row_count=2,
    )
    assert res.run_status == STATUS_COMPLETED
    assert res.exit_code == EXIT_COMPLETED

    pq_path = data_root / "silver" / "runs" / "run_id_check" / "accepted.parquet"
    con = duckdb.connect()
    rows = con.execute(
        f"SELECT source_row_number, source_record_id, platform_event_id, step, "
        f"event_time_index, amount, quality_action FROM read_parquet('{pq_path.as_posix()}') "
        f"ORDER BY source_row_number"
    ).fetchall()
    con.close()

    expected_sha = compute_sha256(csv_path)
    assert len(rows) == 2

    # Row 1: step=42, amount=100.50 (Decimal), ALLOW
    r1_ord, r1_srid, r1_peid, r1_step, r1_eti, r1_amt, r1_qa = rows[0]
    assert r1_srid == make_source_record_id(
        source_file_sha256=expected_sha, parsed_record_ordinal=r1_ord
    )
    assert r1_peid == make_platform_event_id(source_system="paysim", source_record_id=r1_srid)
    assert r1_step == 42
    assert r1_eti == 42  # event_time_index must equal step, not source_row_number!
    assert isinstance(r1_amt, Decimal)
    assert r1_amt == Decimal("100.50")
    assert r1_qa == "ALLOW"

    # Row 2: step=99, amount=0.00 preserved in Silver with WARN (QR-AMOUNT-ZERO)
    r2_ord, r2_srid, r2_peid, r2_step, r2_eti, r2_amt, r2_qa = rows[1]
    assert r2_srid == make_source_record_id(
        source_file_sha256=expected_sha, parsed_record_ordinal=r2_ord
    )
    assert r2_peid == make_platform_event_id(source_system="paysim", source_record_id=r2_srid)
    assert r2_eti == 99
    assert r2_amt == Decimal("0.00")
    assert r2_qa == "WARN"
    assert res.quality_summary["QR-AMOUNT-ZERO_WARN"] == 1


def test_accounting_reconciles_manifest_and_parquet(tmp_path: Path) -> None:
    """accepted + quarantined == parsed_source_count across manifest and Parquet files."""
    csv_path = tmp_path / "mixed.csv"
    _write_csv(
        csv_path,
        [
            # Valid ALLOW
            ["1", "PAYMENT", "10.00", "C1", "100", "90", "M1", "0", "0", "0", "0"],
            # Valid business-key collision pair (2 rows -> WARN, retained in Silver)
            ["2", "TRANSFER", "50.00", "C2", "100", "50", "C3", "0", "50", "1", "0"],
            ["2", "TRANSFER", "50.00", "C2", "100", "50", "C3", "0", "50", "1", "0"],
            # Quarantine: negative/non-numeric amount
            ["3", "CASH_OUT", "-5.00", "C4", "10", "15", "C5", "0", "0", "0", "0"],
            ["4", "CASH_OUT", "NaN", "C6", "10", "10", "C7", "0", "0", "0", "0"],
            # Quarantine: invalid label
            ["5", "DEBIT", "20.00", "C8", "50", "30", "C9", "0", "20", "9", "0"],
            # Quarantine: non-integral step
            ["6.5", "CASH_IN", "20.00", "C10", "50", "70", "C11", "0", "0", "0", "0"],
            # Quarantine: unknown type
            ["7", "WIRE", "20.00", "C12", "50", "30", "C13", "0", "20", "0", "0"],
        ],
    )
    data_root = tmp_path / "data"
    res = process_silver(
        source_path=csv_path,
        source_id="paysim",
        data_root=data_root,
        run_id="run_accounting",
        expected_row_count=8,
    )
    assert res.run_status == STATUS_COMPLETED
    assert res.parsed_source_count == 8
    assert res.accepted_count == 3
    assert res.quarantined_count == 5
    assert res.accepted_count + res.quarantined_count == res.parsed_source_count
    assert res.quality_summary["QR-AMOUNT-NONFINITE"] == 2
    assert res.quality_summary["QR-LABEL-INVALID"] == 1
    assert res.quality_summary["QR-STEP-NONINTEGRAL"] == 1
    assert res.quality_summary["QR-TYPE-UNKNOWN"] == 1
    assert res.quality_summary["QR-BUSINESS-KEY-COLLISION_WARN"] == 2

    pointer, manifest = load_current_pointer(data_root, product_subdir="silver")
    assert pointer.target_run_id == "run_accounting"
    total_counted = manifest["accepted_count"] + manifest["quarantined_count"]
    assert total_counted == manifest["parsed_source_count"]

    # Confirm against actual Parquet row counts on disk.
    con = duckdb.connect()
    acc_pq = data_root / "silver" / "runs" / "run_accounting" / "accepted.parquet"
    quar_pq = data_root / "silver" / "runs" / "run_accounting" / "quarantined.parquet"
    pq_acc = con.execute(f"SELECT COUNT(*) FROM read_parquet('{acc_pq.as_posix()}')").fetchone()[0]
    pq_quar = con.execute(f"SELECT COUNT(*) FROM read_parquet('{quar_pq.as_posix()}')").fetchone()[
        0
    ]
    con.close()
    assert pq_acc == manifest["accepted_count"] == 3
    assert pq_quar == manifest["quarantined_count"] == 5


def test_reject_never_publishes_manifest_or_advances_pointer(tmp_path: Path) -> None:
    """Gate P2 failure-injection: REJECT leaves prior silver/current.json intact."""
    data_root = tmp_path / "data"
    good_csv = tmp_path / "good.csv"
    _write_csv(
        good_csv,
        [["1", "PAYMENT", "10.00", "C1", "100", "90", "M1", "0", "0", "0", "0"]],
    )

    res1 = process_silver(
        source_path=good_csv,
        source_id="paysim",
        data_root=data_root,
        run_id="run_v1",
        expected_row_count=1,
    )
    assert res1.run_status == STATUS_COMPLETED

    # Inject run-level REJECT #1: schema mismatch
    bad_schema_csv = tmp_path / "bad_schema.csv"
    _write_csv(bad_schema_csv, [["1", "oops"]], header=["step", "unexpected_col"])
    res2 = process_silver(
        source_path=bad_schema_csv,
        source_id="paysim",
        data_root=data_root,
        run_id="run_v2_schema_reject",
    )
    assert res2.run_status == STATUS_REJECT
    assert res2.exit_code == EXIT_REJECT
    assert not (data_root / "silver" / "runs" / "run_v2_schema_reject").exists()

    # Inject run-level REJECT #2: expected_row_count mismatch
    res3 = process_silver(
        source_path=good_csv,
        source_id="paysim",
        data_root=data_root,
        run_id="run_v3_count_reject",
        expected_row_count=6362620,
    )
    assert res3.run_status == STATUS_REJECT
    assert res3.exit_code == EXIT_REJECT
    assert not (data_root / "silver" / "runs" / "run_v3_count_reject").exists()

    # silver/current.json still points to run_v1 and validates cleanly.
    pointer, manifest = load_current_pointer(data_root, product_subdir="silver")
    assert pointer.target_run_id == "run_v1"
    assert manifest["run_id"] == "run_v1"


def test_silver_idempotency_logical_record_equality(tmp_path: Path) -> None:
    """Re-running identical input produces logically identical Silver records (§8.6)."""
    data_root = tmp_path / "data"
    csv_path = tmp_path / "idem.csv"
    _write_csv(
        csv_path,
        [
            ["1", "PAYMENT", "12.34", "C1", "100", "87.66", "M1", "0", "0", "0", "0"],
            ["2", "TRANSFER", "99.99", "C2", "99.99", "0", "C3", "0", "99.99", "1", "0"],
        ],
    )

    r1 = process_silver(
        source_path=csv_path, source_id="paysim", data_root=data_root, run_id="run_idem_1"
    )
    r2 = process_silver(
        source_path=csv_path, source_id="paysim", data_root=data_root, run_id="run_idem_2"
    )
    assert r1.run_status == STATUS_COMPLETED
    assert r2.run_status == STATUS_COMPLETED

    p1 = data_root / "silver" / "runs" / "run_idem_1" / "accepted.parquet"
    p2 = data_root / "silver" / "runs" / "run_idem_2" / "accepted.parquet"
    con = duckdb.connect()
    cols = (
        "source_record_id, platform_event_id, source_system, source_file_sha256, "
        "source_row_number, step, event_time_index, time_semantics, type, amount, "
        "nameOrig, nameDest, isFraud, label_name, label_value, label_provenance, "
        "schema_version, bizkey_collision, quality_action"
    )
    rows1 = con.execute(
        f"SELECT {cols} FROM read_parquet('{p1.as_posix()}') ORDER BY source_row_number"
    ).fetchall()
    rows2 = con.execute(
        f"SELECT {cols} FROM read_parquet('{p2.as_posix()}') ORDER BY source_row_number"
    ).fetchall()
    con.close()
    assert rows1 == rows2


def test_bronze_snapshot_readback_and_cli(tmp_path: Path) -> None:
    """Bronze snapshot verifies read-back SHA-256 and supports CLI."""
    raw_csv = tmp_path / "raw.csv"
    _write_csv(
        raw_csv,
        [["1", "PAYMENT", "5.00", "C1", "10", "5", "M1", "0", "0", "0", "0"]],
    )
    data_root = tmp_path / "data"
    expected_sha = compute_sha256(raw_csv)

    snap = capture_snapshot(
        source_path=raw_csv,
        source_id="paysim",
        data_root=data_root,
        expected_sha256=expected_sha,
    )
    assert snap.sha256 == expected_sha
    assert snap.bronze_path == f"bronze/source=paysim/snapshots/{expected_sha}/raw.csv"
    assert (data_root / snap.bronze_path).is_file()
    meta_file = data_root / f"bronze/source=paysim/snapshots/{expected_sha}/snapshot_metadata.json"
    assert meta_file.is_file()

    # CLI happy path
    assert (
        bronze_main(
            [
                "--input",
                str(raw_csv),
                "--source-id",
                "paysim",
                "--data-root",
                str(data_root),
                "--expected-sha256",
                expected_sha,
            ]
        )
        == BRONZE_EXIT_OK
    )

    # CLI expected SHA-256 mismatch -> REJECT
    assert (
        bronze_main(
            [
                "--input",
                str(raw_csv),
                "--source-id",
                "paysim",
                "--data-root",
                str(data_root),
                "--expected-sha256",
                "0" * 64,
            ]
        )
        == BRONZE_EXIT_REJECT
    )

    # Silver CLI end-to-end against Bronze snapshot
    bronze_file = data_root / snap.bronze_path
    assert (
        silver_main(
            [
                "--input",
                str(bronze_file),
                "--source-id",
                "paysim",
                "--data-root",
                str(data_root),
                "--staging-root",
                str(tmp_path / "staging"),
                "--run-id",
                "run_cli_ok",
                "--expected-row-count",
                "1",
            ]
        )
        == EXIT_COMPLETED
    )


def test_quality_rules_yaml_promoted_to_v1_0() -> None:
    """quality_rules.yaml is promoted to schema_version 1.0 with QR-AMOUNT-ZERO as WARN."""
    raw = yaml.safe_load(Path("configs/quality/quality_rules.yaml").read_text(encoding="utf-8"))
    assert raw["schema_version"] == "1.0"
    rules = {r.rule_id: r for r in load_quality_rules()}
    assert rules["QR-AMOUNT-ZERO"].action == "WARN"
    assert rules["QR-BUSINESS-KEY-COLLISION"].action == "WARN"
    assert rules["QR-SCHEMA-MISMATCH"].action == "REJECT"

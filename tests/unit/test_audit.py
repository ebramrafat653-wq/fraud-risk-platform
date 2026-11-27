"""Unit tests for the Phase 1A PaySim source audit script.

Validates:
- Split boundary calculations (exact rational partition per plan §10.3).
- P1 support gate evaluation (plan §1.2 & §10.3).
- In-memory profiling of columns, labels, transaction types, and duplicates.
- Refusal of in-repository report generation.
- CLI exit codes (0 COMPLETED, 1 INTERNAL_ERROR, 2 REJECT, 3 BLOCKED).
"""

from __future__ import annotations

import csv
from fractions import Fraction
from pathlib import Path

import duckdb
import pytest

from fraud_risk_platform.ingestion.audit import (
    EXIT_BLOCKED,
    EXIT_COMPLETED,
    EXIT_INTERNAL_ERROR,
    EXIT_REJECT,
    SPLIT_ORDER,
    STATUS_BLOCKED,
    STATUS_COMPLETED,
    compute_split_boundaries,
    evaluate_p1_gate,
    main,
    profile_columns,
    profile_duplicates,
    profile_label_column,
    profile_numeric_column,
    profile_type_column,
)


def test_compute_split_boundaries_standard() -> None:
    """Verify split boundaries for PaySim standard 743 steps with round-half-to-even."""
    boundaries = compute_split_boundaries(743)
    assert boundaries["TRAIN"] == round(743 * Fraction(3, 5))
    assert boundaries["VAL_MODEL"] == round(743 * Fraction(7, 10))
    assert boundaries["VAL_CAL"] == round(743 * Fraction(4, 5))
    assert boundaries["VAL_THRESH"] == round(743 * Fraction(9, 10))
    assert boundaries["OOT_TEST"] == 743


def test_compute_split_boundaries_monotonic() -> None:
    """Verify boundary indices are monotonically increasing."""
    boundaries = compute_split_boundaries(100)
    prev = 0
    for split_name in SPLIT_ORDER:
        val = boundaries[split_name]
        assert val > prev
        prev = val
    assert prev == 100


def test_evaluate_p1_gate_pass() -> None:
    """Gate passes when TRAIN has >=100 and validation/test splits have >=50."""
    split_counts = {
        "TRAIN": {"positives": 120, "negatives": 1000},
        "VAL_MODEL": {"positives": 55, "negatives": 500},
        "VAL_CAL": {"positives": 60, "negatives": 500},
        "VAL_THRESH": {"positives": 50, "negatives": 500},
        "OOT_TEST": {"positives": 70, "negatives": 500},
    }
    assert evaluate_p1_gate(split_counts) == "PASS"


def test_evaluate_p1_gate_blocked() -> None:
    """Gate is blocked if any split has insufficient fraud positives."""
    split_counts_train_low = {
        "TRAIN": {"positives": 99, "negatives": 1000},
        "VAL_MODEL": {"positives": 50, "negatives": 500},
        "VAL_CAL": {"positives": 50, "negatives": 500},
        "VAL_THRESH": {"positives": 50, "negatives": 500},
        "OOT_TEST": {"positives": 50, "negatives": 500},
    }
    assert evaluate_p1_gate(split_counts_train_low) == "BLOCKED"

    split_counts_other_low = {
        "TRAIN": {"positives": 100, "negatives": 1000},
        "VAL_MODEL": {"positives": 49, "negatives": 500},
        "VAL_CAL": {"positives": 50, "negatives": 500},
        "VAL_THRESH": {"positives": 50, "negatives": 500},
        "OOT_TEST": {"positives": 50, "negatives": 500},
    }
    assert evaluate_p1_gate(split_counts_other_low) == "BLOCKED"


@pytest.fixture
def sample_duckdb():
    con = duckdb.connect(database=":memory:")
    con.execute("""
        CREATE TABLE sample (
            step VARCHAR,
            type VARCHAR,
            amount VARCHAR,
            nameOrig VARCHAR,
            oldbalanceOrg VARCHAR,
            newbalanceOrig VARCHAR,
            nameDest VARCHAR,
            oldbalanceDest VARCHAR,
            newbalanceDest VARCHAR,
            isFraud VARCHAR,
            isFlaggedFraud VARCHAR
        )
    """)
    rows = [
        ("1", "PAYMENT", "100.50", "C1", "1000.00", "899.50", "M1", "0.00", "0.00", "0", "0"),
        ("2", "TRANSFER", "200.00", "C2", "200.00", "0.00", "C3", "0.00", "200.00", "1", "0"),
        ("3", "CASH_OUT", "50.00", "C4", "100.00", "50.00", "C5", "50.00", "100.00", "0", "0"),
        ("4", "DEBIT", "10.00", "C6", "50.00", "40.00", "C7", "10.00", "20.00", "0", "0"),
        ("5", "CASH_IN", "500.00", "C8", "100.00", "600.00", "C9", "1000.00", "500.00", "0", "0"),
    ]
    con.executemany("INSERT INTO sample VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    yield con
    con.close()


def test_profile_columns(sample_duckdb) -> None:
    profile = profile_columns(sample_duckdb, "sample")
    assert profile["columns_match_expected"] is True
    assert len(profile["observed_column_names"]) == 11
    assert profile["column_details"]["step"]["present"] is True


def test_profile_step_column(sample_duckdb) -> None:
    profile = profile_numeric_column(sample_duckdb, "sample", "step")
    assert profile["min"] == "1"
    assert profile["max"] == "5"
    assert profile["invalid_numeric_count"] == 0


def test_profile_numeric_column(sample_duckdb) -> None:
    profile = profile_numeric_column(sample_duckdb, "sample", "amount")
    assert profile["null_count"] == 0
    assert profile["negative_count"] == 0
    assert profile["min"] == "10.00"
    assert profile["max"] == "500.00"


def test_profile_type_column(sample_duckdb) -> None:
    profile = profile_type_column(sample_duckdb, "sample")
    assert profile["present"] is True
    assert profile["counts"]["PAYMENT"] == 1
    assert profile["counts"]["TRANSFER"] == 1
    assert profile["counts"]["CASH_OUT"] == 1
    assert profile["counts"]["DEBIT"] == 1
    assert profile["counts"]["CASH_IN"] == 1
    assert profile["fraud_counts"]["TRANSFER"] == 1
    assert profile["fraud_counts"]["PAYMENT"] == 0


def test_profile_label_column(sample_duckdb) -> None:
    profile = profile_label_column(sample_duckdb, "sample")
    assert profile["present"] is True
    assert profile["row_count"] == 5
    assert profile["positive_count"] == 1
    assert profile["negative_count"] == 4
    assert profile["prevalence"] == 0.2


def test_profile_duplicates(sample_duckdb) -> None:
    profile = profile_duplicates(sample_duckdb, "sample")
    assert profile["exact_duplicates"] == 0
    assert profile["business_key_collisions"] == 0
    assert profile["distinct_business_keys"] == 5


def _create_csv(path: Path, rows: list[list[str]], header: list[str] | None = None) -> None:
    cols = header or [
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
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(cols)
        writer.writerows(rows)


def test_cli_missing_input(tmp_path: Path) -> None:
    report_file = tmp_path / "report.json"
    code = main(
        [
            "--input",
            str(tmp_path / "does_not_exist.csv"),
            "--storage-location",
            "COLAB_EPHEMERAL_DISK",
            "--report-output",
            str(report_file),
        ]
    )
    assert code == EXIT_INTERNAL_ERROR


def test_cli_refuses_in_repo_report(tmp_path: Path) -> None:
    repo_file = Path("docs/evidence/test_report.json").resolve()
    code = main(
        [
            "--input",
            str(tmp_path / "dummy.csv"),
            "--storage-location",
            "COLAB_EPHEMERAL_DISK",
            "--report-output",
            str(repo_file),
        ]
    )
    assert code == EXIT_INTERNAL_ERROR


def test_cli_reject_on_schema_mismatch(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad.csv"
    _create_csv(bad_csv, [["1", "foo"]], header=["step", "unknown_col"])
    report_file = tmp_path / "report.json"
    code = main(
        [
            "--input",
            str(bad_csv),
            "--storage-location",
            "COLAB_EPHEMERAL_DISK",
            "--report-output",
            str(report_file),
        ]
    )
    assert code == EXIT_REJECT
    assert report_file.exists()


def test_cli_blocked_on_p1_gate(tmp_path: Path) -> None:
    csv_path = tmp_path / "small.csv"
    rows = [
        ["1", "PAYMENT", "10.00", "C1", "100", "90", "M1", "0", "0", "0", "0"],
        ["2", "TRANSFER", "20.00", "C2", "100", "80", "C3", "0", "20", "1", "0"],
    ]
    _create_csv(csv_path, rows)
    report_file = tmp_path / "report.json"
    md_file = tmp_path / "report.md"
    code = main(
        [
            "--input",
            str(csv_path),
            "--storage-location",
            "COLAB_EPHEMERAL_DISK",
            "--report-output",
            str(report_file),
            "--markdown-output",
            str(md_file),
        ]
    )
    assert code == EXIT_BLOCKED
    assert report_file.exists()
    assert md_file.exists()

    content = md_file.read_text(encoding="utf-8")
    assert STATUS_BLOCKED in content


def test_cli_completed_with_sufficient_positives(tmp_path: Path) -> None:
    """Generates synthetic data that meets P1 gate thresholds (100 in TRAIN, 50 in others)."""
    csv_path = tmp_path / "adequate.csv"
    rows = []

    def _row(step_num: int, idx: int) -> list[str]:
        return [
            str(step_num),
            "TRANSFER",
            "100.00",
            f"C{step_num}_{idx}",
            "100",
            "0",
            "C99",
            "0",
            "100",
            "1",
            "0",
        ]

    # TRAIN: steps 1..60 -> 180 fraud rows (>=100 required)
    for i in range(1, 61):
        for j in range(3):
            rows.append(_row(i, j))
    # VAL_MODEL: steps 61..70 -> 60 fraud rows (>=50 required)
    for i in range(61, 71):
        for j in range(6):
            rows.append(_row(i, j))
    # VAL_CAL: steps 71..80 -> 60 fraud rows (>=50 required)
    for i in range(71, 81):
        for j in range(6):
            rows.append(_row(i, j))
    # VAL_THRESH: steps 81..90 -> 60 fraud rows (>=50 required)
    for i in range(81, 91):
        for j in range(6):
            rows.append(_row(i, j))
    # OOT_TEST: steps 91..100 -> 60 fraud rows (>=50 required)
    for i in range(91, 101):
        for j in range(6):
            rows.append(_row(i, j))

    _create_csv(csv_path, rows)
    report_file = tmp_path / "report.json"
    md_file = tmp_path / "report.md"
    code = main(
        [
            "--input",
            str(csv_path),
            "--storage-location",
            "COLAB_EPHEMERAL_DISK",
            "--report-output",
            str(report_file),
            "--markdown-output",
            str(md_file),
        ]
    )
    assert code == EXIT_COMPLETED
    assert report_file.exists()
    assert md_file.exists()

    content = md_file.read_text(encoding="utf-8")
    assert STATUS_COMPLETED in content

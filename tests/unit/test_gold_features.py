"""Unit, leakage, deduplication, and fail-closed tests for Gold features (Phase 3)."""

from __future__ import annotations

import csv
import json
from decimal import Decimal
from pathlib import Path

import duckdb
import yaml

from fraud_risk_platform.gold.features import (
    APPROVED_BASELINE_PREDICTORS,
    DEDUP_RULE_NAME,
    DIAGNOSTIC_BALANCE_FEATURES,
    EXIT_COMPLETED,
    EXIT_REJECT,
    FORBIDDEN_TARGET_AND_RULE_COLUMNS,
    POINT_IN_TIME_HISTORY_FEATURES,
    STATUS_COMPLETED,
    STATUS_REJECT,
    _compute_step_split_cutoffs,
    build_gold_features,
)
from fraud_risk_platform.gold.features import (
    main as gold_main,
)
from fraud_risk_platform.silver.processor import process_silver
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


def _write_csv(path: Path, rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(HEADER)
        writer.writerows(rows)


def _read_gold_rows(parquet_path: Path, columns: list[str]) -> list[tuple]:
    con = duckdb.connect()
    cols_sql = ", ".join(columns)
    rows = con.execute(
        f"SELECT {cols_sql} FROM read_parquet('{parquet_path.as_posix()}') "
        f"ORDER BY event_time_index, source_row_number"
    ).fetchall()
    con.close()
    return rows


def test_chronological_splits_match_paysim_743_steps() -> None:
    """Exact rational split cutoffs match verified Phase 1 PaySim boundaries."""
    cutoffs = _compute_step_split_cutoffs(list(range(1, 744)))
    assert cutoffs == {
        "TRAIN": (1, 446),
        "VAL_MODEL": (447, 520),
        "VAL_CAL": (521, 594),
        "VAL_THRESH": (595, 669),
        "OOT_TEST": (670, 743),
    }


def test_future_perturbation_and_same_step_zero_leakage(tmp_path: Path) -> None:
    """Changing future rows or same-step peers never alters past/same-step features (§9.2)."""
    base_rows = [
        # Step 1: C1 -> C9 ($100)
        ["1", "TRANSFER", "100.00", "C1", "500.00", "400.00", "C9", "0.00", "100.00", "0", "0"],
        # Step 2 (two events at SAME step for C1 -> C9; must NOT see each other!)
        ["2", "TRANSFER", "50.00", "C1", "400.00", "350.00", "C9", "100.00", "150.00", "0", "0"],
        ["2", "CASH_OUT", "25.00", "C1", "350.00", "325.00", "C9", "150.00", "175.00", "1", "0"],
        # Step 10 (future relative to steps 1 & 2)
        ["10", "TRANSFER", "200.00", "C1", "325.00", "125.00", "C9", "175.00", "375.00", "0", "0"],
        # Step 50 (future)
        ["50", "PAYMENT", "300.00", "C1", "125.00", "0.00", "M1", "0.00", "0.00", "0", "0"],
    ]

    perturbed_rows = [
        # Steps 1 & 2 identical to base_rows
        base_rows[0],
        base_rows[1],
        base_rows[2],
        # Perturb future rows heavily (1000x amount, flipped labels, extra future events)
        [
            "10",
            "TRANSFER",
            "999999.99",
            "C1",
            "325.00",
            "125.00",
            "C9",
            "175.00",
            "375.00",
            "1",
            "1",
        ],
        [
            "25",
            "CASH_OUT",
            "555555.55",
            "C1",
            "100.00",
            "0.00",
            "C9",
            "0.00",
            "555555.55",
            "1",
            "1",
        ],
        ["50", "PAYMENT", "888888.88", "C1", "125.00", "0.00", "M1", "0.00", "0.00", "1", "1"],
    ]

    root_a = tmp_path / "run_a"
    root_b = tmp_path / "run_b"
    csv_a = tmp_path / "a.csv"
    csv_b = tmp_path / "b.csv"
    _write_csv(csv_a, base_rows)
    _write_csv(csv_b, perturbed_rows)

    assert (
        process_silver(
            source_path=csv_a, source_id="paysim", data_root=root_a, run_id="s_a"
        ).run_status
        == STATUS_COMPLETED
    )
    assert (
        process_silver(
            source_path=csv_b, source_id="paysim", data_root=root_b, run_id="s_b"
        ).run_status
        == STATUS_COMPLETED
    )

    gold_a = build_gold_features(data_root=root_a, run_id="g_a", staging_root=tmp_path / "stg_a")
    gold_b = build_gold_features(data_root=root_b, run_id="g_b", staging_root=tmp_path / "stg_b")
    assert gold_a.run_status == STATUS_COMPLETED
    assert gold_b.run_status == STATUS_COMPLETED

    feature_cols = list(
        APPROVED_BASELINE_PREDICTORS + POINT_IN_TIME_HISTORY_FEATURES + DIAGNOSTIC_BALANCE_FEATURES
    )
    pq_a = root_a / "gold" / "runs" / "g_a" / "ml_point_in_time_dataset.parquet"
    pq_b = root_b / "gold" / "runs" / "g_b" / "ml_point_in_time_dataset.parquet"

    rows_a = _read_gold_rows(pq_a, ["event_time_index", *feature_cols])
    rows_b = _read_gold_rows(pq_b, ["event_time_index", *feature_cols])

    # Past rows (steps 1 and 2, first 3 rows) must be 100% identical despite future perturbation.
    assert rows_a[:3] == rows_b[:3]

    # Verify exact causal window counts on base_rows:
    con = duckdb.connect()
    win_rows = con.execute(
        f"SELECT event_time_index, orig_tx_count_1h, orig_tx_sum_amount_1h, "
        f"orig_tx_count_24h, orig_tx_sum_amount_24h, dest_tx_count_1h "
        f"FROM read_parquet('{pq_a.as_posix()}') ORDER BY event_time_index, source_row_number"
    ).fetchall()
    con.close()

    # Step 1: no prior history -> 0 count, 0.0 sum
    assert win_rows[0] == (1, 0, 0.0, 0, 0.0, 0)
    # Step 2 (both rows): see ONLY step 1 (count=1, sum=100.0), NOT each other!
    assert win_rows[1] == (2, 1, 100.0, 1, 100.0, 1)
    assert win_rows[2] == (2, 1, 100.0, 1, 100.0, 1)
    # Step 10: 1h window (step 9) has 0; 24h window (steps 1..9) has 3 events (100+50+25=175.0)
    assert win_rows[3] == (10, 0, 0.0, 3, 175.0, 0)


def test_target_and_flag_perturbation_zero_feature_impact(tmp_path: Path) -> None:
    """Flipping isFraud and isFlaggedFraud has zero impact on any computed feature (§9.1)."""
    # Structural separation checks (ADR-0004, ADR-0010)
    all_features = set(
        APPROVED_BASELINE_PREDICTORS + POINT_IN_TIME_HISTORY_FEATURES + DIAGNOSTIC_BALANCE_FEATURES
    )
    assert all_features.isdisjoint(FORBIDDEN_TARGET_AND_RULE_COLUMNS)
    assert set(APPROVED_BASELINE_PREDICTORS).isdisjoint(set(DIAGNOSTIC_BALANCE_FEATURES))

    rows_0 = [
        ["1", "TRANSFER", "100.00", "C1", "500.00", "400.00", "C9", "0.00", "100.00", "0", "0"],
        ["2", "CASH_OUT", "50.00", "C1", "400.00", "350.00", "C9", "100.00", "150.00", "0", "0"],
    ]
    rows_1 = [
        ["1", "TRANSFER", "100.00", "C1", "500.00", "400.00", "C9", "0.00", "100.00", "1", "1"],
        ["2", "CASH_OUT", "50.00", "C1", "400.00", "350.00", "C9", "100.00", "150.00", "1", "1"],
    ]

    r0, r1 = tmp_path / "d0", tmp_path / "d1"
    c0, c1 = tmp_path / "c0.csv", tmp_path / "c1.csv"
    _write_csv(c0, rows_0)
    _write_csv(c1, rows_1)

    process_silver(source_path=c0, source_id="paysim", data_root=r0, run_id="s0")
    process_silver(source_path=c1, source_id="paysim", data_root=r1, run_id="s1")
    build_gold_features(data_root=r0, run_id="g0")
    build_gold_features(data_root=r1, run_id="g1")

    cols = list(
        APPROVED_BASELINE_PREDICTORS + POINT_IN_TIME_HISTORY_FEATURES + DIAGNOSTIC_BALANCE_FEATURES
    )
    out0 = _read_gold_rows(r0 / "gold" / "runs" / "g0" / "ml_point_in_time_dataset.parquet", cols)
    out1 = _read_gold_rows(r1 / "gold" / "runs" / "g1" / "ml_point_in_time_dataset.parquet", cols)
    assert out0 == out1


def test_dedup_first_by_source_record_id_and_decimal_reconciliation(tmp_path: Path) -> None:
    """Business-key collisions keep first-by-source_record_id and report excluded count (§7.6)."""
    csv_path = tmp_path / "dup.csv"
    _write_csv(
        csv_path,
        [
            ["1", "PAYMENT", "10.25", "C1", "100.00", "89.75", "M1", "0.00", "0.00", "0", "0"],
            # Business-key duplicate pair (same step, type, amount, nameOrig, nameDest)
            ["2", "TRANSFER", "50.50", "C2", "100.00", "49.50", "C3", "0.00", "50.50", "1", "0"],
            ["2", "TRANSFER", "50.50", "C2", "100.00", "49.50", "C3", "0.00", "50.50", "1", "0"],
        ],
    )
    data_root = tmp_path / "data"
    process_silver(source_path=csv_path, source_id="paysim", data_root=data_root, run_id="s_dup")

    res = build_gold_features(data_root=data_root, run_id="g_dup", expected_row_count=2)
    assert res.run_status == STATUS_COMPLETED
    assert res.silver_accepted_count == 3
    assert res.excluded_duplicate_candidates == 1
    assert res.gold_row_count == 2
    assert Decimal(res.amount_total_decimal) == Decimal("60.75")

    ptr, manifest = load_current_pointer(data_root, product_subdir="gold")
    assert ptr.target_run_id == "g_dup"
    assert manifest["dedup_rule"] == DEDUP_RULE_NAME
    assert manifest["excluded_duplicate_candidates"] == 1
    assert manifest["gold_row_count"] == 2
    assert manifest["upstream_silver_run_id"] == "s_dup"

    # Confirm earliest source_row_number (2, not 3) was kept and amount is Decimal.
    pq = data_root / "gold" / "runs" / "g_dup" / "ml_point_in_time_dataset.parquet"
    rows = _read_gold_rows(pq, ["source_row_number", "amount"])
    assert [r[0] for r in rows] == [1, 2]
    assert all(isinstance(r[1], Decimal) for r in rows)
    assert sum(r[1] for r in rows) == Decimal("60.75")


def test_fail_closed_on_unsupported_silver_schema_version(tmp_path: Path) -> None:
    """Gold fails closed when Silver manifest schema_version is outside MAJOR==1 (§7.5)."""
    csv_path = tmp_path / "v2.csv"
    _write_csv(
        csv_path,
        [["1", "PAYMENT", "10.00", "C1", "100", "90", "M1", "0", "0", "0", "0"]],
    )
    data_root = tmp_path / "data"
    process_silver(
        source_path=csv_path,
        source_id="paysim",
        data_root=data_root,
        run_id="s_v2",
        schema_version="2.0",
    )

    res = build_gold_features(data_root=data_root, run_id="g_v2_reject")
    assert res.run_status == STATUS_REJECT
    assert res.exit_code == EXIT_REJECT
    assert "Unsupported Silver schema_version" in (res.reject_reason or "")
    assert not (data_root / "gold" / "current.json").exists()


def test_failed_gold_build_preserves_prior_gold_current_json(tmp_path: Path) -> None:
    """A rejected Gold build never overwrites a previously verified gold/current.json."""
    csv_path = tmp_path / "ok.csv"
    _write_csv(
        csv_path,
        [["1", "PAYMENT", "10.00", "C1", "100", "90", "M1", "0", "0", "0", "0"]],
    )
    data_root = tmp_path / "data"
    process_silver(source_path=csv_path, source_id="paysim", data_root=data_root, run_id="s_ok")

    res1 = build_gold_features(data_root=data_root, run_id="g_v1")
    assert res1.run_status == STATUS_COMPLETED

    # Corrupt silver/current.json -> next Gold build must fail closed and preserve g_v1.
    (data_root / "silver" / "current.json").write_text("{corrupt", encoding="utf-8")
    res2 = build_gold_features(data_root=data_root, run_id="g_v2_bad")
    assert res2.run_status == STATUS_REJECT
    assert res2.exit_code == EXIT_REJECT

    ptr, manifest = load_current_pointer(data_root, product_subdir="gold")
    assert ptr.target_run_id == "g_v1"
    assert manifest["run_id"] == "g_v1"


def test_gold_cli_and_feature_registry_yaml(tmp_path: Path) -> None:
    """Gold CLI succeeds end-to-end and feature_registry.yaml parses cleanly."""
    reg = yaml.safe_load(Path("configs/features/feature_registry.yaml").read_text(encoding="utf-8"))
    assert reg["feature_registry_version"] == "1.0"
    assert reg["supported_silver_schema_major"] == 1
    assert set(reg["forbidden_target_and_rule_columns"]) == FORBIDDEN_TARGET_AND_RULE_COLUMNS

    csv_path = tmp_path / "cli.csv"
    _write_csv(
        csv_path,
        [["1", "PAYMENT", "25.00", "C1", "100", "75", "M1", "0", "0", "0", "0"]],
    )
    data_root = tmp_path / "data"
    process_silver(source_path=csv_path, source_id="paysim", data_root=data_root, run_id="s_cli")

    code = gold_main(
        [
            "--data-root",
            str(data_root),
            "--staging-root",
            str(tmp_path / "staging"),
            "--run-id",
            "g_cli",
            "--expected-row-count",
            "1",
        ]
    )
    assert code == EXIT_COMPLETED

    meta_path = data_root / "gold" / "runs" / "g_cli" / "feature_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["gold_row_count"] == 1
    assert meta["upstream_silver_run_id"] == "s_cli"

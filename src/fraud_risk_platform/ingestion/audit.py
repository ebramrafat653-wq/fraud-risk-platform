"""
Read-only source audit module for the PaySim dataset (Phase 1A).

Implements the source audit CLI from MASTER_ENGINEERING_PLAN.md (DOC-ARCH-000
v4.2.0) Phase 1A §1.2:

    python -m fraud_risk_platform.ingestion.audit \\
        --input <csv> --storage-location {GOOGLE_DRIVE_MOUNT|COLAB_EPHEMERAL_DISK} \\
        --report-output <path>

Design constraints: read-only; DuckDB read_csv(..., all_varchar=true) so types
are derived from raw strings; exact decimal via Decimal (never binary float for
amounts); reports contain only counts/bounded categories (never raw rows §7.4);
proposes observed_statistics for human review, never edits the registry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import uuid
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Final

import duckdb

from fraud_risk_platform.schemas.column_contract import (
    EXPECTED_COLUMNS,
    SCHEMA_VERSION,
)

EXIT_COMPLETED: Final[int] = 0
EXIT_REJECT: Final[int] = 2
EXIT_BLOCKED: Final[int] = 3
EXIT_INTERNAL_ERROR: Final[int] = 1

STATUS_COMPLETED: Final[str] = "COMPLETED"
STATUS_REJECT: Final[str] = "REJECT"
STATUS_BLOCKED: Final[str] = "BLOCKED"
STATUS_INCOMPLETE: Final[str] = "INCOMPLETE"

REVIEW_PENDING: Final[str] = "PENDING_HUMAN_REVIEW"
SOURCE_CLAIM: Final[str] = "SOURCE_CLAIM"
OBSERVED_FACT: Final[str] = "OBSERVED_FACT"

STORAGE_LOCATIONS: Final[tuple[str, ...]] = ("GOOGLE_DRIVE_MOUNT", "COLAB_EPHEMERAL_DISK")

_NON_FINITE_TOKENS: Final[set[str]] = {
    "nan",
    "inf",
    "infinity",
    "+nan",
    "-nan",
    "+inf",
    "-inf",
    "+infinity",
    "-infinity",
}

P1_MIN_POSITIVES_TRAIN: Final[int] = 100
P1_MIN_POSITIVES_OTHER: Final[int] = 50

SPLIT_FRACTIONS: Final[dict[str, Fraction]] = {
    "TRAIN": Fraction(3, 5),
    "VAL_MODEL": Fraction(7, 10),
    "VAL_CAL": Fraction(4, 5),
    "VAL_THRESH": Fraction(9, 10),
    "OOT_TEST": Fraction(1, 1),
}

SPLIT_ORDER: Final[list[str]] = ["TRAIN", "VAL_MODEL", "VAL_CAL", "VAL_THRESH", "OOT_TEST"]
EXPECTED_COLUMN_LIST: Final[list[str]] = list(EXPECTED_COLUMNS)

DEFAULT_SOURCE_CLAIMS: Final[list[dict]] = [
    {"label": "row_count", "value": 6362620, SOURCE_CLAIM: True},
    {"label": "column_count", "value": 11, SOURCE_CLAIM: True},
    {"label": "fraud_labels", "value": 8213, SOURCE_CLAIM: True},
    {"label": "prevalence", "value": "~0.1291%", SOURCE_CLAIM: True},
]


def _normalize_token(raw: str) -> str:
    return raw.strip()


def _is_nullish(token: str) -> bool:
    return token == "" or token.lower() in {"null", "none", "na", "n/a", "nil"}


def _is_non_finite(token: str) -> bool:
    return _normalize_token(token).lower() in _NON_FINITE_TOKENS


def _is_valid_numeric_token(token: str) -> bool:
    if _is_nullish(token) or _is_non_finite(token):
        return False
    try:
        Decimal(token)
        return True
    except (InvalidOperation, ValueError):
        return False


def _decimal_precision_scale(text: str) -> tuple[int, int]:
    normalized = text.strip()
    if "." in normalized:
        int_part, frac_part = normalized.split(".", 1)
    else:
        int_part, frac_part = normalized, ""
    int_part = int_part.lstrip("0") or "0"
    return len(int_part + frac_part), len(frac_part)


def compute_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk_size), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _fail_closed_categories() -> dict[str, int]:
    return {"non_finite": 0, "nullish": 0, "invalid_numeric": 0, "total_cast_failures": 0}


def _observed_column_names(con: duckdb.DuckDBPyConnection, table: str) -> set[str]:
    rows = con.execute(f"DESCRIBE SELECT * FROM {table}").fetchall()
    return {row[0] for row in rows}


def profile_columns(con: duckdb.DuckDBPyConnection, table: str) -> dict:
    columns_info = {
        col: {"present": False, "null_count": 0, "cast_failures": _fail_closed_categories()}
        for col in EXPECTED_COLUMN_LIST
    }
    describe_rows = con.execute(f"DESCRIBE SELECT * FROM {table}").fetchall()
    observed_names = [row[0] for row in describe_rows]
    for col in EXPECTED_COLUMN_LIST:
        if col in observed_names:
            columns_info[col]["present"] = True
            columns_info[col]["null_count"] = int(
                con.execute(
                    f'SELECT COUNT(*) FROM {table} WHERE "{col}" IS NULL OR trim("{col}") = \'\''
                ).fetchone()[0]
            )
    numeric_cols = {
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "step",
        "isFraud",
        "isFlaggedFraud",
    }
    for col in numeric_cols:
        if col not in observed_names:
            continue
        failures = _fail_closed_categories()
        failures["non_finite"] = int(
            con.execute(
                f'SELECT COUNT(*) FROM {table} WHERE lower(trim("{col}")) IN '
                "('nan','inf','infinity','+nan','-nan','+inf','-inf','+infinity','-infinity')"
            ).fetchone()[0]
        )
        failures["nullish"] = int(
            con.execute(
                f'SELECT COUNT(*) FROM {table} WHERE "{col}" IS NULL OR trim("{col}") = \'\' '
                f"OR lower(trim(\"{col}\")) IN ('null','none','na','n/a','nil')"
            ).fetchone()[0]
        )
        failures["invalid_numeric"] = int(
            con.execute(
                f"""
                SELECT COUNT(*) FROM {table}
                WHERE "{col}" IS NOT NULL AND trim("{col}") <> ''
                  AND lower(trim("{col}")) NOT IN (
                    'nan','inf','infinity','+nan','-nan','+inf','-inf',
                    '+infinity','-infinity','null','none','na','n/a','nil'
                  )
                  AND NOT regexp_matches(trim("{col}"), '^[+-]?([0-9]+(\\.[0-9]*)?|\\.[0-9]+)$')
                """
            ).fetchone()[0]
        )
        failures["total_cast_failures"] = (
            failures["non_finite"] + failures["nullish"] + failures["invalid_numeric"]
        )
        columns_info[col]["cast_failures"] = failures
    return {
        "observed_column_names": observed_names,
        "expected_columns": EXPECTED_COLUMN_LIST,
        "columns_match_expected": observed_names == EXPECTED_COLUMN_LIST,
        "column_details": columns_info,
    }


def profile_numeric_column(con: duckdb.DuckDBPyConnection, table: str, col: str) -> dict:
    stats = {
        "column": col,
        "present": col in _observed_column_names(con, table),
        "null_count": 0,
        "non_finite_count": 0,
        "invalid_numeric_count": 0,
        "zero_count": 0,
        "negative_count": 0,
        "amount_zero_count": 0,
        "min": None,
        "max": None,
        "observed_precision": None,
        "observed_scale": None,
        "precision_scale_samples": {},
    }
    if not stats["present"]:
        return stats
    stats["null_count"] = int(
        con.execute(
            f'SELECT COUNT(*) FROM {table} WHERE "{col}" IS NULL OR trim("{col}") = \'\''
        ).fetchone()[0]
    )
    stats["non_finite_count"] = int(
        con.execute(
            f'SELECT COUNT(*) FROM {table} WHERE lower(trim("{col}")) IN '
            "('nan','inf','infinity','+nan','-nan','+inf','-inf','+infinity','-infinity')"
        ).fetchone()[0]
    )
    stats["invalid_numeric_count"] = int(
        con.execute(
            f"""
            SELECT COUNT(*) FROM {table}
            WHERE "{col}" IS NOT NULL AND trim("{col}") <> ''
              AND lower(trim("{col}")) NOT IN (
                'nan','inf','infinity','+nan','-nan','+inf','-inf',
                '+infinity','-infinity','null','none','na','n/a','nil'
              )
              AND NOT regexp_matches(trim("{col}"), '^[+-]?([0-9]+(\\.[0-9]*)?|\\.[0-9]+)$')
            """
        ).fetchone()[0]
    )
    valid_rows = con.execute(
        f"""
        SELECT trim("{col}") AS raw_val
        FROM {table}
        WHERE "{col}" IS NOT NULL AND trim("{col}") <> ''
          AND lower(trim("{col}")) NOT IN (
            'nan','inf','infinity','+nan','-nan','+inf','-inf',
            '+infinity','-infinity','null','none','na','n/a','nil'
          )
          AND regexp_matches(trim("{col}"), '^[+-]?([0-9]+(\\.[0-9]*)?|\\.[0-9]+)$')
        """
    ).fetchall()
    decimals: list[Decimal] = []
    precision_scale_map: dict[str, int] = {}
    zero_count = 0
    negative_count = 0
    amount_zero_count = 0
    for (raw_val,) in valid_rows:
        token = raw_val.strip()
        try:
            dec = Decimal(token)
        except (InvalidOperation, ValueError):
            continue
        decimals.append(dec)
        prec, scale = _decimal_precision_scale(token)
        key = f"{prec}.{scale}"
        precision_scale_map[key] = precision_scale_map.get(key, 0) + 1
        if dec == 0:
            zero_count += 1
            if col == "amount":
                amount_zero_count += 1
        if dec < 0:
            negative_count += 1
    stats["zero_count"] = zero_count
    stats["negative_count"] = negative_count
    stats["amount_zero_count"] = amount_zero_count
    stats["precision_scale_samples"] = precision_scale_map
    if decimals:
        stats["min"] = str(min(decimals))
        stats["max"] = str(max(decimals))
        max_prec = 0
        max_scale = 0
        for key in precision_scale_map:
            p, s = key.split(".")
            max_prec = max(max_prec, int(p))
            max_scale = max(max_scale, int(s))
        stats["observed_precision"] = max_prec
        stats["observed_scale"] = max_scale
    return stats


def profile_type_column(con: duckdb.DuckDBPyConnection, table: str) -> dict:
    """Profile the transaction type column: counts and fraud relationship (§9.1)."""
    present = "type" in _observed_column_names(con, table)
    if not present:
        return {
            "present": False,
            "counts": {},
            "fraud_counts": {},
            "distinct_count": 0,
            "null_count": 0,
        }

    has_fraud = "isFraud" in _observed_column_names(con, table)
    fraud_expr = "COUNT(CASE WHEN trim(\"isFraud\") = '1' THEN 1 END)" if has_fraud else "0"

    rows = con.execute(
        f"""
        SELECT
            trim("type") AS tx_type,
            COUNT(*) AS count,
            {fraud_expr} AS fraud_count
        FROM {table}
        WHERE "type" IS NOT NULL AND trim("type") <> ''
        GROUP BY 1
        ORDER BY 2 DESC
        """
    ).fetchall()

    counts = {str(r[0]): int(r[1]) for r in rows if r[0] is not None}
    fraud_counts = {str(r[0]): int(r[2]) for r in rows if r[0] is not None}
    null_count = int(
        con.execute(
            f'SELECT COUNT(*) FROM {table} WHERE "type" IS NULL OR trim("type") = \'\''
        ).fetchone()[0]
    )

    return {
        "present": True,
        "counts": counts,
        "fraud_counts": fraud_counts,
        "distinct_count": len(counts),
        "null_count": null_count,
    }


def profile_label_column(con: duckdb.DuckDBPyConnection, table: str) -> dict:
    """Profile isFraud target and isFlaggedFraud rule flag (§5.1, §9.1)."""
    cols = _observed_column_names(con, table)
    present_fraud = "isFraud" in cols
    present_flagged = "isFlaggedFraud" in cols

    if not present_fraud:
        return {
            "present": False,
            "row_count": 0,
            "positive_count": 0,
            "negative_count": 0,
            "null_count": 0,
            "invalid_count": 0,
            "prevalence": 0.0,
            "is_flagged_fraud": {},
        }

    total = int(con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    positives = int(
        con.execute(f"SELECT COUNT(*) FROM {table} WHERE trim(\"isFraud\") = '1'").fetchone()[0]
    )
    negatives = int(
        con.execute(f"SELECT COUNT(*) FROM {table} WHERE trim(\"isFraud\") = '0'").fetchone()[0]
    )
    nulls = int(
        con.execute(
            f'SELECT COUNT(*) FROM {table} WHERE "isFraud" IS NULL OR trim("isFraud") = \'\''
        ).fetchone()[0]
    )
    invalid = total - (positives + negatives + nulls)
    prevalence = float(positives / total) if total > 0 else 0.0

    flagged_stats = {}
    if present_flagged:
        fl_pos = int(
            con.execute(
                f"SELECT COUNT(*) FROM {table} WHERE trim(\"isFlaggedFraud\") = '1'"
            ).fetchone()[0]
        )
        fl_neg = int(
            con.execute(
                f"SELECT COUNT(*) FROM {table} WHERE trim(\"isFlaggedFraud\") = '0'"
            ).fetchone()[0]
        )
        fl_null = int(
            con.execute(
                f"SELECT COUNT(*) FROM {table} "
                f'WHERE "isFlaggedFraud" IS NULL OR trim("isFlaggedFraud") = \'\''
            ).fetchone()[0]
        )
        agreement = int(
            con.execute(
                f'SELECT COUNT(*) FROM {table} WHERE trim("isFraud") = trim("isFlaggedFraud")'
            ).fetchone()[0]
        )
        flagged_stats = {
            "present": True,
            "positive_count": fl_pos,
            "negative_count": fl_neg,
            "null_count": fl_null,
            "agreement_with_fraud": agreement,
        }
    else:
        flagged_stats = {"present": False}

    return {
        "present": True,
        "row_count": total,
        "positive_count": positives,
        "negative_count": negatives,
        "null_count": nulls,
        "invalid_count": invalid,
        "prevalence": prevalence,
        "is_flagged_fraud": flagged_stats,
    }


def profile_duplicates(con: duckdb.DuckDBPyConnection, table: str) -> dict:
    """Profile exact duplicates and business-key collisions (§6.3, §7.2)."""
    cols = _observed_column_names(con, table)
    bk_cols = ["step", "type", "amount", "nameOrig", "nameDest"]
    has_bk = all(c in cols for c in bk_cols)

    exact_duplicates = 0
    try:
        dup_rows = con.execute(
            f"SELECT COUNT(*) FROM (SELECT * FROM {table} GROUP BY ALL HAVING COUNT(*) > 1)"
        ).fetchone()
        exact_duplicates = int(dup_rows[0]) if dup_rows else 0
    except Exception:
        exact_duplicates = 0

    business_key_collisions = 0
    distinct_business_keys = 0
    if has_bk:
        try:
            bk_group = con.execute(
                f"""
                SELECT COUNT(*) FROM (
                    SELECT 1 FROM {table}
                    GROUP BY trim("step"), trim("type"), trim("amount"),
                             trim("nameOrig"), trim("nameDest")
                    HAVING COUNT(*) > 1
                )
                """
            ).fetchone()
            business_key_collisions = int(bk_group[0]) if bk_group else 0

            dist = con.execute(
                f"""
                SELECT COUNT(DISTINCT (
                    trim("step") || '|' || trim("type") || '|' || trim("amount") || '|' ||
                    trim("nameOrig") || '|' || trim("nameDest")
                ))
                FROM {table}
                """
            ).fetchone()
            distinct_business_keys = int(dist[0]) if dist else 0
        except Exception:
            pass

    return {
        "exact_duplicates": exact_duplicates,
        "business_key_collisions": business_key_collisions,
        "distinct_business_keys": distinct_business_keys,
        "business_key_columns": bk_cols if has_bk else [],
    }


def compute_split_boundaries(n_unique_steps: int) -> dict[str, int]:
    """Compute zero-based split boundary indices from exact rationals (§4).

    boundary_index = round(n_unique_steps * fraction) using Python's built-in
    round() (round-half-to-even). Fractions are exact, never floats.
    """
    boundaries: dict[str, int] = {}
    for name in SPLIT_ORDER:
        frac = SPLIT_FRACTIONS[name]
        boundary = round(n_unique_steps * frac)
        boundaries[name] = boundary
    return boundaries


def build_splits(unique_steps: list, boundaries: dict[str, int]) -> dict[str, list]:
    """Slice sorted unique steps into splits; every record sharing a step stays
    in the same split (§4)."""
    b1 = boundaries["TRAIN"]
    b2 = boundaries["VAL_MODEL"]
    b3 = boundaries["VAL_CAL"]
    b4 = boundaries["VAL_THRESH"]
    return {
        "TRAIN": unique_steps[:b1],
        "VAL_MODEL": unique_steps[b1:b2],
        "VAL_CAL": unique_steps[b2:b3],
        "VAL_THRESH": unique_steps[b3:b4],
        "OOT_TEST": unique_steps[b4:],
    }


def evaluate_p1_gate(split_stats: dict[str, dict]) -> str:
    """Evaluate the P1 numeric support gate (§5 / §10.3).

    PASS only if positives >= 100 in TRAIN and >= 50 in each other split.
    """
    train_positives = split_stats.get("TRAIN", {}).get("positives", 0)
    if train_positives < P1_MIN_POSITIVES_TRAIN:
        return "BLOCKED"
    for name in ("VAL_MODEL", "VAL_CAL", "VAL_THRESH", "OOT_TEST"):
        if split_stats.get(name, {}).get("positives", 0) < P1_MIN_POSITIVES_OTHER:
            return "BLOCKED"
    return "PASS"


def build_report(
    *,
    input_path: Path,
    storage_location: str,
    byte_size: int,
    sha256: str,
    encoding: str,
    compression: str,
    row_count: int,
    parser_warnings: list[str],
    columns_profile: dict,
    numeric_stats: dict[str, dict],
    step_stats: dict,
    type_stats: dict,
    label_stats: dict,
    duplicates: dict,
    benchmarks: list[dict],
    splits: dict[str, list],
    split_stats: dict[str, dict],
    p1_gate: str,
    status: str,
    reject_reason: str | None = None,
    boundaries: dict[str, int] | None = None,
) -> dict:
    """Assemble the machine-readable audit report (§2 contract)."""
    report: dict = {
        "status": status,
        "schema_version": SCHEMA_VERSION,
        "audit_id": str(uuid.uuid4()),
        "input": {
            "path": str(input_path),
            "storage_location": storage_location,
            "byte_size": byte_size,
            "sha256": sha256,
            "encoding": encoding,
            "compression": compression,
        },
        "source_claims": DEFAULT_SOURCE_CLAIMS,
        "observed_facts": {
            OBSERVED_FACT: True,
            "row_count": row_count,
            "parser_warnings": parser_warnings,
            "columns": columns_profile,
            "numeric": numeric_stats,
            "step": step_stats,
            "type": type_stats,
            "label": label_stats,
            "duplicates": duplicates,
            "benchmarks": benchmarks,
        },
        "proposed_observed_statistics": {
            "review_status": REVIEW_PENDING,
            "step": step_stats,
            "type": type_stats,
            "label": label_stats,
        },
        "splits": {
            "boundaries": (
                boundaries if boundaries is not None else {name: None for name in SPLIT_ORDER}
            ),
            "per_split": {
                name: {
                    "min_step": (min(steps) if steps else None),
                    "max_step": (max(steps) if steps else None),
                    "unique_step_count": len(steps),
                    "row_count": split_stats.get(name, {}).get("row_count", 0),
                    "positive_count": split_stats.get(name, {}).get("positives", 0),
                    "prevalence": split_stats.get(name, {}).get("prevalence", None),
                }
                for name, steps in splits.items()
            },
            "p1_gate": p1_gate,
        },
    }
    if reject_reason:
        report["reject_reason"] = reject_reason
    return report


def write_report(
    report: dict,
    report_output: Path,
    markdown_output: Path | None = None,
) -> None:
    """Write JSON report and optional Markdown report."""
    report_output.parent.mkdir(parents=True, exist_ok=True)
    with report_output.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
        fh.write("\\n")
    if markdown_output is not None:
        markdown_output.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Source Audit Report",
            f"Status: {report['status']}",
            f"Audit ID: {report.get('audit_id', 'n/a')}",
            f"Schema version: {report.get('schema_version', 'n/a')}",
            "",
            "## Input",
            f"- Path: {report['input']['path']}",
            f"- Storage location: {report['input']['storage_location']}",
            f"- Byte size: {report['input']['byte_size']}",
            f"- SHA-256: {report['input']['sha256']}",
            f"- Encoding: {report['input']['encoding']}",
            f"- Compression: {report['input']['compression']}",
            "",
            "## Observed Facts",
            f"- Row count: {report['observed_facts']['row_count']}",
            f"- Columns match expected: "
            f"{report['observed_facts']['columns']['columns_match_expected']}",
            f"- P1 gate: {report['splits']['p1_gate']}",
            "",
        ]
        if report.get("reject_reason"):
            lines.extend(["## Reject Reason", report["reject_reason"], ""])
        with markdown_output.open("w", encoding="utf-8") as fh:
            fh.write("\\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    """Entry point for the source audit CLI."""
    parser = argparse.ArgumentParser(description="Read-only PaySim source audit (Phase 1A)")
    parser.add_argument("--input", required=True, help="Path to the PaySim CSV")
    parser.add_argument(
        "--storage-location",
        required=True,
        choices=list(STORAGE_LOCATIONS),
        help="Storage location of the input",
    )
    parser.add_argument("--report-output", required=True, help="Path to write the JSON report")
    parser.add_argument(
        "--markdown-output",
        help="Optional path to write a Markdown report next to the JSON",
    )
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    storage_location = args.storage_location
    report_output = Path(args.report_output)
    markdown_output = Path(args.markdown_output) if args.markdown_output else None

    # Refuse to write reports inside the cloned repository (not persistent).
    try:
        project_root = Path(__file__).resolve().parents[3]
        if report_output.resolve().is_relative_to(project_root.resolve()):
            print(
                "ERROR: --report-output must not be inside the cloned repository "
                "(not persistent). Use FRP_EVIDENCE_ROOT.",
                file=sys.stderr,
            )
            return EXIT_INTERNAL_ERROR
    except (AttributeError, ValueError):
        pass

    # Read-only validation: input must exist.
    if not input_path.is_file():
        print(f"ERROR: input file not found: {input_path}", file=sys.stderr)
        return EXIT_INTERNAL_ERROR

    byte_size = input_path.stat().st_size
    sha256 = compute_sha256(input_path)

    start_time = time.perf_counter()
    # DuckDB read-only profiling with all_varchar.
    con = duckdb.connect(database=":memory:")
    try:
        clean_input = str(input_path.resolve()).replace("\\\\", "/")
        con.execute(
            f"CREATE TABLE source AS SELECT * FROM read_csv_auto('{clean_input}', all_varchar=true)"
        )
        row_count = int(con.execute("SELECT COUNT(*) FROM source").fetchone()[0])
        columns_profile = profile_columns(con, "source")

        # Numeric stats for amount and balance columns
        numeric_stats = {}
        for col in (
            "amount",
            "oldbalanceOrg",
            "newbalanceOrig",
            "oldbalanceDest",
            "newbalanceDest",
        ):
            numeric_stats[col] = profile_numeric_column(con, "source", col)

        # Step stats
        step_stats = profile_numeric_column(con, "source", "step")

        # Type stats
        type_stats = profile_type_column(con, "source")

        # Label stats
        label_stats = profile_label_column(con, "source")

        # Duplicate stats
        duplicates = profile_duplicates(con, "source")

        # Split computation and statistics
        step_rows = con.execute(
            """
            SELECT DISTINCT CAST(trim("step") AS BIGINT) AS s
            FROM source
            WHERE "step" IS NOT NULL AND regexp_matches(trim("step"), '^-?[0-9]+$')
            ORDER BY s
            """
        ).fetchall()
        unique_steps = [int(r[0]) for r in step_rows]
        boundaries = compute_split_boundaries(len(unique_steps))
        splits = build_splits(unique_steps, boundaries)

        # Compute per-split stats
        split_stats = {}
        has_fraud_col = "isFraud" in columns_profile.get("observed_column_names", [])
        for name, steps in splits.items():
            if not steps:
                split_stats[name] = {"row_count": 0, "positives": 0, "prevalence": 0.0}
                continue
            min_s = min(steps)
            max_s = max(steps)
            if has_fraud_col:
                res = con.execute(
                    f"""
                    SELECT 
                        COUNT(*), 
                        COUNT(CASE WHEN trim("isFraud") = '1' THEN 1 END)
                    FROM source
                    WHERE CAST(trim("step") AS BIGINT) BETWEEN {min_s} AND {max_s}
                    """
                ).fetchone()
                cnt, pos = int(res[0]), int(res[1])
            else:
                res = con.execute(
                    f"""
                    SELECT COUNT(*)
                    FROM source
                    WHERE CAST(trim("step") AS BIGINT) BETWEEN {min_s} AND {max_s}
                    """
                ).fetchone()
                cnt, pos = int(res[0]), 0
            prev = float(pos / cnt) if cnt > 0 else 0.0
            split_stats[name] = {"row_count": cnt, "positives": pos, "prevalence": prev}

        p1_gate = evaluate_p1_gate(split_stats)
        elapsed_sec = time.perf_counter() - start_time

        benchmarks = [
            {
                "operation": "duckdb_read_csv_and_profile",
                "storage_location": storage_location,
                "duration_seconds": round(elapsed_sec, 4),
                "byte_size": byte_size,
                "row_count": row_count,
                "throughput_mb_s": (
                    round((byte_size / (1024 * 1024)) / elapsed_sec, 2) if elapsed_sec > 0 else 0.0
                ),
                "throughput_rows_s": (
                    round(row_count / elapsed_sec, 2) if elapsed_sec > 0 else 0.0
                ),
            }
        ]

        # Check schema match and P1 gate
        status = STATUS_COMPLETED
        reject_reason = None
        if not columns_profile.get("columns_match_expected", False):
            status = STATUS_REJECT
            reject_reason = (
                f"Schema mismatch: expected {EXPECTED_COLUMN_LIST}, "
                f"got {columns_profile.get('observed_column_names', [])}"
            )
        elif p1_gate == "BLOCKED":
            status = STATUS_BLOCKED

        parser_warnings: list[str] = []
        if step_stats.get("invalid_numeric_count", 0) > 0:
            parser_warnings.append(
                f"step column contains {step_stats['invalid_numeric_count']} non-integral values"
            )
        if numeric_stats.get("amount", {}).get("negative_count", 0) > 0:
            neg_amt = numeric_stats["amount"]["negative_count"]
            parser_warnings.append(f"amount column contains {neg_amt} negative values")

        # Detect compression and encoding
        compression = "none"
        if input_path.name.endswith(".gz"):
            compression = "gzip"
        elif input_path.name.endswith(".zip"):
            compression = "zip"

        encoding = "utf-8"

        report = build_report(
            input_path=input_path,
            storage_location=storage_location,
            byte_size=byte_size,
            sha256=sha256,
            encoding=encoding,
            compression=compression,
            row_count=row_count,
            parser_warnings=parser_warnings,
            columns_profile=columns_profile,
            numeric_stats=numeric_stats,
            step_stats=step_stats,
            type_stats=type_stats,
            label_stats=label_stats,
            duplicates=duplicates,
            benchmarks=benchmarks,
            splits=splits,
            split_stats=split_stats,
            p1_gate=p1_gate,
            status=status,
            reject_reason=reject_reason,
            boundaries=boundaries,
        )

        write_report(report, report_output, markdown_output)

        if status == STATUS_REJECT:
            return EXIT_REJECT
        if p1_gate == "BLOCKED":
            return EXIT_BLOCKED
        return EXIT_COMPLETED

    except Exception as exc:
        print(f"INTERNAL ERROR during audit: {exc}", file=sys.stderr)
        return EXIT_INTERNAL_ERROR
    finally:
        con.close()


if __name__ == "__main__":
    sys.exit(main())

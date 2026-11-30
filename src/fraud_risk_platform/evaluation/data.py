"""Read-only ``OOT_TEST`` projection for Phase 5 (§10.2 step 7).

Phase 4's loader refuses ``OOT_TEST`` by design; this module is the *only*
reader of that split. It projects just the columns needed for scoring and
slicing, casts predictors to ``float32`` inside DuckDB, and never fits anything.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import duckdb
import numpy as np

OOT_SPLIT: Final[str] = "OOT_TEST"
LABEL_COLUMN: Final[str] = "label_value"
FLAG_COLUMN: Final[str] = "is_flagged_fraud_benchmark"
TYPE_COLUMN: Final[str] = "type"
AMOUNT_COLUMN: Final[str] = "amount"
STEP_COLUMN: Final[str] = "event_time_index"


class OOTDataError(RuntimeError):
    """Raised when the holdout split cannot be read or is inconsistent."""


@dataclass
class OOTData:
    features: tuple[str, ...]
    X: np.ndarray  # float32, NaN for missing
    y: np.ndarray  # int8 labels
    flag: np.ndarray  # int8 source isFlaggedFraud benchmark (never a predictor)
    types: np.ndarray  # str
    amount: np.ndarray  # float64 true amount (for cost / tiers)
    steps: np.ndarray  # int64 event_time_index

    @property
    def n_rows(self) -> int:
        return int(self.y.shape[0])

    def columns(self, names: tuple[str, ...]) -> np.ndarray:
        idx = [self.features.index(n) for n in names]
        return self.X[:, idx]


def _lit(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def load_oot_test(
    parquet_path: Path,
    features: tuple[str, ...],
    *,
    expected_rows: int | None = None,
    expected_bounds: dict | None = None,
) -> OOTData:
    """Project the ``OOT_TEST`` rows of the Gold dataset (no fitting, no mutation)."""
    path_str = str(Path(parquet_path).resolve()).replace("\\", "/")
    con = duckdb.connect(database=":memory:")
    try:
        describe = f"DESCRIBE SELECT * FROM read_parquet({_lit(path_str)})"
        have = {str(r[0]) for r in con.execute(describe).fetchall()}
        need = [
            "split",
            LABEL_COLUMN,
            FLAG_COLUMN,
            TYPE_COLUMN,
            AMOUNT_COLUMN,
            STEP_COLUMN,
            *features,
        ]
        missing = [c for c in need if c not in have]
        if missing:
            raise OOTDataError(f"Gold dataset is missing columns for evaluation: {missing}")

        feat_sql = ", ".join(
            f"COALESCE(CAST({_q(f)} AS FLOAT), 'NaN'::FLOAT) AS {_q(f)}" for f in features
        )
        query = (
            f"SELECT CAST({_q(LABEL_COLUMN)} AS TINYINT) AS {_q(LABEL_COLUMN)}, "
            f"COALESCE(CAST({_q(FLAG_COLUMN)} AS TINYINT), 0) AS {_q(FLAG_COLUMN)}, "
            f"CAST({_q(TYPE_COLUMN)} AS VARCHAR) AS {_q(TYPE_COLUMN)}, "
            f"CAST({_q(AMOUNT_COLUMN)} AS DOUBLE) AS {_q(AMOUNT_COLUMN)}, "
            f"CAST({_q(STEP_COLUMN)} AS BIGINT) AS {_q(STEP_COLUMN)}, {feat_sql} "
            f"FROM read_parquet({_lit(path_str)}) WHERE {_q('split')} = {_lit(OOT_SPLIT)}"
        )
        arrays = con.execute(query).fetchnumpy()
    finally:
        con.close()

    y = np.asarray(arrays[LABEL_COLUMN], dtype=np.int8)
    if y.size == 0:
        raise OOTDataError("OOT_TEST split is empty")
    if not np.isin(y, (0, 1)).all():
        raise OOTDataError("OOT_TEST contains non-binary label_value")
    if expected_rows is not None and int(expected_rows) != y.size:
        raise OOTDataError(f"OOT_TEST row count {y.size} != Gold manifest {expected_rows}")

    steps = np.asarray(arrays[STEP_COLUMN], dtype=np.int64)
    if expected_bounds and (
        int(expected_bounds["min_step"]) != int(steps.min())
        or int(expected_bounds["max_step"]) != int(steps.max())
    ):
        raise OOTDataError(
            f"OOT_TEST step range [{steps.min()}..{steps.max()}] != recorded {expected_bounds}"
        )

    X = np.empty((y.size, len(features)), dtype=np.float32)
    for j, name in enumerate(features):
        X[:, j] = np.asarray(arrays[name], dtype=np.float32)
    return OOTData(
        features=tuple(features),
        X=X,
        y=y,
        flag=np.asarray(arrays[FLAG_COLUMN], dtype=np.int8),
        types=np.asarray(arrays[TYPE_COLUMN]).astype(str),
        amount=np.asarray(arrays[AMOUNT_COLUMN], dtype=np.float64),
        steps=steps,
    )

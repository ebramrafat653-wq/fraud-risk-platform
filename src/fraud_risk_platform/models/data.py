"""Memory-safe Gold loading for Phase 4 (§10.2).

The Gold dataset is resolved strictly through ``gold/current.json``. Only the
``split`` filter column, ``label_value`` and the approved predictor columns are
projected, one split at a time, cast to ``float32`` inside DuckDB. ``OOT_TEST``
is never selectable: the query builder refuses it, so its rows are never read.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import duckdb
import numpy as np

from fraud_risk_platform.storage.publication import load_current_pointer

TRAINING_SPLITS: Final[tuple[str, ...]] = ("TRAIN", "VAL_MODEL", "VAL_CAL", "VAL_THRESH")
FINAL_HOLDOUT_SPLIT: Final[str] = "OOT_TEST"
LABEL_COLUMN: Final[str] = "label_value"
SPLIT_COLUMN: Final[str] = "split"


class GoldDataError(RuntimeError):
    """Raised when the Gold dataset cannot be resolved or is inconsistent."""


@dataclass
class SplitData:
    """Feature matrix (float32, NaN for missing) and binary labels for one split."""

    name: str
    X: np.ndarray
    y: np.ndarray

    @property
    def n_rows(self) -> int:
        return int(self.y.shape[0])

    @property
    def n_positive(self) -> int:
        return int(self.y.sum())


@dataclass
class GoldTrainingData:
    """Phase 4 training splits plus Gold lineage (never includes ``OOT_TEST``)."""

    features: tuple[str, ...]
    splits: dict[str, SplitData]
    gold_run_id: str
    gold_manifest_sha256: str
    gold_manifest: dict
    gold_feature_metadata: dict = field(default_factory=dict)


def _sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def build_split_query(parquet_path: str, features: tuple[str, ...], split: str) -> str:
    """Return the DuckDB projection query for one *training* split.

    ``OOT_TEST`` (and any unknown split) is refused so the final holdout can
    never be read by Phase 4.
    """
    if split == FINAL_HOLDOUT_SPLIT or split not in TRAINING_SPLITS:
        raise GoldDataError(f"Split {split!r} is not readable in Phase 4 training")
    cols = ", ".join(
        f"COALESCE(CAST({_quote_ident(f)} AS FLOAT), 'NaN'::FLOAT) AS {_quote_ident(f)}"
        for f in features
    )
    return (
        f"SELECT CAST({_quote_ident(LABEL_COLUMN)} AS TINYINT) AS {_quote_ident(LABEL_COLUMN)}, "
        f"{cols} FROM read_parquet({_sql_literal(parquet_path)}) "
        f"WHERE {_quote_ident(SPLIT_COLUMN)} = {_sql_literal(split)} "
        f"AND {_quote_ident(SPLIT_COLUMN)} <> {_sql_literal(FINAL_HOLDOUT_SPLIT)}"
    )


def resolve_gold(data_root: Path) -> tuple[Path, str, str, dict, dict]:
    """Resolve the active Gold run via ``load_current_pointer`` (fail-closed).

    Returns ``(parquet_path, run_id, manifest_sha256, manifest, feature_metadata)``.
    """
    data_root = Path(data_root)
    pointer, manifest = load_current_pointer(data_root, "gold")
    parquet_rel = None
    meta_rel = None
    for art in manifest.get("artifacts", []):
        rel = str(art.get("root_relative_path", ""))
        if rel.endswith("ml_point_in_time_dataset.parquet"):
            parquet_rel = rel
        elif rel.endswith("feature_metadata.json"):
            meta_rel = rel
    if parquet_rel is None:
        raise GoldDataError("Gold manifest has no ml_point_in_time_dataset.parquet artifact")

    metadata: dict = {}
    if meta_rel is not None:
        metadata = json.loads((data_root / meta_rel).read_text(encoding="utf-8"))
    return (
        data_root / parquet_rel,
        pointer.target_run_id,
        pointer.manifest_sha256,
        manifest,
        metadata,
    )


def load_gold_training_data(
    data_root: Path,
    features: tuple[str, ...],
    *,
    splits: tuple[str, ...] = TRAINING_SPLITS,
) -> GoldTrainingData:
    """Load the training splits of the active Gold run (``OOT_TEST`` never read)."""
    parquet_path, run_id, manifest_sha, manifest, metadata = resolve_gold(Path(data_root))
    path_str = str(parquet_path.resolve()).replace("\\", "/")

    con = duckdb.connect(database=":memory:")
    try:
        describe_sql = f"DESCRIBE SELECT * FROM read_parquet({_sql_literal(path_str)})"
        schema_cols = {str(r[0]) for r in con.execute(describe_sql).fetchall()}
        missing = [c for c in (SPLIT_COLUMN, LABEL_COLUMN, *features) if c not in schema_cols]
        if missing:
            raise GoldDataError(f"Gold dataset is missing required columns: {missing}")

        loaded: dict[str, SplitData] = {}
        for split in splits:
            query = build_split_query(path_str, features, split)
            arrays = con.execute(query).fetchnumpy()
            y = np.asarray(arrays[LABEL_COLUMN], dtype=np.int8)
            if y.size and not np.isin(y, (0, 1)).all():
                raise GoldDataError(f"Split {split} contains non-binary label_value")
            X = np.empty((y.shape[0], len(features)), dtype=np.float32)
            for j, name in enumerate(features):
                X[:, j] = np.asarray(arrays[name], dtype=np.float32)
            del arrays
            loaded[split] = SplitData(name=split, X=X, y=y)
    finally:
        con.close()

    expected = manifest.get("split_row_counts", {})
    for split, data in loaded.items():
        if split in expected and int(expected[split]) != data.n_rows:
            raise GoldDataError(
                f"Split {split} row count {data.n_rows} != Gold manifest {expected[split]}"
            )

    return GoldTrainingData(
        features=tuple(features),
        splits=loaded,
        gold_run_id=run_id,
        gold_manifest_sha256=manifest_sha,
        gold_manifest=manifest,
        gold_feature_metadata=metadata,
    )

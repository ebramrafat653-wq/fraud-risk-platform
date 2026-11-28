"""Inference bundle: estimator + calibrator + frozen threshold + feature contract (§10.4, §10.6)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import joblib
import numpy as np

from fraud_risk_platform.storage.publication import load_current_pointer

BUNDLE_FILENAME: Final[str] = "model_bundle.joblib"
METADATA_FILENAME: Final[str] = "bundle_metadata.json"
MODELS_ROOT_NAME: Final[str] = "FRP_MODELS_ROOT"
RELEASES_SUBDIR: Final[str] = "releases"


class BundleError(RuntimeError):
    """Raised when a bundle is invalid or cannot be loaded."""


@dataclass
class InferenceBundle:
    """Frozen scoring recipe. Feature order is the approved contract order."""

    features: tuple[str, ...]
    estimator: Any
    calibrator: Any
    threshold: float
    metadata: dict = field(default_factory=dict)

    def _check(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != len(self.features):
            raise BundleError(
                f"Expected a 2-D matrix with {len(self.features)} columns in order "
                f"{list(self.features)}; got shape {arr.shape}"
            )
        return arr

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        return self.estimator.predict_proba(self._check(X))[:, 1]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Calibrated fraud probability."""
        return self.calibrator.predict(self.predict_raw(X))

    def predict_block(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X) >= self.threshold


def save_bundle(bundle: InferenceBundle, directory: Path) -> tuple[Path, Path]:
    """Write ``model_bundle.joblib`` and human-readable ``bundle_metadata.json``."""
    directory.mkdir(parents=True, exist_ok=True)
    bundle_path = directory / BUNDLE_FILENAME
    meta_path = directory / METADATA_FILENAME
    joblib.dump(
        {
            "features": list(bundle.features),
            "estimator": bundle.estimator,
            "calibrator": bundle.calibrator,
            "threshold": bundle.threshold,
        },
        bundle_path,
        compress=3,
    )
    meta_path.write_text(
        json.dumps(bundle.metadata, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    return bundle_path, meta_path


def load_bundle(models_root: Path) -> InferenceBundle:
    """Load the active bundle strictly via ``current.json`` (hashes verified before unpickling)."""
    models_root = Path(models_root)
    pointer, manifest = load_current_pointer(
        models_root, RELEASES_SUBDIR, root_name=MODELS_ROOT_NAME
    )
    bundle_rel = meta_rel = None
    for art in manifest.get("artifacts", []):
        rel = str(art["root_relative_path"])
        if rel.endswith(BUNDLE_FILENAME):
            bundle_rel = rel
        elif rel.endswith(METADATA_FILENAME):
            meta_rel = rel
    if bundle_rel is None or meta_rel is None:
        raise BundleError(f"Release {pointer.target_run_id} is missing bundle artifacts")

    payload = joblib.load(models_root / bundle_rel)
    metadata = json.loads((models_root / meta_rel).read_text(encoding="utf-8"))
    return InferenceBundle(
        features=tuple(payload["features"]),
        estimator=payload["estimator"],
        calibrator=payload["calibrator"],
        threshold=float(payload["threshold"]),
        metadata=metadata,
    )

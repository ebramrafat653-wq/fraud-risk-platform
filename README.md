# Fraud Risk Platform

End-to-end, fail-closed financial fraud detection and risk intelligence platform built on the PaySim dataset, governed by [DOC-ARCH-000 (`MASTER_ENGINEERING_PLAN.md`)](docs/architecture/MASTER_ENGINEERING_PLAN.md) and Architecture Decision Records ([`docs/decisions/`](docs/decisions/)).

## End-to-End Medallion Architecture

```mermaid
flowchart LR
    Raw["Raw CSV<br/>PaySim 6.36M rows"] --> P1["Phase 1: Source Audit<br/>SHA-256 & Split Gate"]
    P1 --> Bronze["Phase 2: Bronze<br/>Immutable Snapshot"]
    Bronze --> Silver["Phase 2: Silver<br/>Typed, Quality-Checked<br/>silver/current.json"]
    Silver --> Gold["Phase 3: Gold<br/>28 Causal PIT Features<br/>gold/current.json"]
    Gold --> Train["Phase 4: Model Training<br/>LightGBM + OOF Calibration<br/>+ Cost Threshold<br/>models/current.json"]
    Train --> Eval["Phase 5: OOT Evaluation<br/>Single-Use OOT_TEST<br/>Baselines & TreeSHAP<br/>evaluation/current.json"]
    Train --> API["Phase 6: FastAPI Service<br/>/health, /score, /score/batch<br/>Strict 28-Feature Contract"]
    Gold --> Drift["Phase 6: Drift Monitor<br/>Feature & Score PSI<br/>Prevalence & Alert Shift"]
    Train --> Drift
```

**Core Engineering Guarantees:**
- **Fail-Closed Atomic Publication:** Every layer (Silver, Gold, Models, Evaluation) writes immutable run directories, verifies read-back SHA-256 hashes, and promotes `current.json` atomically. Readers never scan directories.
- **Zero Temporal or Target Leakage:** Point-in-time rolling windows use DuckDB `RANGE BETWEEN <W> PRECEDING AND 1 PRECEDING` on `event_time_index`. `OOT_TEST` is never read during training, calibration, or threshold selection.
- **PaySim Balance-Artifact Safeguard (`ADR-0004` / `ADR-0010`):** Balance-derived `diag_*` columns are strictly excluded from the 28-feature contract and rejected with HTTP 422 by the API.
- **Assumption-Explicit Cost Simulation (`ADR-0008`):** Monetary policy metrics are parameterized in [`configs/policy/cost_assumptions.yaml`](configs/policy/cost_assumptions.yaml) and tagged `ILLUSTRATIVE_COST_SIMULATION`.

---

## Verified Gate Evidence (Phases 1–5)

| Gate | Layer / Milestone | Commit | Verified Run / Release ID | Manifest / File SHA-256 | Key Verified Accounting |
|---|---|---|---|---|---|
| **P1** | Source Audit (`PaySim`) | — | `PS_20174392719_1491204439457_log.csv` | `16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b` | `6,362,620` rows, `8,213` frauds (`0.1291%`), `0` duplicates |
| **P2** | Silver Ingestion | `33a0225` | `silver_20261127T203054Z_eac7218a` | `87a371b8a0c16e66e83339435f9084d588cd89da69da67150eb426fd8ed5e823` | `6,362,620` accepted / `0` quarantined (`16` zero-amount warns) |
| **P3** | Gold PIT Features | `e5a074a` | `gold_20261127T215847Z_42a679d3` | `c55b991d8602a2dc5bc405fc2c681b375bf4b4a37e733677c571cd4c285fff49` | `6,362,620` rows, exact Decimal total `1,144,392,944,759.77` |
| **P4** | Model Training & Cal. | `ff1fb45` | `model_20261128T235917Z_680f6b7c` | `6ba3b2679e1924abb1fb949d672db9f58a6723f813e78a44a5503334b68bc51e` | LightGBM (28 features), frozen threshold `0.0007363770250368188` |
| **P5** | Final `OOT_TEST` Eval | — | `eval_20261130T174817Z_e7534fc4` | `fbb642d2d3d3cf3f90734455aba7fcf60d405f2842df240c3c7056152d52842c` | `68,526` OOT rows, `838` frauds, zero leakage, diagnostic isolated |

---

## Out-of-Time (`OOT_TEST`) Benchmark Summary

Evaluated once on `OOT_TEST` (`steps 670..743`, `68,526` rows, `838` frauds, `1.2229%` prevalence). See [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) for full governance and calibration details.

| Model / Experiment | Features | PR-AUC | ROC-AUC | Brier / ECE | Recall / Alert Rate | Status |
|---|---:|---:|---:|---:|---:|---|
| **Released LightGBM** | 28 (8 req + 20 PIT) | **0.3524** | **0.9291** | `0.00916` / `0.00415` | `100.0%` (`838/838`) / `40.51%` | **ACTIVE RELEASE** |
| Request-Time Baseline | 8 stateless | — | — | — | `$37,200` higher simulated cost vs. 28-feat | Offline baseline |
| `diag_*` Balance Artifact | 33 (incl. `diag_*`) | `0.9939` | — | Threshold collapsed to `0.0` | — | `DIAGNOSTIC_ONLY_LEAKAGE_ARTIFACT` (un-published) |

*Illustrative Cost Simulation (`ADR-0008`, not realized bank savings):* **$452,902,489.24** net savings vs. no-model approve-all baseline (`+24.98%` Brier Skill Score).

---

## Quickstart & Commands

### 1. Environment & CI Checks
```bash
git clone <repo>
cd fraud-risk-platform
uv sync --frozen
uv run ruff check src tests
uv run ruff format --check src tests
uv run pytest -q
```

### 2. Pipeline Execution (Local or Google Colab)
Set logical storage roots (`FRP_DATA_ROOT`, `FRP_MODELS_ROOT`, `FRP_EVIDENCE_ROOT`):

```bash
# Phase 3: Build Gold point-in-time dataset
uv run python -m fraud_risk_platform.gold.features \
  --data-root "$FRP_DATA_ROOT" --expected-row-count 6362620

# Phase 4: Train, calibrate, threshold, and publish immutable model release
uv run python -m fraud_risk_platform.models.train \
  --data-root "$FRP_DATA_ROOT" --models-root "$FRP_MODELS_ROOT"

# Phase 5: Single final evaluation on OOT_TEST
uv run python -m fraud_risk_platform.evaluation.evaluate \
  --data-root "$FRP_DATA_ROOT" --models-root "$FRP_MODELS_ROOT" \
  --evaluation-root "$FRP_EVIDENCE_ROOT"

# Phase 6: Drift & prevalence monitoring (TRAIN vs. OOT_TEST)
uv run python -m fraud_risk_platform.monitoring.drift \
  --data-root "$FRP_DATA_ROOT" --models-root "$FRP_MODELS_ROOT" \
  --output "$FRP_EVIDENCE_ROOT/drift_report.json"
```

### 3. Run the Real-Time FastAPI Scoring Service
```bash
export FRP_MODELS_ROOT=/path/to/models
uv run python -m fraud_risk_platform.serving.app
# Or via uvicorn directly:
# uv run uvicorn fraud_risk_platform.serving.app:create_app --factory --host 127.0.0.1 --port 8000
```

Endpoints:
- `GET /health` — active `release_id`, `manifest_sha256`, `selected_model`, `feature_count` (`28`), `frozen_threshold`, and `calibration_status`.
- `POST /score` — score one transaction (strict 28-feature Pydantic v2 contract; cold-start `null` ratios allowed; `diag_*` / extra / non-finite keys rejected with HTTP 422).
- `POST /score/batch` — vectorized batch scoring (`records: [...]`).

### 4. Run via Docker / Docker Compose (Production-Ready Serving)
Ensure your local `models/` directory contains the published release structure:
```text
models/
├── current.json
└── releases/
    └── model_20261128T235917Z_680f6b7c/
        ├── manifest.json
        ├── model_bundle.joblib
        └── bundle_metadata.json
```

**Build and run with Docker:**
```bash
docker build -t fraud-risk-platform-api:latest .
docker run --rm -p 8000:8000 \
  -e FRP_MODELS_ROOT=/app/models \
  -v "$(pwd)/models:/app/models:ro" \
  fraud-risk-platform-api:latest
```

**Or run with Docker Compose:**
```bash
# Uses ./models by default (or override with FRP_MODELS_DIR=/path/to/models)
docker compose up --build -d
curl http://127.0.0.1:8000/health
docker compose down
```

---

## Key Documentation
- [Master Engineering Plan (DOC-ARCH-000 v4.2.0)](docs/architecture/MASTER_ENGINEERING_PLAN.md)
- [Model Card](docs/MODEL_CARD.md)
- [Architecture Decision Records (`ADR-0001`–`ADR-0013`)](docs/decisions/)
- [Feature Registry (`configs/features/feature_registry.yaml`)](configs/features/feature_registry.yaml)
- [Illustrative Cost Assumptions (`configs/policy/cost_assumptions.yaml`)](configs/policy/cost_assumptions.yaml)

# Model Card — Fraud Risk Platform (PaySim LightGBM Release)

## 1. Model Details & Active Release Lineage

- **Release ID:** `model_20261128T235917Z_680f6b7c`
- **Model Manifest SHA-256:** `6ba3b2679e1924abb1fb949d672db9f58a6723f813e78a44a5503334b68bc51e`
- **Model Family:** LightGBM (`LGBMClassifier`) + post-hoc probability calibrator + frozen cost-sensitive threshold
- **Feature Contract:** 28 active predictors (`configs/features/feature_registry.yaml` v1.0)
  - 8 stateless request-time baseline features (`amount_log1p`, `is_amount_zero`, 5 transaction type indicators, `is_dest_merchant`)
  - 20 strictly causal point-in-time entity-history features (`RANGE BETWEEN <W> PRECEDING AND 1 PRECEDING` on `event_time_index` over 1h, 24h, and 168h windows for `nameOrig` and `nameDest`)
- **Frozen Operating Threshold:** `0.0007363770250368188` (`BLOCK` if calibrated probability $\ge$ threshold, else `APPROVE`)
- **Upstream Gold Run ID:** `gold_20261127T215847Z_42a679d3` (Manifest SHA-256: `c55b991d8602a2dc5bc405fc2c681b375bf4b4a37e733677c571cd4c285fff49`)
- **Upstream Silver Run ID:** `silver_20261127T203054Z_eac7218a` (Manifest SHA-256: `87a371b8a0c16e66e83339435f9084d588cd89da69da67150eb426fd8ed5e823`)
- **Source Dataset:** PaySim `PS_20174392719_1491204439457_log.csv` (SHA-256: `16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b`, `6,362,620` rows)
- **Verification Evaluation Run ID:** `eval_20261130T174817Z_e7534fc4` (Manifest SHA-256: `fbb642d2d3d3cf3f90734455aba7fcf60d405f2842df240c3c7056152d52842c`)

---

## 2. Intended Use & Non-Goals

### Intended Use
- Demonstrate an end-to-end, leakage-safe, fail-closed financial fraud risk ML engineering platform (Medallion data pipeline, point-in-time feature engineering, chronological split isolation, post-hoc probability calibration, assumption-explicit cost simulation, drift monitoring, and real-time FastAPI serving).
- Serve as a reproducible reference implementation governed by `docs/architecture/MASTER_ENGINEERING_PLAN.md` (DOC-ARCH-000 v4.2.0).

### Explicit Non-Goals & Out-of-Scope Uses
- **Not a production bank fraud model.** PaySim is a synthetic mobile-money simulation; no metric in this card is a claim of real-world financial-institution fraud detection accuracy or realized bank dollar savings.
- **No automated customer blocking in live payments** without real operational cost calibration, customer-friction measurement, and an online stateful feature store for the 20 point-in-time entity-history features.
- **No demographic or fairness claims:** PaySim contains synthetic account identifiers only (`C...` / `M...`) and no protected attributes.

---

## 3. Chronological Partitioning & Prevalence Shift

All partitions are split strictly by sorted unique `event_time_index` (`step`) so no step spans multiple splits (`ADR-0005`). `OOT_TEST` was never loaded during training, calibration, or threshold selection.

| Split | Step Range | Rows | Fraud Positives | Prevalence | Permitted Use |
|---|---:|---:|---:|---:|---|
| `TRAIN` | 1..446 | 6,010,949 | 5,019 | 0.0835% | Fit preprocessing & candidate models |
| `VAL_MODEL` | 447..520 | 71,058 | 762 | 1.0724% | Model selection & early stopping (refit on `TRAIN + VAL_MODEL`) |
| `VAL_CAL` | 521..594 | 157,033 | 778 | 0.4954% | Post-hoc probability calibration (5-fold OOF selection) |
| `VAL_THRESH` | 595..669 | 55,054 | 816 | 1.4822% | Cost-sensitive operating threshold selection |
| `OOT_TEST` | 670..743 | 68,526 | 838 | 1.2229% | Single final out-of-time evaluation (never refit) |
| **Total** | **1..743** | **6,362,620** | **8,213** | **0.1291%** | Exact Decimal amount total: `1,144,392,944,759.77` |

**Observed Regime Shift:** Fraud prevalence increases ~14.6x between `TRAIN` (`0.0835%`) and `OOT_TEST` (`1.2229%`) as total transaction volume drops in later simulation steps while fraud events remain steady (~11–12 frauds/step).

---

## 4. Verified Out-of-Time Performance (`OOT_TEST`)

Evaluated once on `OOT_TEST` (`68,526` rows, `838` frauds) using the frozen released bundle (`eval_20261130T174817Z_e7534fc4`):

### Measured Model Metrics
| Metric | Verified Value | Notes |
|---|---:|---|
| PR-AUC (Average Precision) | **0.3524** | No-skill reference on `OOT_TEST` = `0.01223` (~28.8x lift) |
| ROC-AUC | **0.9291** | Supplementary ranking metric |
| Brier Score | **0.00916** | Brier Skill Score (BSS) = **+24.98%** vs. constant reference |
| Expected Calibration Error (ECE) | **0.00415** | Equal-frequency 10-bin calibration summary |
| Recall (at frozen threshold) | **100.0%** (`838 / 838`) | Zero missed frauds on `OOT_TEST` |
| Alert / Block Rate | **40.51%** | Reflects low cost-optimal threshold under high fraud-to-friction ratio |

### Calibration Behavior Under Prevalence Shift
Because `TRAIN` prevalence (`0.0835%`) is ~14.6x lower than `OOT_TEST` (`1.2229%`) and `VAL_THRESH` (`1.4822%`), the calibrator fitted on `VAL_CAL` (`0.4954%`) produces well-ordered probabilities with low overall ECE (`0.00415`) and strong Brier Skill (`+24.98%`), while the cost-minimizing threshold (`0.000736`) reflects the steep asymmetry between modeled fraud exposure (up to `1,000,000` units/tx) and modeled legitimate block friction (`25` units/tx). Under this asymmetry, the policy blocks ~40.51% of `OOT_TEST` volume to capture 100% of fraud exposure. In a real deployment, operational review capacity or a 3-tier `APPROVE / CHALLENGE / BLOCK` policy would be required to bound alert volume, and `fraud_risk_platform.monitoring.drift` monitors both calibrated-score PSI and prevalence/alert-rate shift.

---

## 5. Illustrative Cost Simulation (`ADR-0008`)

> **Important (`ILLUSTRATIVE_COST_SIMULATION`):** PaySim provides no observed bank economics. All parameters in `configs/policy/cost_assumptions.yaml` (`fraud_loss_fraction=1.0`, `fraud_exposure_cap=1,000,000.0`, `fixed_fraud_incident_cost=100.0`, `legitimate_block_cost=25.0`, `legitimate_block_cost_cap=100.0`) are **explicit assumptions**, not measured losses.

- **Illustrative Net Savings vs. No-Model (Approve-All):** `$452,902,489.24` (in PaySim monetary units)
- **Lift Over 8-Feature Request-Time Baseline:** `$37,200` simulated cost reduction attributable to the 20 strictly causal point-in-time entity-history features.

---

## 6. Excluded Balance-Artifact Diagnostic (`ADR-0004` / `ADR-0010`)

PaySim's four balance columns (`oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`) and derived `diag_*` balance-error features are **strictly excluded** from the approved 28-feature contract and rejected with HTTP 422 at the serving API boundary.

- **Isolated Offline Diagnostic Result (`DIAGNOSTIC_ONLY_LEAKAGE_ARTIFACT`):** Including `diag_*` balance features yielded an `OOT_TEST` PR-AUC of **0.9939** with threshold collapse to **0.0** — confirming that PaySim's simulator balance-update mechanics act as a synthetic target-encoding shortcut that would not generalize to live payment systems.
- **Isolation Guarantee:** The diagnostic experiment runs strictly in memory during Phase 5 evaluation and is never serialized, saved, or published under `models/`.

---

## 7. Operational Governance & Monitoring

- **Fail-Closed Serving:** `fraud_risk_platform.serving` resolves `models/current.json` at startup, validates manifest SHA-256 and exact 28-feature alignment, rejects `diag_*` / target / extra / non-finite fields with HTTP 422, and never defaults to `APPROVE` on failure.
- **Drift & Prevalence Monitoring:** `fraud_risk_platform.monitoring.drift` tracks Population Stability Index (PSI) across all 28 features and calibrated scores (`OK < 0.10`, `WARN [0.10, 0.25)`, `ALERT >= 0.25`), plus alert-rate shift and label prevalence drift.
- **Retraining Triggers:** Persistent `ALERT`-level score or feature PSI ($\ge 0.25$), sustained alert-rate drift exceeding operational review budgets, or verified prevalence regime shifts trigger a new chronological training/calibration cycle and immutable release promotion.

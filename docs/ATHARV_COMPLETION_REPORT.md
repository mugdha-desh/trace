# My Completion Report — Data & Machine Learning (`m1_data/`, `m3_risk/`)

**Competition:** PICT TechFiesta '27 | **Domain:** FinTech | **Problem Statement:** FT-04  
**Team:** TechMinds (`DMFT322_TechMinds`) — repository brand: `TRACE`  
**Name / Role:** Atharv — Data and Machine Learning Lead (`m1_data/`, `m3_risk/`)  
**Automated Tests:** `pytest -v` → **`13 passed in 31.02s`**

---

## 1. What I Have Completed (Mapped to My Column in the Team Table)

| Role Card Row | My Responsibility (from Screenshot) | Status | What I Have Built & Verified | What Is Pending (Integration) |
|---|---|---|---|---|
| **Role** | Data and Machine Learning Lead | **DONE (solo)** | I have completed the `m1_data/` and `m3_risk/` packages, CLI runner, automated tests, and team handoff docs. | Team integration call / PR merge. |
| **Owns** | Data foundation and risk model | **DONE (solo)** | I built a deterministic 50k data foundation (`SHA-256: 73287338...`) and the calibrated XGBoost risk model pipeline. | Reconcile temporary `config.yaml` / `contracts/schemas.py` stubs with Mugdha's authoritative versions. |
| **Builds** | Synthetic transaction data, behavioural features, XGBoost model | **DONE** | I implemented `m1_data/` (`generate.py`, `validate.py`, `ingest.py`, `schema.py`, `features.py`, `report.py`, `cli.py`) and `m3_risk/` (`dataset.py`, `train.py`, `score.py`, `explain.py`, `evaluate.py`). | Connect to Amey's real `m2_graph/` H4 output inside Mugdha's `pipeline/run.py`. |
| **Detection & intelligence** | Risk scoring, severity, explanations, leakage-safe evaluation | **DONE (mock-verified)** | I implemented `0–100` calibrated `risk_score`, config-driven severity bands (`LOW`/`MEDIUM`/`HIGH`/`CRITICAL`), source-once `disputed_amount_paise`, native XGBoost `pred_contribs` top-5 log-odds explanations, non-empty `txn_ids`/`account_ids` linking, safe `NaN` formatting, leakage assertions, Brier score + log-loss + PR-AUC, and a false-negative error-analysis dumper. | Re-run on **real M2 candidates** and wire Mugdha's Section 6.4 `context_checks` adjustment after `score_candidates(...)`. |
| **Key challenge** | Making data realistic and scores trustworthy | **DONE (M1 real; M3 mock)** | I added hard negatives for all 7 capabilities (`420` look-alikes), `30.0%` mixed patterns, balanced `DEMO_CYCLE`/`DEMO_RING` coverage in train & val, `0` negative balances, `0` cross-split leaks, `0` proxy AUC violations (`row_order_active_windows=0.4707`, `log_amount_rupees=0.8380`), `NaN` preservation with `has_baseline=0`, validation-only Platt calibration & thresholding, and a noisy overlapping stress fixture. | Re-verify single-feature AUC `< 0.90` on **real M2 candidate labels** + complete the 5+5 manual scenario review with Amey & Mugdha. |
| **Delivers** | Trained model and evaluation report | **PARTIAL (awaiting real M2)** | I built versioned model save/load (`xgb_model.json`, `calibrator.joblib`, `metadata.json`), generated the **real** `data/data_report.md` + 3 overlap plots, and produced the **preview** `mock_eval_report.md` + `mock_error_analysis.md`. | Train & save the **final real model artefact** under `data/models/` and generate the final `data/eval_report.md` (`mode_label="REAL_M2_M3_END_TO_END"`). |
| **Stack** | Python, XGBoost, scikit-learn, Pandas, NumPy | **DONE** | I verified everything on Python `3.14.2`, `xgboost 3.2.0`, `scikit-learn 1.8.0`, `pandas 3.0.1`, `numpy 2.4.3`, `pytest 9.2.0`, `pydantic 2.12.5`, `PyYAML 6.0.3`, `matplotlib 3.10.8`, `joblib 1.5.3`, and `tzdata 2025.3`. No unapproved `shap` dependency was added. | Confirm version compatibility with teammates' environments. |
| **Submission points** | **9** (scoring and explanations), **data for 1–8** | **DONE (data real; #9 mock-verified)** | I generated and verified data for capabilities **1–7** (+ hard negatives for **8** + demo ring, circular loop, and peel chain in `test`). I verified point **9** scoring and explanations against mocked H4. | Full end-to-end demo run after M2, Section 6.4 context checks, M4 API, and Anandi's dashboard connect. |

---

## 2. My Verified Results

### M1 — Real 50k Dataset (`data/data_report.md`)
- **Accounts / Transactions:** `3,000` / `49,999` (`48,978` `SUCCESS`, `667` `FAILED`, `354` `REVERSED`)
- **Date range (UTC):** `2026-07-01T00:17:00Z` → `2026-12-29T17:54:28Z` (92-day history across 3 full calendar months + train/val/test)
- **Suspicious share:** `1,852` txns (**`3.70%`**, target `3.0%–8.0%`)
- **Mixed-pattern share:** **`30.0%`** (`train: 44, validation: 13, test: 10`; target `≥20%`)
- **Scenario counts:** Core 7 capabilities `18/6/6` suspicious each (including `COMMISSION_CUT`, which I audited and fixed from `7 → 6` by separating `DEMO_PEEL_CHAIN`) and `36/12/12` look-alikes each; `DEMO_CYCLE` `4/2/1`, `DEMO_RING` `3/1/1`, `DEMO_PEEL_CHAIN` `0/0/1`
- **Integrity:** `0` negative balances, `0` orphans, `0` duplicate IDs, `0` cross-split leaks
- **Proxy AUCs (target `0.10–0.90`):** `row_order_active_windows=0.4707`, `txn_id_num_active_windows=0.4707`, `log_amount_rupees=0.8380`, `hour_ist=0.3854`, `sender_gap_s=0.3122`, `channel_is_imps=0.5372`, `sender_age_days=0.5573`
- **Deterministic checksum (`seed=42`):** `73287338c659a5b46ae96aac7cdd297ce930cc9ac59059a7be9f95ce9dadf376`

### M3 — Mock-H4 Contract Validation (*Non-Claim Preview Only*)
- **Standard `MOCK_H4_CONTRACT_TEST` (`45` dev test candidates):** Precision `1.0000`, Recall `0.9412` (`16/17`), FPR `0.0000`, PR-AUC `0.9690`, Brier `0.0393` (val `0.0534`), Log-Loss `0.1704` (val `0.1909`), `1` false negative (`CAND_000067` `TEST_TRANSFER`, documented in `data/mock_error_analysis.md`)
- **Noisy overlapping stress test (`MOCK_H4_NOISY_STRESS_TEST`):** Precision `1.0000`, Recall `0.7059` (`12/17`), FPR `0.0000`, PR-AUC `0.9565`, Brier `0.0729`, Log-Loss `0.2303` *(vs rules-only baseline: precision `0.4000`, recall `0.8235`, FPR `0.7500`)*
- **Explainability:** My `pred_contribs` additive log-odds check matches `raw_margin` to 4+ decimal places; non-empty `txn_ids`/`account_ids` are enforced and `NaN` formatting is safe.

### Automated Tests I Wrote & Verified (`pytest -v`)
- `tests/test_m1_validate_ingest.py` (`2` passed)
- `tests/test_m1_features.py` (`2` passed)
- `tests/test_m1_generate.py` (`2` passed)
- `tests/test_m3_risk.py` (`4` passed, incl. noisy stress fixture)
- `tests/test_regression.py` (`3` passed: `seed=42` SHA-256 determinism, zero cross-split overlap + balanced `DEMO_*` / `COMMISSION_CUT`, real-data future-row invariance)

---

## 3. Summary
My **solo coding scope is 100% built and tested.** What remains before final submission are strictly **team integration steps** that depend on Mugdha (`contracts/`, `config.yaml`, `context_checks`, `pipeline/run.py`) and Amey (`m2_graph/` real H4 output + the 5+5 manual scenario review).

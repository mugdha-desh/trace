# Atharv's Integration & Handoff Notes (Modules M1 & M3)

## Scope Delivered
- **M1 (`m1_data/`)**: Sections 4.1–4.5, 4.8
  - `schema.py`: SQLite DDL (`accounts`, `transactions`, `labels`, `account_features`, `behaviour_flags`, `rejected_rows`), indexes, WAL mode, foreign keys, parameterized writes.
  - `validate.py`: All 9 rejection reason codes, `Decimal` `ROUND_HALF_UP` rupee-to-paise conversion, ISO 8601 UTC normalization.
  - `ingest.py`: Chunked CSV loader `ingest(...) -> IngestResult`, `filter_success_transactions(...)`.
  - `generate.py`: Deterministic `generate(config, seed)` (`numpy.random.default_rng`), 3 disjoint account pools (`train` / `validation` / `test`), 8 profiles, 92 days history (Jul–Sep 2026 = 3 full calendar months), 7 capabilities + 420 hard negatives + ≥20% mixed patterns + Section 1.3 demo ring / circular loop / peel chain.
  - `features.py`: Strictly leak-free (`timestamp <= as_of`, `SUCCESS` only) Section 4.5 features. Missing history stays `NaN` with `has_baseline = 0`.
  - `report.py`: Automated realism report (`data/data_report.md` + `data/plots/*.png`).
- **M3 (`m3_risk/`)**: Sections 6.1–6.3, 6.5–6.7 *(excludes 6.4, owned by Mugdha)*
  - `dataset.py`: Joins H4 + H2 (`max`, `mean`, `source` aggregates), excludes mixed candidates (`0 < frac < 0.5`), asserts zero cross-split leakage (txns, accounts, scenarios).
  - `train.py`: `XGBClassifier` (`aucpr`, `scale_pos_weight` from train only), validation grid search, Platt logistic calibration on validation raw margins, validation threshold selection, versioned artefact bundle (`xgb_model.json`, `calibrator.joblib`, `metadata.json`).
  - `score.py`: Calibrated `risk_score` (0–100), severity bands from config, source-once `disputed_amount_paise` (with inbound fallback).
  - `explain.py`: Native XGBoost `pred_contribs=True` (TreeSHAP log-odds, NOT percentage points), top-5 plain-language `EvidenceItem`s + detector evidence helper.
  - `evaluate.py`: Untouched test-set metrics (`precision`, `recall_model`, `recall_end_to_end`, `false_positive_rate`, per hard-negative FPR, pattern coverage 1–7, confusion matrix, PR-AUC, rules-only baseline).

## Temporary Stubs (Owned by Mugdha — Reconcile on Merge)
- `config.yaml`
- `contracts/schemas.py`
- `contracts/config.py`

## Explicit Assumptions Logged (Rule 8.4.5)
1. `small_txn_ratio_24h`: Uses **strict `< 500000` paise** (`₹5,000`) to align with D1 (Section 5.3) and the ₹4,999 problem statement (configured via `features.small_max_strict: true`).
2. `balance_left_ratio`: Computed as `(amount_in_24h - amount_out_24h) / amount_in_24h` when `amount_in_24h > 0`, else `NaN`.
3. Calendar starts `2026-07-01T00:00:00Z` with `history_days: 92` (Jul, Aug, Sep 2026) so `recurring_counterparty_ratio` (≥3 distinct calendar months) works from day 1 of the train split.
4. `legitimate_lookalikes_per_capability` is interpreted as **60 per capability** (420 total in final run) to give balanced hard negatives.
5. `row_order` / `txn_id_num` leakage AUC is reported **both** full-dataset (where history days 1–92 contain 0 suspicious rows) and active-windows-only (`~0.49`).
6. No `shap` library is added; Section 6.5 uses native XGBoost `booster.predict(dmatrix, pred_contribs=True)`.

## Integration Points for Teammates
- **Mugdha (`pipeline/`, `behaviour/`, `m4_api/`)**:
  - Replace/reconcile `config.yaml` and `contracts/schemas.py`.
  - Pass `context_checks` results (Section 6.4) after `score_candidates(...)` to adjust severity by one level (`context_adjusted = True`) while keeping `risk_score` unchanged.
- **Amey (`m2_graph/`)**:
  - Produce H4 DataFrames matching `CandidateRecord`, `CandidateEdge`, `DetectionRecord`, `GraphFeaturesRecord`.
  - Once integrated, re-run `generate_realism_report` on **actual M2 candidate labels** and re-run M3 evaluation with `mode_label="REAL_M2_M3_END_TO_END"`.
  - Jointly review 5 random suspicious and 5 legitimate scenarios per capability (Section 4.8).
- **Anandi (`frontend/`)**:
  - Consume `EvidenceItem` (`source`, `stance`, `contribution` in log-odds, `txn_ids`, `account_ids`) and `RiskResult` (`risk_score`, `severity`, `disputed_amount_paise`, `disputed_basis`).

## Dependencies
- Verified working on Python 3.14.2 with `pytest` 9.2.0, `numpy`, `pandas`, `xgboost`, `scikit-learn`, `scipy`, `pydantic`, `PyYAML`, `matplotlib`, `joblib`, and `tzdata`. No `shap` dependency is required.

## Verification Commands
```powershell
# Generate 50k dataset + SQLite DB + realism report + overlap plots
python -m m1_data.cli --config config.yaml --seed 42

# Run all unit and contract tests
pytest -v
```

## Plot & Alignment Notes (Section 4.8)
- `amount_overlap.png`: Solid overlap across ₹1–₹10 micro-transfers, ₹4,999 structuring region, and higher MSME/chain amounts (`log_amount_rupees` AUC = `0.8408`).
- `hour_ist_overlap.png`: Full overlap across all 24 IST hours including 00:00–05:00 IST (`hour_ist` AUC = `0.3729`).
- `gap_overlap.png`: Strong overlap across hours–weeks (`log10(gap_s) ∈ [4.5, 7]`). *Watch item for real M2 run:* suspicious 45 s bot spike (`log10 ≈ 1.65`) is taller than the legitimate night-food spike; if `interval_cv_7d` exceeds 0.90 AUC on real M2 candidates, tighten `LN_LATE_NIGHT_FOOD_SCHEDULED` cadence closer to 40–60 s in `m1_data/generate.py`.
- `dormant_days`: Currently computed as the gap between the last two `SUCCESS` transactions `<= as_of`; confirm alignment with Mugdha's D5 detector burst-start definition when integrating `behaviour/detectors.py`.

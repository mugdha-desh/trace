# Team Merge Guide — Atharv (`m1_data/` & `m3_risk/`)

**Project:** TRACE / Team TechMinds (`DMFT322_TechMinds`) — PICT TechFiesta '27 | FinTech | FT-04

## 1. What Atharv Commits & Pushes
Safe to merge directly:
- `m1_data/` (`__init__.py`, `schema.py`, `validate.py`, `ingest.py`, `generate.py`, `features.py`, `report.py`, `cli.py`)
- `m3_risk/` (`__init__.py`, `dataset.py`, `train.py`, `score.py`, `explain.py`, `evaluate.py`)
- `tests/` (`test_m1_validate_ingest.py`, `test_m1_features.py`, `test_m1_generate.py`, `test_m3_risk.py`, `test_regression.py`)
- `docs/` (`ATHARV_NOTES.md`, `MERGE_GUIDE.md`, `ATHARV_COMPLETION_REPORT.md`, `TEAM_USAGE_GUIDE.md`)
- `.gitignore`

## 2. Files Mugdha Owns (Reconcile — Do NOT Overwrite)
These were created as **temporary contract-matching stubs** so Atharv's modules run standalone:
- `config.yaml` → keep Mugdha's authoritative file; optionally add `generation.extra_cycle_ring_counts` (for balanced train/val `DEMO_CYCLE` & `DEMO_RING`).
- `contracts/schemas.py` & `contracts/config.py` → keep Mugdha's authoritative models; verify field names match H1–H5.
- `m1_data/schema.py` → merge/align with Mugdha's full DB schema migrations (M1 + M4 tables).
- `requirements.txt` → Mugdha owns dependency lockfiles (no `shap` needed; XGBoost native `pred_contribs=True` is used).

## 3. Do NOT Commit Generated Binaries or Mock Preview Outputs
Regenerate the exact same 50k dataset locally using `seed=42` (`SHA-256: 73287338c659a5b46ae96aac7cdd297ce930cc9ac59059a7be9f95ce9dadf376`):
- `data/app.db`, `data/*.csv`, `data/models/`
- `data/mock_eval_report.md`, `data/mock_eval_metrics.json`, `data/mock_error_analysis.*`

*(Keep mock-H4 reports strictly separate from final `REAL_M2_M3_END_TO_END` reports.)*

## 4. How All Modules Combine (Data Flow)

```mermaid
flowchart TD
    M1G["M1 (Atharv): generate.py / ingest.py"] -->|"H1: accounts, transactions (SUCCESS)"| M2["M2 (Amey): m2_graph"]
    M1G -->|"H1"| BEH["behaviour/detectors.py (Mugdha): D5-D7"]
    BEH -->|"H3: behaviour_flags"| M2
    M2 -->|"H4: candidates, edges, detections, graph_features"| M3D["M3 (Atharv): dataset.py"]
    M1F["M1 (Atharv): features.py (as_of window_end)"] -->|"H2: account_features"| M3D
    M3D --> M3T["M3 (Atharv): train.py -> score.py -> explain.py"]
    M3T --> CTX["behaviour/context_checks.py (Mugdha: Section 6.4)<br/>severity adjustment only; risk_score unchanged"]
    CTX -->|"H5: cases, risk_results, evidence_items"| API["M4 API (Mugdha) + Dashboard (Anandi)"]
```

## 5. Exact Pipeline Wiring for Mugdha (`pipeline/run.py`)

```python
from contracts.config import load_config
from m1_data.generate import generate
from m1_data.features import compute_account_features
from m3_risk.dataset import build_candidate_dataset
from m3_risk.train import train_and_calibrate, load_model_bundle
from m3_risk.score import score_candidates
from m3_risk.explain import explain_case, detector_evidence_items, resolve_candidate_links
from m3_risk.evaluate import evaluate_test_split, dump_error_analysis

cfg = load_config("config.yaml")
ds = generate(cfg, seed=42, persist=True)

# After Mugdha (H3) and Amey (H4) run:
# flags = detect(ds.transactions, ds.accounts, as_of, cfg)
# gres  = analyse(ds.transactions, flags, cfg)

# Build (account_id, window_end) pairs for H2 strictly as of candidate window_end
tx_map = ds.transactions.set_index("txn_id")[["sender_id", "receiver_id"]].to_dict(orient="index")
cand_end = gres.candidates.set_index("candidate_id")["window_end"].to_dict()
pairs = sorted({
    (tx_map[e.txn_id][col], cand_end[e.candidate_id])
    for e in gres.edges.itertuples(index=False)
    if e.txn_id in tx_map and e.candidate_id in cand_end
    for col in ("sender_id", "receiver_id")
})

acc_feats = compute_account_features(ds.accounts, ds.transactions, pairs, config=cfg, run_id=run_id)
m3_ds = build_candidate_dataset(
    gres.candidates, gres.edges, gres.features, acc_feats, ds.transactions,
    labels_df=ds.labels,  # omit in pure inference mode
    config=cfg,
)

bundle = train_and_calibrate(m3_ds, cfg, data_seed=42, save=True)
risk_results, cases, _ = score_candidates(bundle, m3_ds.df, gres.edges, ds.transactions, config=cfg, run_id=run_id)

# Per flagged case: attach MODEL + DETECTOR evidence, then Mugdha attaches CONTEXT (Section 6.4)
for case in cases:
    row = m3_ds.df[m3_ds.df["candidate_id"] == case.candidate_id].iloc[0]
    tids, accs = resolve_candidate_links(case.candidate_id, gres.edges, ds.transactions)
    model_ev, _, _ = explain_case(
        bundle, row, case_id=case.case_id, txn_ids=tids, account_ids=accs,
        top_k=5, require_non_empty_links=True,
    )
    det_ev = detector_evidence_items(case.case_id, gres.detections, case.candidate_id)
    # Persist case, risk_result, model_ev + det_ev (+ context_ev) into SQLite
```

## 6. Post-Merge Verification Checklist
1. Reconcile `config.yaml` and `contracts/schemas.py` with Mugdha's authoritative versions.
2. Verify `dormant_days` definition aligns with Mugdha's D5 burst rule.
3. Run `pytest -v` (all `13` M1/M3/regression tests must stay green).
4. Re-run single-feature AUC realism check (`< 0.90` / `> 0.10`) on **real M2 candidate labels**.
5. Train final model artefact (`data/models/`) and run `evaluate_test_split(..., mode_label="REAL_M2_M3_END_TO_END")` + `dump_error_analysis(...)`.
6. Complete Section 4.8 manual review (Amey & Mugdha review 5 suspicious + 5 legitimate scenarios per capability).
7. Agree on target metrics only after the first real baseline run (Section 6.7).

"""M3 scoring, severity bands, and source-once disputed amount computation (Sections 6.3, 6.6)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np
import pandas as pd
import xgboost as xgb

from contracts.schemas import CaseRecord, RiskResult, SeverityLevel
from m3_risk.train import TrainedModelBundle


def map_severity(risk_score: int, config: Optional[dict[str, Any]] = None) -> SeverityLevel:
    bands = (config or {}).get("model", {}).get("severity_bands", {})
    low_max = int(bands.get("low_max", 39))
    med_max = int(bands.get("medium_max", 69))
    high_max = int(bands.get("high_max", 89))
    if risk_score <= low_max:
        return "LOW"
    if risk_score <= med_max:
        return "MEDIUM"
    if risk_score <= high_max:
        return "HIGH"
    return "CRITICAL"


def compute_disputed_amount(
    candidate_edges: pd.DataFrame,
    transactions_df: pd.DataFrame,
) -> tuple[int, str, list[str]]:
    """Compute disputed amount counted ONCE from SOURCE transactions (Section 6.6).

    Where no directed SOURCE path exists (e.g., behaviour-only case), use flagged inbound value.
    """
    if candidate_edges.empty or transactions_df.empty:
        return 0, "NO_TRANSACTIONS", []

    tx_amt = transactions_df.set_index("txn_id")["amount_paise"].to_dict()
    source_rows = candidate_edges[candidate_edges["role"] == "SOURCE"]
    if not source_rows.empty:
        uniq_txns = sorted({str(t) for t in source_rows["txn_id"] if t in tx_amt})
        total = sum(int(tx_amt[t]) for t in uniq_txns)
        return total, "SOURCE_TRANSACTIONS_ONCE", uniq_txns

    non_ctx = candidate_edges[candidate_edges["role"] != "CONTEXT"]
    if not non_ctx.empty:
        uniq_txns = sorted({str(t) for t in non_ctx["txn_id"] if t in tx_amt})
        total = sum(int(tx_amt[t]) for t in uniq_txns)
        return total, "FLAGGED_INBOUND_FALLBACK", uniq_txns

    return 0, "NO_NON_CONTEXT_TRANSACTIONS", []


def score_candidates(
    bundle: TrainedModelBundle,
    candidates_features_df: pd.DataFrame,
    candidate_edges_df: pd.DataFrame,
    transactions_df: pd.DataFrame,
    *,
    config: Optional[dict[str, Any]] = None,
    run_id: str = "RUN_LOCAL",
) -> tuple[list[RiskResult], list[CaseRecord], np.ndarray]:
    """Score all rows in `candidates_features_df`, returning RiskResults, CaseRecords, and raw margins.

    Cases are created ONLY for SUSPICIOUS candidates (Section 6.3).
    Note: Contextual verification (Section 6.4) is owned by Mugdha (`behaviour/context_checks.py`)
    and applied downstream to adjust severity without altering `risk_score`.
    """
    if candidates_features_df.empty:
        return [], [], np.array([], dtype=float)

    feat_cols = bundle.feature_columns
    X = candidates_features_df[feat_cols].to_numpy(dtype=np.float32)
    dmat = xgb.DMatrix(X, feature_names=feat_cols)
    raw_margins = bundle.model.get_booster().predict(dmat, output_margin=True)
    cal_probs = bundle.calibrator.predict_proba(raw_margins.reshape(-1, 1))[:, 1]

    edges_by_cand = {
        str(cid): grp for cid, grp in candidate_edges_df.groupby("candidate_id", sort=False)
    }
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    risk_results: list[RiskResult] = []
    cases: list[CaseRecord] = []
    case_idx = 0

    for i, row in enumerate(candidates_features_df.itertuples(index=False)):
        cid = str(row.candidate_id)
        prob = float(np.clip(cal_probs[i], 0.0, 1.0))
        score = int(round(100.0 * prob))
        classification = "SUSPICIOUS" if prob >= bundle.threshold else "NOT_FLAGGED"
        severity = map_severity(score, config)

        cedges = edges_by_cand.get(cid, pd.DataFrame())
        disp_paise, disp_basis, disp_txns = compute_disputed_amount(cedges, transactions_df)

        case_id: Optional[str] = None
        if classification == "SUSPICIOUS":
            case_idx += 1
            case_id = f"CASE_{case_idx:06d}"
            cases.append(
                CaseRecord(
                    case_id=case_id,
                    run_id=run_id,
                    candidate_id=cid,
                    severity=severity,
                    risk_score=score,
                    classification="SUSPICIOUS",
                    context_adjusted=False,
                    disputed_amount_paise=disp_paise,
                    review_status="OPEN",
                    updated_at=now_iso,
                )
            )

        risk_results.append(
            RiskResult(
                run_id=run_id,
                candidate_id=cid,
                case_id=case_id,
                raw_margin=float(raw_margins[i]),
                calibrated_probability=prob,
                risk_score=score,
                classification=classification,
                severity=severity,
                context_adjusted=False,
                disputed_amount_paise=disp_paise,
                disputed_basis=disp_basis,
                disputed_txn_ids=disp_txns,
                model_version=bundle.model_version,
            )
        )

    return risk_results, cases, raw_margins

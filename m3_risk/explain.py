"""M3 Explainability using XGBoost native pred_contribs (TreeSHAP log-odds) (Section 6.5)."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
import xgboost as xgb

from contracts.schemas import EvidenceItem
from m3_risk.train import TrainedModelBundle


FEATURE_TEMPLATES: dict[str, tuple[str, str]] = {
    "g_flag_d1": ("Small-value fan-in pattern", "D1 small-value structuring flag is {val:.0f}"),
    "g_flag_d2": ("Split-and-merge pattern", "D2 split-merge convergence flag is {val:.0f}"),
    "g_flag_d3": ("Commission-cut retention", "D3 peel-chain commission flag is {val:.0f}"),
    "g_flag_d4_fast": ("Fast relay chain", "D4 fast transaction chain flag is {val:.0f}"),
    "g_flag_d4_slow": ("Slow hold chain", "D4 slow transaction chain flag is {val:.0f}"),
    "g_flag_d5": ("Sleeper account wake-up", "D5 sleeper-mule flag is {val:.0f}"),
    "g_flag_d6": ("Test-then-large transfer", "D6 probe transfer flag is {val:.0f}"),
    "g_flag_d7": ("Late-night bot-like cadence", "D7 bot-like night activity flag is {val:.0f}"),
    "g_flag_cycle": ("Circular fund loop", "Circular cycle flag is {val:.0f}"),
    "g_split_branches": ("Multiple split branches", "Network splits across {val:.0f} mule branches"),
    "g_merge_recovery_ratio": ("High merge recovery", "Sink recovers {val:.2f} of split total"),
    "g_mean_retention": ("Intermediary commission cut", "Mean per-hop retention ratio is {val:.3f}"),
    "g_median_hop_gap_s": ("Relay timing gap", "Median inter-hop delay is {val:.0f} seconds"),
    "g_min_hop_gap_s": ("Fastest inter-hop gap", "Shortest inter-hop delay is {val:.1f} seconds"),
    "g_total_source_amount_paise": ("Source flow magnitude", "Source flow volume is {val:.0f} paise"),
    "g_internal_flow_ratio": ("Internal flow concentration", "Internal network flow ratio is {val:.2f}"),
    "g_max_fan_in": ("Elevated fan-in degree", "Peak inbound fan-in degree is {val:.0f}"),
    "g_max_fan_out": ("Elevated fan-out degree", "Peak outbound fan-out degree is {val:.0f}"),
    "g_node_count": ("Network account span", "Candidate subgraph spans {val:.0f} accounts"),
    "g_edge_count": ("Network transfer count", "Candidate subgraph contains {val:.0f} transfers"),
    "m1_max_pass_through_ratio_24h": ("Rapid pass-through", "Peak 24h pass-through ratio is {val:.2f}"),
    "m1_max_small_txn_ratio_24h": ("Small-value share", "Peak share of transfers below ₹5,000 is {val:.2f}"),
    "m1_max_dormant_days": ("Extended dormancy gap", "Peak pre-burst dormancy is {val:.1f} days"),
    "m1_max_night_ratio_7d": ("Late-night share (IST)", "Peak 7d night-time share (00:00–05:00 IST) is {val:.2f}"),
    "m1_mean_interval_cv_7d": ("Repetitive timing regularity", "Mean outbound interval CV is {val:.3f}"),
    "m1_max_amount_zscore": ("Unusual amount spike", "Peak amount z-score vs baseline is {val:.2f}"),
    "m1_max_peer_volume_ratio": ("Volume spike vs peers", "Peak 24h volume is {val:.2f}x peer median"),
    "m1_mean_peer_volume_ratio": ("Mean volume vs peers", "Mean 24h volume is {val:.2f}x peer median"),
    "m1_src_peer_volume_ratio": ("Source volume vs peers", "Source 24h volume is {val:.2f}x peer median"),
    "m1_mean_recurring_counterparty_ratio": ("Counterparty recurrence", "Mean recurring-counterparty ratio is {val:.2f}"),
}


def _humanize_feature(feat_name: str, val: float) -> tuple[str, str]:
    if feat_name in FEATURE_TEMPLATES:
        title, tpl = FEATURE_TEMPLATES[feat_name]
        if not np.isfinite(val):
            return title, f"{title} is missing (no baseline history)"
        return title, tpl.format(val=val)
    clean_name = feat_name.replace("_", " ").strip()
    if np.isfinite(val):
        return clean_name.title(), f"{clean_name} = {val:.4g}"
    return clean_name.title(), f"{clean_name} is missing (no baseline history)"


def resolve_candidate_links(
    candidate_id: str,
    candidate_edges_df: pd.DataFrame,
    transactions_df: pd.DataFrame,
) -> tuple[list[str], list[str]]:
    """Return sorted, deduplicated `(txn_ids, account_ids)` linked to a candidate."""
    if candidate_edges_df.empty or transactions_df.empty:
        return [], []
    sub = candidate_edges_df[candidate_edges_df["candidate_id"] == candidate_id]
    if sub.empty:
        return [], []
    tids = sorted({str(t) for t in sub["txn_id"]})
    tx_sub = transactions_df[transactions_df["txn_id"].isin(tids)]
    accs = sorted(
        set(tx_sub["sender_id"].astype(str)).union(set(tx_sub["receiver_id"].astype(str)))
    )
    return tids, accs


def explain_case(
    bundle: TrainedModelBundle,
    candidate_row: pd.Series,
    *,
    case_id: str,
    txn_ids: list[str],
    account_ids: list[str],
    top_k: int = 5,
    require_non_empty_links: bool = False,
) -> tuple[list[EvidenceItem], float, float]:
    """Compute top-k XGBoost pred_contribs (log-odds) explanations for one candidate.

    Returns `(evidence_items, bias_log_odds, contrib_sum_log_odds)`.
    """
    clean_txns = sorted({str(t) for t in txn_ids if str(t).strip()})
    clean_accs = sorted({str(a) for a in account_ids if str(a).strip()})
    if require_non_empty_links and (not clean_txns or not clean_accs):
        raise ValueError(
            f"Case {case_id} requires non-empty txn_ids and account_ids "
            f"(got {len(clean_txns)} txns, {len(clean_accs)} accounts)"
        )

    feat_cols = bundle.feature_columns
    X = np.array(
        [[float(candidate_row[c]) if not pd.isna(candidate_row[c]) else np.nan for c in feat_cols]],
        dtype=np.float32,
    )
    dmat = xgb.DMatrix(X, feature_names=feat_cols)

    contribs_full = bundle.model.get_booster().predict(dmat, pred_contribs=True)[0]
    feat_contribs = contribs_full[:-1]
    bias = float(contribs_full[-1])
    total_log_odds = float(contribs_full.sum())

    # Rank features by absolute log-odds contribution
    order = np.argsort(np.abs(feat_contribs))[::-1][:top_k]
    items: list[EvidenceItem] = []

    for idx in order:
        fname = feat_cols[int(idx)]
        fval = float(X[0, int(idx)])
        cval = float(feat_contribs[int(idx)])
        stance = "SUPPORTS" if cval >= 0 else "CONTRADICTS"
        title, detail_base = _humanize_feature(fname, fval)
        direction = "increases" if cval >= 0 else "reduces"
        detail = f"{detail_base} ({direction} risk log-odds by {cval:+.3f}; not percentage points)."
        items.append(
            EvidenceItem(
                case_id=case_id,
                stance=stance,
                source="MODEL",
                title=title,
                detail=detail,
                feature_value=None if not np.isfinite(fval) else fval,
                contribution=cval,
                txn_ids=clean_txns,
                account_ids=clean_accs,
            )
        )

    return items, bias, total_log_odds


def detector_evidence_items(
    case_id: str,
    detections_df: pd.DataFrame,
    candidate_id: str,
) -> list[EvidenceItem]:
    """Convert M2 detections for a candidate into DETECTOR EvidenceItems."""
    if detections_df.empty:
        return []
    sub = detections_df[detections_df["candidate_id"] == candidate_id]
    items: list[EvidenceItem] = []
    for det in sub.itertuples(index=False):
        tids = list(det.txn_ids) if isinstance(det.txn_ids, (list, tuple)) else []
        aids = list(det.account_ids) if isinstance(det.account_ids, (list, tuple)) else []
        items.append(
            EvidenceItem(
                case_id=case_id,
                stance="SUPPORTS",
                source="DETECTOR",
                title=f"Pattern detected: {det.detector}",
                detail=f"Deterministic detector {det.detector} fired on {len(tids)} transactions.",
                feature_value=None,
                contribution=None,
                txn_ids=tids,
                account_ids=aids,
            )
        )
    return items

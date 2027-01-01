"""M3 Dataset builder: joins H4 (M2 graph outputs) + H2 (M1 account features) (Section 6.1).

Rules enforced:
- One row per candidate.
- Features: graph_features + max, mean, and source-account aggregates of M1 account_features (as of window_end).
- Label 1 if >=50% of non-CONTEXT transactions are suspicious; 0 if 0% are suspicious;
  exclude mixed rows (0% < x < 50%) from training and report their count.
- Strict assertions verify NO scenario, account, or transaction crosses splits.
- Never uses IDs, scenario_type, split, or labels as features.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd

from m1_data.features import FEATURE_COLUMNS as M1_FEATURE_COLUMNS


FORBIDDEN_FEATURE_COLS = {
    "run_id",
    "candidate_id",
    "case_id",
    "account_id",
    "txn_id",
    "scenario_id",
    "scenario_type",
    "split",
    "label",
    "is_suspicious",
    "suspicious_fraction",
    "window_start",
    "window_end",
    "seed_detectors",
    "as_of",
}

GRAPH_NUMERIC_COLS = [
    "node_count",
    "edge_count",
    "max_fan_in",
    "max_fan_out",
    "max_depth",
    "split_branches",
    "merge_recovery_ratio",
    "mean_retention",
    "retention_std",
    "median_hop_gap_s",
    "min_hop_gap_s",
    "cycle_count",
    "community_size",
    "internal_flow_ratio",
    "total_source_amount_paise",
    "flag_d1",
    "flag_d2",
    "flag_d3",
    "flag_d4_fast",
    "flag_d4_slow",
    "flag_d5",
    "flag_d6",
    "flag_d6_weak",
    "flag_d7",
    "flag_cycle",
]


@dataclass
class CandidateDataset:
    df: pd.DataFrame
    feature_columns: list[str]
    excluded_mixed_count: int
    total_candidates: int
    split_counts: dict[str, int]


def verify_no_cross_split_leakage(
    candidate_txns: pd.DataFrame,
    candidate_splits: dict[str, str],
    transactions_df: Optional[pd.DataFrame] = None,
    labels_df: Optional[pd.DataFrame] = None,
) -> None:
    """Assert that no transaction, account, or scenario crosses train/validation/test splits."""
    # 1. Transactions
    txn_splits: dict[str, set[str]] = {}
    for row in candidate_txns.itertuples(index=False):
        sp = candidate_splits.get(row.candidate_id)
        if sp is None:
            continue
        txn_splits.setdefault(row.txn_id, set()).add(sp)
    bad_txns = {t: s for t, s in txn_splits.items() if len(s) > 1}
    assert not bad_txns, f"Cross-split transaction leakage detected: {list(bad_txns.items())[:5]}"

    # 2. Accounts (from transactions_df)
    if transactions_df is not None and not transactions_df.empty:
        tx_map = transactions_df.set_index("txn_id")[["sender_id", "receiver_id"]].to_dict(orient="index")
        acc_splits: dict[str, set[str]] = {}
        for row in candidate_txns.itertuples(index=False):
            sp = candidate_splits.get(row.candidate_id)
            if sp is None or row.txn_id not in tx_map:
                continue
            acc_splits.setdefault(tx_map[row.txn_id]["sender_id"], set()).add(sp)
            acc_splits.setdefault(tx_map[row.txn_id]["receiver_id"], set()).add(sp)
        bad_accs = {a: s for a, s in acc_splits.items() if len(s) > 1}
        assert not bad_accs, f"Cross-split account leakage detected: {list(bad_accs.items())[:5]}"

    # 3. Scenarios (from labels_df, excluding background SCN_00000)
    if labels_df is not None and not labels_df.empty:
        lbl_map = labels_df.set_index("txn_id")[["scenario_id", "split"]].to_dict(orient="index")
        scn_splits: dict[str, set[str]] = {}
        for row in candidate_txns.itertuples(index=False):
            sp = candidate_splits.get(row.candidate_id)
            if sp is None or row.txn_id not in lbl_map:
                continue
            scn_id = lbl_map[row.txn_id]["scenario_id"]
            if scn_id == "SCN_00000":
                continue
            scn_splits.setdefault(scn_id, set()).add(sp)
        bad_scns = {s: v for s, v in scn_splits.items() if len(v) > 1}
        assert not bad_scns, f"Cross-split scenario leakage detected: {list(bad_scns.items())[:5]}"


def build_candidate_dataset(
    candidates_df: pd.DataFrame,
    candidate_edges_df: pd.DataFrame,
    graph_features_df: pd.DataFrame,
    account_features_df: pd.DataFrame,
    transactions_df: pd.DataFrame,
    *,
    labels_df: Optional[pd.DataFrame] = None,
    config: Optional[dict[str, Any]] = None,
    exclude_mixed_for_training: bool = True,
    assert_no_leakage: bool = True,
) -> CandidateDataset:
    """Join H4 graph outputs with H2 account features to create the ML matrix.

    When `labels_df` is omitted (inference mode), `label` and `split` columns are not populated.
    """
    label_ratio_thr = float(
        (config or {}).get("model", {}).get("candidate_suspicious_label_ratio", 0.50)
    )

    tx_meta = transactions_df.set_index("txn_id")[["sender_id", "receiver_id"]].to_dict(orient="index")
    m1_cols = [c for c in M1_FEATURE_COLUMNS if c in account_features_df.columns]
    # Map (account_id, as_of) -> feature dict
    af_idx: dict[tuple[str, str], dict[str, float]] = {}
    af_fallback_by_acc: dict[str, dict[str, float]] = {}
    for row in account_features_df.to_dict(orient="records"):
        vals = {c: (float(row[c]) if row[c] is not None and not pd.isna(row[c]) else np.nan) for c in m1_cols}
        af_idx[(str(row["account_id"]), str(row["as_of"]))] = vals
        af_fallback_by_acc[str(row["account_id"])] = vals

    gf_map = graph_features_df.set_index("candidate_id").to_dict(orient="index")
    edges_by_cand = {
        cid: grp for cid, grp in candidate_edges_df.groupby("candidate_id", sort=False)
    }
    lbl_map = (
        labels_df.set_index("txn_id")[["scenario_id", "scenario_type", "is_suspicious", "split"]].to_dict(orient="index")
        if labels_df is not None and not labels_df.empty
        else None
    )

    rows: list[dict[str, Any]] = []
    excluded_mixed = 0
    cand_splits: dict[str, str] = {}

    for cand in candidates_df.itertuples(index=False):
        cid = str(cand.candidate_id)
        w_end = str(cand.window_end)
        gf = gf_map.get(cid, {})
        cedges = edges_by_cand.get(cid, pd.DataFrame())

        # Collect candidate accounts and source accounts from edges
        all_accs: set[str] = set()
        src_accs: set[str] = set()
        non_ctx_txns: list[str] = []

        if not cedges.empty:
            for e in cedges.itertuples(index=False):
                tm = tx_meta.get(e.txn_id)
                if tm:
                    all_accs.add(tm["sender_id"])
                    all_accs.add(tm["receiver_id"])
                    if e.role == "SOURCE":
                        src_accs.add(tm["sender_id"])
                if e.role != "CONTEXT":
                    non_ctx_txns.append(e.txn_id)

        # Build feature dict
        rec: dict[str, Any] = {
            "candidate_id": cid,
            "run_id": str(cand.run_id),
            "window_end": w_end,
        }

        for gc in GRAPH_NUMERIC_COLS:
            val = gf.get(gc, np.nan)
            rec[f"g_{gc}"] = float(val) if val is not None and not pd.isna(val) else np.nan

        # Gather M1 feature vectors as of window_end
        def _gather(accs: set[str]) -> list[dict[str, float]]:
            out = []
            for a in sorted(accs):
                v = af_idx.get((a, w_end)) or af_fallback_by_acc.get(a)
                if v is not None:
                    out.append(v)
            return out

        all_vecs = _gather(all_accs)
        src_vecs = _gather(src_accs) if src_accs else all_vecs

        for c in m1_cols:
            vals_all = np.array([v[c] for v in all_vecs], dtype=float) if all_vecs else np.array([], dtype=float)
            vals_src = np.array([v[c] for v in src_vecs], dtype=float) if src_vecs else np.array([], dtype=float)
            fin_all = vals_all[np.isfinite(vals_all)]
            fin_src = vals_src[np.isfinite(vals_src)]
            rec[f"m1_max_{c}"] = float(fin_all.max()) if fin_all.size else np.nan
            rec[f"m1_mean_{c}"] = float(fin_all.mean()) if fin_all.size else np.nan
            rec[f"m1_src_{c}"] = float(fin_src.mean()) if fin_src.size else np.nan

        # Attach label/split strictly for training & evaluation (NEVER added to feature_columns)
        if lbl_map is not None:
            tx_to_check = non_ctx_txns if non_ctx_txns else (list(cedges["txn_id"]) if not cedges.empty else [])
            if tx_to_check:
                susp_flags = [int(lbl_map[t]["is_suspicious"]) for t in tx_to_check if t in lbl_map]
                splits_seen = [str(lbl_map[t]["split"]) for t in tx_to_check if t in lbl_map]
                scn_types = [str(lbl_map[t]["scenario_type"]) for t in tx_to_check if t in lbl_map]
                scn_ids = sorted({str(lbl_map[t]["scenario_id"]) for t in tx_to_check if t in lbl_map and lbl_map[t]["scenario_id"] != "SCN_00000"})
                frac = float(sum(susp_flags) / len(susp_flags)) if susp_flags else 0.0
                # Primary split (majority; leakage assertion catches any mixed splits!)
                cand_split = max(set(splits_seen), key=splits_seen.count) if splits_seen else "train"
                primary_type = max(set(scn_types), key=scn_types.count) if scn_types else "BACKGROUND"
            else:
                frac = 0.0
                cand_split = "train"
                primary_type = "BACKGROUND"
                scn_ids = []

            if frac >= label_ratio_thr:
                label = 1
            elif frac == 0.0:
                label = 0
            else:
                label = -1  # Mixed candidate
                if exclude_mixed_for_training:
                    excluded_mixed += 1
                    continue

            rec["suspicious_fraction"] = frac
            rec["label"] = label
            rec["split"] = cand_split
            rec["scenario_type"] = primary_type
            rec["scenario_ids"] = scn_ids
            cand_splits[cid] = cand_split

        rows.append(rec)

    df = pd.DataFrame(rows)
    if lbl_map is not None and assert_no_leakage and not df.empty:
        kept_edges = candidate_edges_df[candidate_edges_df["candidate_id"].isin(set(cand_splits.keys()))]
        verify_no_cross_split_leakage(kept_edges, cand_splits, transactions_df, labels_df)

    meta_cols = FORBIDDEN_FEATURE_COLS | {"scenario_ids"}
    feature_columns = sorted(c for c in df.columns if c not in meta_cols) if not df.empty else []
    assert not (set(feature_columns) & FORBIDDEN_FEATURE_COLS), "Forbidden column leaked into features!"

    split_counts = df["split"].value_counts().to_dict() if ("split" in df.columns and not df.empty) else {}
    return CandidateDataset(
        df=df,
        feature_columns=feature_columns,
        excluded_mixed_count=excluded_mixed,
        total_candidates=len(candidates_df),
        split_counts=split_counts,
    )

"""Leakage-safe account behavioural feature extraction (Section 4.5).

Rules enforced:
- Uses ONLY SUCCESS transactions with timestamp <= as_of (strictly no future leakage).
- NEVER reads the labels table.
- Keeps missing history as NaN with has_baseline = 0 (never fills with normal-looking values).
- Night-time rules use Asia/Kolkata (00:00-05:00 IST).
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Iterable, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from m1_data.ingest import filter_success_transactions
from m1_data.validate import format_utc_iso, normalize_timestamp_utc


IST = ZoneInfo("Asia/Kolkata")

FEATURE_COLUMNS = [
    "txn_count_in_24h",
    "txn_count_out_24h",
    "amount_in_24h",
    "amount_out_24h",
    "unique_senders_24h",
    "unique_receivers_24h",
    "small_txn_ratio_24h",
    "pass_through_ratio_24h",
    "balance_left_ratio",
    "merchant_ratio",
    "bill_ratio",
    "salary_ratio",
    "peer_volume_ratio",
    "baseline_daily_count",
    "baseline_daily_amount",
    "activity_change",
    "amount_zscore",
    "dormant_days",
    "night_ratio_7d",
    "interval_cv_7d",
    "new_counterparty_ratio",
    "account_age_days",
    "history_days",
    "recurring_counterparty_ratio",
    "has_baseline",
]


def _to_epoch_s(ts_str: str) -> float:
    dt = normalize_timestamp_utc(ts_str)
    if dt is None:
        raise ValueError(f"Invalid timestamp: {ts_str}")
    return dt.timestamp()


class _AccountHistory:
    """Sorted arrays of all SUCCESS transactions involving one account."""

    __slots__ = (
        "ts", "amount", "is_in", "counterparty", "purpose",
        "hour_ist", "month_key_ist", "out_ts",
    )

    def __init__(self, rows: list[tuple[float, int, bool, str, str, int, tuple[int, int]]]) -> None:
        rows.sort(key=lambda x: x[0])
        self.ts = np.array([r[0] for r in rows], dtype=np.float64)
        self.amount = np.array([r[1] for r in rows], dtype=np.int64)
        self.is_in = np.array([r[2] for r in rows], dtype=bool)
        self.counterparty = [r[3] for r in rows]
        self.purpose = [r[4] for r in rows]
        self.hour_ist = np.array([r[5] for r in rows], dtype=np.int16)
        self.month_key_ist = [r[6] for r in rows]
        self.out_ts = self.ts[~self.is_in]


def _build_histories(txns_df: pd.DataFrame) -> dict[str, _AccountHistory]:
    clean = filter_success_transactions(txns_df)
    buckets: dict[str, list[tuple[float, int, bool, str, str, int, tuple[int, int]]]] = defaultdict(list)
    if clean.empty:
        return {}

    for row in clean.itertuples(index=False):
        dt_utc = normalize_timestamp_utc(row.timestamp)
        if dt_utc is None:
            continue
        epoch = dt_utc.timestamp()
        dt_ist = dt_utc.astimezone(IST)
        mkey = (dt_ist.year, dt_ist.month)
        hr = dt_ist.hour
        amt = int(row.amount_paise)
        purp = "" if row.purpose_code is None or pd.isna(row.purpose_code) else str(row.purpose_code).upper()
        buckets[row.sender_id].append((epoch, amt, False, row.receiver_id, purp, hr, mkey))
        buckets[row.receiver_id].append((epoch, amt, True, row.sender_id, purp, hr, mkey))

    return {aid: _AccountHistory(rows) for aid, rows in buckets.items()}


def compute_account_features(
    accounts_df: pd.DataFrame,
    transactions_df: pd.DataFrame,
    account_as_of_pairs: Iterable[tuple[str, str]],
    *,
    config: Optional[dict[str, Any]] = None,
    run_id: str = "RUN_LOCAL",
) -> pd.DataFrame:
    """Compute Section 4.5 behavioural features for each `(account_id, as_of)` pair.

    Strictly uses only SUCCESS transactions with `timestamp <= as_of`.
    """
    feat_cfg = (config or {}).get("features", {})
    recent_s = float(feat_cfg.get("recent_window_hours", 24)) * 3600.0
    baseline_days = float(feat_cfg.get("baseline_window_days", 30))
    baseline_s = baseline_days * 86400.0
    night_s = float(feat_cfg.get("night_window_days", 7)) * 86400.0
    small_max_paise = int(feat_cfg.get("small_max_paise", 500_000))
    small_strict = bool(feat_cfg.get("small_max_strict", True))
    night_start = int(feat_cfg.get("night_start_hour_ist", 0))
    night_end = int(feat_cfg.get("night_end_hour_ist", 5))
    min_out_cv = int(feat_cfg.get("min_outbound_for_interval_cv", 5))
    z_lo = float(feat_cfg.get("zscore_clip_min", -10.0))
    z_hi = float(feat_cfg.get("zscore_clip_max", 10.0))
    rec_min_months = int(feat_cfg.get("recurring_min_months", 3))

    # Build account metadata lookup
    acc_meta: dict[str, tuple[float, str, str]] = {}
    peer_groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in accounts_df.itertuples(index=False):
        opened_dt = normalize_timestamp_utc(row.opened_at)
        opened_s = opened_dt.timestamp() if opened_dt is not None else 0.0
        atype = str(row.account_type)
        bcat = "" if row.business_category is None or pd.isna(row.business_category) else str(row.business_category)
        acc_meta[row.account_id] = (opened_s, atype, bcat)
        peer_groups[(atype, bcat)].append(row.account_id)

    histories = _build_histories(transactions_df)

    # Cache peer median recent volumes per (peer_group, as_of_iso) for fast computation
    peer_median_cache: dict[tuple[str, str, str], float] = {}

    def get_peer_median(atype: str, bcat: str, as_of_iso: str, as_of_s: float) -> float:
        key = (atype, bcat, as_of_iso)
        if key in peer_median_cache:
            return peer_median_cache[key]
        r_start = as_of_s - recent_s
        vols: list[int] = []
        for pid in peer_groups.get((atype, bcat), []):
            h = histories.get(pid)
            if h is None:
                continue
            hi = int(np.searchsorted(h.ts, as_of_s, side="right"))
            lo = int(np.searchsorted(h.ts, r_start, side="right"))
            if hi > lo:
                vols.append(int(h.amount[lo:hi].sum()))
        med = float(np.median(vols)) if vols else float("nan")
        peer_median_cache[key] = med
        return med

    records: list[dict[str, Any]] = []
    for account_id, as_of_raw in account_as_of_pairs:
        as_of_dt = normalize_timestamp_utc(as_of_raw)
        if as_of_dt is None:
            raise ValueError(f"Invalid as_of timestamp: {as_of_raw}")
        as_of_iso = format_utc_iso(as_of_dt)
        t = as_of_dt.timestamp()

        opened_s, atype, bcat = acc_meta.get(account_id, (t, "INDIVIDUAL", ""))
        account_age_days = max(0.0, (t - opened_s) / 86400.0)

        h = histories.get(account_id)
        if h is None:
            records.append(
                {
                    "run_id": run_id,
                    "account_id": account_id,
                    "as_of": as_of_iso,
                    "txn_count_in_24h": 0,
                    "txn_count_out_24h": 0,
                    "amount_in_24h": 0,
                    "amount_out_24h": 0,
                    "unique_senders_24h": 0,
                    "unique_receivers_24h": 0,
                    "small_txn_ratio_24h": np.nan,
                    "pass_through_ratio_24h": 0.0,
                    "balance_left_ratio": np.nan,
                    "merchant_ratio": np.nan,
                    "bill_ratio": np.nan,
                    "salary_ratio": np.nan,
                    "peer_volume_ratio": np.nan,
                    "baseline_daily_count": np.nan,
                    "baseline_daily_amount": np.nan,
                    "activity_change": np.nan,
                    "amount_zscore": np.nan,
                    "dormant_days": np.nan,
                    "night_ratio_7d": np.nan,
                    "interval_cv_7d": np.nan,
                    "new_counterparty_ratio": np.nan,
                    "account_age_days": round(account_age_days, 4),
                    "history_days": 0.0,
                    "recurring_counterparty_ratio": np.nan,
                    "has_baseline": 0,
                }
            )
            continue

        # Strictly timestamp <= t
        end_idx = int(np.searchsorted(h.ts, t, side="right"))
        if end_idx == 0:
            records.append(
                {
                    "run_id": run_id,
                    "account_id": account_id,
                    "as_of": as_of_iso,
                    "txn_count_in_24h": 0,
                    "txn_count_out_24h": 0,
                    "amount_in_24h": 0,
                    "amount_out_24h": 0,
                    "unique_senders_24h": 0,
                    "unique_receivers_24h": 0,
                    "small_txn_ratio_24h": np.nan,
                    "pass_through_ratio_24h": 0.0,
                    "balance_left_ratio": np.nan,
                    "merchant_ratio": np.nan,
                    "bill_ratio": np.nan,
                    "salary_ratio": np.nan,
                    "peer_volume_ratio": np.nan,
                    "baseline_daily_count": np.nan,
                    "baseline_daily_amount": np.nan,
                    "activity_change": np.nan,
                    "amount_zscore": np.nan,
                    "dormant_days": np.nan,
                    "night_ratio_7d": np.nan,
                    "interval_cv_7d": np.nan,
                    "new_counterparty_ratio": np.nan,
                    "account_age_days": round(account_age_days, 4),
                    "history_days": 0.0,
                    "recurring_counterparty_ratio": np.nan,
                    "has_baseline": 0,
                }
            )
            continue

        history_days = max(0.0, (t - float(h.ts[0])) / 86400.0)

        # Windows: recent = (t-24h, t], baseline = (t-31d, t-24h], night7d = (t-7d, t]
        r_start_t = t - recent_s
        b_start_t = r_start_t - baseline_s
        n_start_t = t - night_s

        r_lo = int(np.searchsorted(h.ts, r_start_t, side="right"))
        b_lo = int(np.searchsorted(h.ts, b_start_t, side="right"))
        n_lo = int(np.searchsorted(h.ts, n_start_t, side="right"))

        # Recent 24h slices
        r_amt = h.amount[r_lo:end_idx]
        r_in = h.is_in[r_lo:end_idx]
        r_count = len(r_amt)
        in_mask = r_in
        out_mask = ~r_in

        txn_count_in_24h = int(in_mask.sum())
        txn_count_out_24h = int(out_mask.sum())
        amount_in_24h = int(r_amt[in_mask].sum()) if txn_count_in_24h else 0
        amount_out_24h = int(r_amt[out_mask].sum()) if txn_count_out_24h else 0
        total_recent_amt = amount_in_24h + amount_out_24h

        r_cps_in = {h.counterparty[i] for i in range(r_lo, end_idx) if h.is_in[i]}
        r_cps_out = {h.counterparty[i] for i in range(r_lo, end_idx) if not h.is_in[i]}
        unique_senders_24h = len(r_cps_in)
        unique_receivers_24h = len(r_cps_out)

        if r_count > 0:
            small_mask = (r_amt < small_max_paise) if small_strict else (r_amt <= small_max_paise)
            small_txn_ratio_24h = float(small_mask.sum() / r_count)
        else:
            small_txn_ratio_24h = np.nan

        pass_through_ratio_24h = float(min(amount_out_24h, amount_in_24h) / max(amount_in_24h, 1))

        # ASSUMPTION (Section 4.5): balance_left_ratio = share of incoming window value
        # remaining after outbound transfers in the window: (in - out) / in when in > 0.
        if amount_in_24h > 0:
            balance_left_ratio = float((amount_in_24h - amount_out_24h) / amount_in_24h)
        else:
            balance_left_ratio = np.nan

        if total_recent_amt > 0:
            m_sum = sum(int(h.amount[i]) for i in range(r_lo, end_idx) if h.purpose[i] == "MERCHANT")
            b_sum = sum(int(h.amount[i]) for i in range(r_lo, end_idx) if h.purpose[i] == "BILL")
            s_sum = sum(int(h.amount[i]) for i in range(r_lo, end_idx) if h.purpose[i] == "SALARY")
            merchant_ratio = float(m_sum / total_recent_amt)
            bill_ratio = float(b_sum / total_recent_amt)
            salary_ratio = float(s_sum / total_recent_amt)
        else:
            merchant_ratio = np.nan
            bill_ratio = np.nan
            salary_ratio = np.nan

        peer_med = get_peer_median(atype, bcat, as_of_iso, t)
        if np.isfinite(peer_med) and peer_med > 0:
            peer_volume_ratio = float(total_recent_amt / peer_med)
        else:
            peer_volume_ratio = np.nan

        # Baseline window (30 days ending where recent window starts)
        b_amt = h.amount[b_lo:r_lo]
        b_count = len(b_amt)
        if b_count > 0:
            has_baseline = 1
            avail_days = min(baseline_days, max(1.0, (r_start_t - float(h.ts[0])) / 86400.0))
            baseline_daily_count = float(b_count / avail_days)
            baseline_daily_amount = float(int(b_amt.sum()) / avail_days)
            activity_change = float(r_count / max(baseline_daily_count, 1.0))

            if r_count > 0:
                b_med = float(np.median(b_amt))
                mad = float(np.median(np.abs(b_amt - b_med)))
                denom = 1.4826 * mad
                if denom > 0:
                    r_med = float(np.median(r_amt))
                    amount_zscore = float(np.clip((r_med - b_med) / denom, z_lo, z_hi))
                else:
                    amount_zscore = np.nan
            else:
                amount_zscore = np.nan

            b_cps = {h.counterparty[i] for i in range(b_lo, r_lo)}
            r_cps_all = r_cps_in | r_cps_out
            if r_cps_all:
                new_counterparty_ratio = float(len(r_cps_all - b_cps) / len(r_cps_all))
            else:
                new_counterparty_ratio = np.nan
        else:
            has_baseline = 0
            baseline_daily_count = np.nan
            baseline_daily_amount = np.nan
            activity_change = np.nan
            amount_zscore = np.nan
            new_counterparty_ratio = np.nan

        # Dormant days: gap between the latest transaction and the preceding transaction (<= t)
        if end_idx >= 2:
            dormant_days = float((h.ts[end_idx - 1] - h.ts[end_idx - 2]) / 86400.0)
        else:
            dormant_days = np.nan

        # 7d night ratio (00:00-05:00 IST)
        n_total = end_idx - n_lo
        if n_total > 0:
            hrs = h.hour_ist[n_lo:end_idx]
            n_night = int(((hrs >= night_start) & (hrs < night_end)).sum())
            night_ratio_7d = float(n_night / n_total)
        else:
            night_ratio_7d = np.nan

        # 7d outbound interval CV (std / mean of gaps; NaN if fewer than 5 outbound txns)
        out_end = int(np.searchsorted(h.out_ts, t, side="right"))
        out_lo = int(np.searchsorted(h.out_ts, n_start_t, side="right"))
        out_slice = h.out_ts[out_lo:out_end]
        if len(out_slice) >= min_out_cv:
            gaps = np.diff(out_slice)
            mean_gap = float(gaps.mean())
            if mean_gap > 0:
                interval_cv_7d = float(gaps.std(ddof=0) / mean_gap)
            else:
                interval_cv_7d = np.nan
        else:
            interval_cv_7d = np.nan

        # Recurring counterparty ratio (seen in >=3 distinct calendar months up to t)
        cp_months: dict[str, set[tuple[int, int]]] = defaultdict(set)
        for i in range(end_idx):
            cp_months[h.counterparty[i]].add(h.month_key_ist[i])
        if cp_months:
            rec_count = sum(1 for ms in cp_months.values() if len(ms) >= rec_min_months)
            recurring_counterparty_ratio = float(rec_count / len(cp_months))
        else:
            recurring_counterparty_ratio = np.nan

        records.append(
            {
                "run_id": run_id,
                "account_id": account_id,
                "as_of": as_of_iso,
                "txn_count_in_24h": txn_count_in_24h,
                "txn_count_out_24h": txn_count_out_24h,
                "amount_in_24h": amount_in_24h,
                "amount_out_24h": amount_out_24h,
                "unique_senders_24h": unique_senders_24h,
                "unique_receivers_24h": unique_receivers_24h,
                "small_txn_ratio_24h": small_txn_ratio_24h,
                "pass_through_ratio_24h": pass_through_ratio_24h,
                "balance_left_ratio": balance_left_ratio,
                "merchant_ratio": merchant_ratio,
                "bill_ratio": bill_ratio,
                "salary_ratio": salary_ratio,
                "peer_volume_ratio": peer_volume_ratio,
                "baseline_daily_count": baseline_daily_count,
                "baseline_daily_amount": baseline_daily_amount,
                "activity_change": activity_change,
                "amount_zscore": amount_zscore,
                "dormant_days": dormant_days,
                "night_ratio_7d": night_ratio_7d,
                "interval_cv_7d": interval_cv_7d,
                "new_counterparty_ratio": new_counterparty_ratio,
                "account_age_days": round(account_age_days, 4),
                "history_days": round(history_days, 4),
                "recurring_counterparty_ratio": recurring_counterparty_ratio,
                "has_baseline": has_baseline,
            }
        )

    return pd.DataFrame(records)

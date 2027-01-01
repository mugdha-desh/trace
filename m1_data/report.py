"""Automated synthetic data realism report (Section 4.8)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from zoneinfo import ZoneInfo

from m1_data.features import FEATURE_COLUMNS as M1_FEATURE_COLUMNS, compute_account_features
from m1_data.generate import GeneratedDataset
from m1_data.validate import normalize_timestamp_utc


IST = ZoneInfo("Asia/Kolkata")


def _safe_auc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    mask = np.isfinite(scores)
    if mask.sum() < 10:
        return None
    yt = y_true[mask]
    sc = scores[mask]
    if len(np.unique(yt)) < 2 or len(np.unique(sc)) < 2:
        return None
    return float(roc_auc_score(yt, sc))


def generate_realism_report(
    dataset: GeneratedDataset,
    config: dict[str, Any],
    *,
    write_files: bool = True,
) -> dict[str, Any]:
    """Produce data_report.md and overlap PNG plots verifying Section 4.8 requirements."""
    paths = config.get("paths", {})
    rc = config.get("realism_checks", {})
    max_auc = float(rc.get("max_single_feature_auc", 0.90))
    min_auc = float(rc.get("min_single_feature_auc", 0.10))

    accounts = dataset.accounts
    txns = dataset.transactions
    labels = dataset.labels
    merged = txns.merge(labels, on="txn_id", how="inner")

    # 1. Integrity checks
    acc_set = set(accounts["account_id"])
    orphan_senders = int((~txns["sender_id"].isin(acc_set)).sum())
    orphan_receivers = int((~txns["receiver_id"].isin(acc_set)).sum())
    dup_acc_ids = int(accounts["account_id"].duplicated().sum())
    dup_txn_ids = int(txns["txn_id"].duplicated().sum())

    running = dict(zip(accounts["account_id"], accounts["opening_balance_paise"]))
    neg_count = 0
    for r in txns.itertuples(index=False):
        if r.status != "SUCCESS":
            continue
        running[r.sender_id] -= int(r.amount_paise)
        running[r.receiver_id] += int(r.amount_paise)
        if running[r.sender_id] < 0:
            neg_count += 1

    # 2. Cross-split isolation check (strictly on scenario/active splits)
    split_leak_accounts = 0
    if not merged.empty:
        acc_splits: dict[str, set[str]] = {}
        for r in merged.itertuples(index=False):
            acc_splits.setdefault(r.sender_id, set()).add(r.split)
            acc_splits.setdefault(r.receiver_id, set()).add(r.split)
        split_leak_accounts = sum(1 for sp in acc_splits.values() if len(sp) > 1)

    # 3. Leakage check on IDs, row order, channel, account age, amount, IST hour
    merged["row_order"] = np.arange(len(merged))
    merged["txn_id_num"] = merged["txn_id"].str.replace("TXN_", "", regex=False).astype(int)
    merged["is_imps"] = (merged["channel"] == "IMPS").astype(float)
    merged["log_amount"] = np.log1p(merged["amount_paise"].astype(float) / 100.0)
    hours_ist = []
    epochs = []
    for ts in merged["timestamp"]:
        dt = normalize_timestamp_utc(ts)
        assert dt is not None
        epochs.append(dt.timestamp())
        hours_ist.append(dt.astimezone(IST).hour + dt.astimezone(IST).minute / 60.0)
    merged["epoch_s"] = epochs
    merged["hour_ist"] = hours_ist

    acc_open_map = {
        r.account_id: normalize_timestamp_utc(r.opened_at).timestamp()  # type: ignore[union-attr]
        for r in accounts.itertuples(index=False)
    }
    merged["sender_age_days"] = [
        (ep - acc_open_map[aid]) / 86400.0
        for ep, aid in zip(merged["epoch_s"], merged["sender_id"])
    ]

    # Sender inter-txn gaps
    merged_sorted = merged.sort_values(["sender_id", "epoch_s"])
    merged_sorted["gap_s"] = merged_sorted.groupby("sender_id")["epoch_s"].diff()

    # Check proxy AUCs (plus active-window row_order AUC excluding history days 1-92)
    hist_end_s = normalize_timestamp_utc(dataset.metadata["history_end_utc"]).timestamp()  # type: ignore[union-attr]
    active_mask = merged["epoch_s"] >= hist_end_s
    y = merged["is_suspicious"].to_numpy(dtype=int)
    proxy_aucs: dict[str, float | None] = {
        "row_order_full_incl_history": _safe_auc(y, merged["row_order"].to_numpy(dtype=float)),
        "row_order_active_windows": _safe_auc(
            y[active_mask], merged.loc[active_mask, "row_order"].to_numpy(dtype=float)
        ),
        "txn_id_num_active_windows": _safe_auc(
            y[active_mask], merged.loc[active_mask, "txn_id_num"].to_numpy(dtype=float)
        ),
        "channel_is_imps": _safe_auc(y, merged["is_imps"].to_numpy(dtype=float)),
        "sender_age_days": _safe_auc(y, merged["sender_age_days"].to_numpy(dtype=float)),
        "log_amount_rupees": _safe_auc(y, merged["log_amount"].to_numpy(dtype=float)),
        "hour_ist": _safe_auc(y, merged["hour_ist"].to_numpy(dtype=float)),
        "sender_gap_s": _safe_auc(
            merged_sorted["is_suspicious"].to_numpy(dtype=int),
            merged_sorted["gap_s"].to_numpy(dtype=float),
        ),
    }

    auc_violations = [
        name for name, val in proxy_aucs.items()
        if val is not None and (val > max_auc or val < min_auc)
    ]

    # 4. Counts by scenario_type and split
    scn_df = pd.DataFrame(dataset.metadata.get("scenario_records", []))
    by_cap_split = (
        scn_df.groupby(["is_suspicious", "capability", "split"]).size().unstack(fill_value=0)
        if not scn_df.empty else pd.DataFrame()
    )
    by_diff = (
        scn_df[scn_df["is_suspicious"] == 1]["difficulty"].value_counts().to_dict()
        if not scn_df.empty else {}
    )
    mixed_by_split = (
        scn_df[(scn_df["is_suspicious"] == 1) & (scn_df["is_mixed"] == True)].groupby("split").size().to_dict()
        if (not scn_df.empty and "is_mixed" in scn_df.columns) else {}
    )
    demo_verif_counts = (
        scn_df[scn_df.get("is_demo_verification", pd.Series(False, index=scn_df.index)) == True]
        .groupby(["capability", "split"]).size().to_dict()
        if (not scn_df.empty and "is_demo_verification" in scn_df.columns) else {}
    )

    # 4b. Sampled NaN / missing-baseline audit (read-only on M1 features, no labels read)
    nan_rates: dict[str, float] = {}
    missing_baseline_rate: float | None = None
    if not accounts.empty and not txns.empty:
        sample_accs = sorted(accounts["account_id"].unique())[: min(300, len(accounts))]
        as_of_iso = str(dataset.metadata.get("test_end_utc", txns["timestamp"].iloc[-1]))
        pairs = [(aid, as_of_iso) for aid in sample_accs]
        feat_sample = compute_account_features(accounts, txns, pairs, config=config, run_id="RUN_REPORT_AUDIT")
        if not feat_sample.empty:
            missing_baseline_rate = float((feat_sample["has_baseline"] == 0).mean())
            for col in M1_FEATURE_COLUMNS:
                if col in feat_sample.columns:
                    nan_rates[col] = round(float(feat_sample[col].isna().mean()), 4)

    # 5. Generate overlap plots (amounts, IST hours, gaps)
    plot_files: list[str] = []
    if write_files:
        plots_dir = Path(paths.get("plots_dir", "data/plots"))
        plots_dir.mkdir(parents=True, exist_ok=True)
        susp = merged[merged["is_suspicious"] == 1]
        legit = merged[merged["is_suspicious"] == 0]

        # Plot 1: Log amount overlap
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(np.log10(legit["amount_paise"] / 100.0 + 1), bins=40, density=True, alpha=0.55, label="Legitimate")
        ax.hist(np.log10(susp["amount_paise"] / 100.0 + 1), bins=40, density=True, alpha=0.55, label="Suspicious")
        ax.set_xlabel("log10(Amount in INR + 1)")
        ax.set_ylabel("Density")
        ax.set_title("Amount Distribution Overlap (Suspicious vs Legitimate)")
        ax.legend()
        p1 = plots_dir / "amount_overlap.png"
        fig.tight_layout()
        fig.savefig(p1, dpi=120)
        plt.close(fig)
        plot_files.append(str(p1))

        # Plot 2: IST hour overlap
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(legit["hour_ist"], bins=24, range=(0, 24), density=True, alpha=0.55, label="Legitimate")
        ax.hist(susp["hour_ist"], bins=24, range=(0, 24), density=True, alpha=0.55, label="Suspicious")
        ax.set_xlabel("Hour of Day (IST)")
        ax.set_ylabel("Density")
        ax.set_title("Activity Hour Overlap (IST)")
        ax.legend()
        p2 = plots_dir / "hour_ist_overlap.png"
        fig.tight_layout()
        fig.savefig(p2, dpi=120)
        plt.close(fig)
        plot_files.append(str(p2))

        # Plot 3: Inter-transaction gap overlap
        s_gaps = merged_sorted[(merged_sorted["is_suspicious"] == 1) & merged_sorted["gap_s"].notna()]["gap_s"]
        l_gaps = merged_sorted[(merged_sorted["is_suspicious"] == 0) & merged_sorted["gap_s"].notna()]["gap_s"]
        fig, ax = plt.subplots(figsize=(7, 4))
        if len(l_gaps):
            ax.hist(np.log10(l_gaps.clip(lower=1.0)), bins=40, density=True, alpha=0.55, label="Legitimate")
        if len(s_gaps):
            ax.hist(np.log10(s_gaps.clip(lower=1.0)), bins=40, density=True, alpha=0.55, label="Suspicious")
        ax.set_xlabel("log10(Sender Inter-Txn Gap in Seconds)")
        ax.set_ylabel("Density")
        ax.set_title("Inter-Transaction Gap Overlap")
        ax.legend()
        p3 = plots_dir / "gap_overlap.png"
        fig.tight_layout()
        fig.savefig(p3, dpi=120)
        plt.close(fig)
        plot_files.append(str(p3))

        # Render markdown report
        report_md_path = Path(paths.get("data_report_md", "data/data_report.md"))
        report_md_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# TRACE Synthetic Data Realism Report (Section 4.8)",
            "",
            f"- **Seed:** `{dataset.metadata['seed']}`",
            f"- **Profile:** `{dataset.metadata['profile']}`",
            f"- **SHA-256 Checksum:** `{dataset.checksum}`",
            f"- **Accounts:** {len(accounts)}",
            f"- **Transactions:** {len(txns)} (SUCCESS: {int((txns['status'] == 'SUCCESS').sum())}, "
            f"FAILED: {int((txns['status'] == 'FAILED').sum())}, REVERSED: {int((txns['status'] == 'REVERSED').sum())})",
            f"- **Suspicious transactions:** {dataset.metadata['n_suspicious_txns']} "
            f"({dataset.metadata['suspicious_txn_ratio'] * 100:.2f}%, target 3.0%–8.0%)",
            f"- **Mixed-pattern suspicious scenarios:** {dataset.metadata['mixed_pattern_ratio'] * 100:.1f}% (target ≥20%)",
            f"- **Date range (UTC):** `{txns['timestamp'].iloc[0]}` to `{txns['timestamp'].iloc[-1]}`",
            "",
            "## Integrity Checks",
            "",
            "| Check | Count | Status |",
            "|---|---|---|",
            f"| Negative running balances | {neg_count} | {'PASS' if neg_count == 0 else 'FAIL'} |",
            f"| Orphan sender accounts | {orphan_senders} | {'PASS' if orphan_senders == 0 else 'FAIL'} |",
            f"| Orphan receiver accounts | {orphan_receivers} | {'PASS' if orphan_receivers == 0 else 'FAIL'} |",
            f"| Duplicate account IDs | {dup_acc_ids} | {'PASS' if dup_acc_ids == 0 else 'FAIL'} |",
            f"| Duplicate txn IDs | {dup_txn_ids} | {'PASS' if dup_txn_ids == 0 else 'FAIL'} |",
            f"| Cross-split shared accounts | {split_leak_accounts} | {'PASS' if split_leak_accounts == 0 else 'FAIL'} |",
            "",
            "## Single-Feature Proxy Leakage & Realism AUC Check",
            "",
            f"Target: no single feature has ROC AUC > `{max_auc}` or < `{min_auc}`.",
            "*(Proxy on transaction-level labels; re-run on M2 candidate labels after Amey's module integrates.)*",
            "",
            "| Feature / Metadata | ROC AUC | Status |",
            "|---|---|---|",
        ]
        for k, v in proxy_aucs.items():
            if v is None:
                lines.append(f"| `{k}` | N/A | SKIP |")
            else:
                ok = min_auc <= v <= max_auc
                lines.append(f"| `{k}` | {v:.4f} | {'PASS' if ok else 'FLAG'} |")

        lines.extend([
            "",
            "## Suspicious Difficulty Distribution",
            "",
            f"`{by_diff}`",
            "",
            "## Scenario Counts by Capability and Split",
            "",
            "```text",
            by_cap_split.to_string() if not by_cap_split.empty else "(none)",
            "```",
            "",
            "## Mixed-Pattern Counts per Split (Scenario-Level)",
            "",
            "*(Mixed M2 candidate exclusion counts — where 0% < suspicious non-CONTEXT txns < 50% — are reported by `m3_risk/dataset.py` once real M2 candidates are integrated.)*",
            "",
            "| Split | Mixed-Pattern Suspicious Scenarios |",
            "|---|---|",
            f"| `train` | {mixed_by_split.get('train', 0)} |",
            f"| `validation` | {mixed_by_split.get('validation', 0)} |",
            f"| `test` | {mixed_by_split.get('test', 0)} |",
            "",
            "## Demo-Verification Slice & `COMMISSION_CUT` Audit Note",
            "",
            "- **Audit finding (previous 7 vs 6 count):** `DEMO_PEEL_CHAIN` was previously tagged with `capability=\"COMMISSION_CUT\"`, causing `test` to show 7 scenarios instead of 6. It is now tagged as `capability=\"DEMO_PEEL_CHAIN\"` (`is_demo_verification=True`), restoring exact `18 / 6 / 6` counts for `COMMISSION_CUT`.",
            "- **Balanced `DEMO_CYCLE` & `DEMO_RING` coverage:** Train and validation pools now include circular loop (`DEMO_CIRCULAR_LOOP`) and smaller structuring-ring (`DEMO_RING_SMALL_VALUE_SPLIT_MERGE`) scenarios with `is_demo_verification=False`, while the Section 1.3 demo ring / loop / peel chain remain in `test` explicitly tagged as `is_demo_verification=True`.",
            f"- **Demo-verification slice counts:** `{demo_verif_counts}`",
            "",
            "## Missing-Baseline & NaN Rates (Sampled M1 Features)",
            "",
            f"- **Sample size:** {min(300, len(accounts))} accounts evaluated at `{dataset.metadata.get('test_end_utc', '')}` (`NaN` preserved; never filled with normal-looking values).",
            f"- **`has_baseline == 0` rate:** {f'{missing_baseline_rate * 100:.2f}%' if missing_baseline_rate is not None else 'N/A'}",
            "",
            "| Feature | NaN Rate |",
            "|---|---|",
            *[
                f"| `{col}` | {nan_rates[col] * 100:.2f}% |"
                for col in (
                    "baseline_daily_count", "amount_zscore", "new_counterparty_ratio",
                    "dormant_days", "night_ratio_7d", "interval_cv_7d",
                    "balance_left_ratio", "small_txn_ratio_24h", "recurring_counterparty_ratio",
                )
                if col in nan_rates
            ],
            "",
            "## Overlap Plots",
            "",
        ])
        for pf in plot_files:
            lines.append(f"- `{pf}`")
        lines.extend([
            "",
            "## TRACE-to-TechMinds Naming Note",
            "- **`TRACE`** (Financial Network Intelligence) is the prototype/repository brand used in the README and module headers.",
            "- **`Team TechMinds (DMFT322_TechMinds)`** is the official PICT TechFiesta '27 team identifier for problem statement **FT-04** (*AI-Based Detection of Money-Mule & Layered Transaction Networks*). Both refer to the same codebase and specification.",
            "",
            "## Manual Review Pending (Section 4.8)",
            "- Amey and Mugdha to review 5 random suspicious and 5 legitimate scenarios per capability.",
        ])
        report_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "negative_balances": neg_count,
        "orphan_senders": orphan_senders,
        "orphan_receivers": orphan_receivers,
        "dup_acc_ids": dup_acc_ids,
        "dup_txn_ids": dup_txn_ids,
        "split_leak_accounts": split_leak_accounts,
        "proxy_aucs": proxy_aucs,
        "auc_violations": auc_violations,
        "difficulty_counts": by_diff,
        "mixed_by_split": mixed_by_split,
        "missing_baseline_rate": missing_baseline_rate,
        "nan_rates": nan_rates,
        "suspicious_txn_ratio": dataset.metadata["suspicious_txn_ratio"],
        "mixed_pattern_ratio": dataset.metadata["mixed_pattern_ratio"],
        "checksum": dataset.checksum,
        "plot_files": plot_files,
    }

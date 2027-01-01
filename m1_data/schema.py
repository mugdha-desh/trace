"""SQLite schema initializer and parameterized persistence helpers for M1 (Section 4.1).

NOTE: Mugdha owns the authoritative full database schema (including M4 tables).
This module initializes the M1 tables and indexes with WAL mode and foreign keys.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Iterable

import pandas as pd


M1_DDL = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS accounts (
    account_id TEXT PRIMARY KEY,
    account_type TEXT NOT NULL CHECK (account_type IN ('INDIVIDUAL', 'MSME', 'EXIT_WALLET')),
    business_category TEXT NULL,
    opened_at TEXT NOT NULL,
    opening_balance_paise INTEGER NOT NULL CHECK (opening_balance_paise >= 0)
);

CREATE TABLE IF NOT EXISTS transactions (
    txn_id TEXT PRIMARY KEY,
    sender_id TEXT NOT NULL,
    receiver_id TEXT NOT NULL,
    amount_paise INTEGER NOT NULL CHECK (amount_paise > 0),
    timestamp TEXT NOT NULL,
    channel TEXT NOT NULL CHECK (channel IN ('UPI', 'IMPS')),
    purpose_code TEXT NULL,
    status TEXT NOT NULL CHECK (status IN ('SUCCESS', 'FAILED', 'REVERSED')),
    FOREIGN KEY (sender_id) REFERENCES accounts (account_id),
    FOREIGN KEY (receiver_id) REFERENCES accounts (account_id)
);

-- Labels are stored strictly separately and MUST NEVER be read by feature, graph, or scoring code.
CREATE TABLE IF NOT EXISTS labels (
    txn_id TEXT PRIMARY KEY,
    scenario_id TEXT NOT NULL,
    scenario_type TEXT NOT NULL,
    is_suspicious INTEGER NOT NULL CHECK (is_suspicious IN (0, 1)),
    split TEXT NOT NULL CHECK (split IN ('train', 'validation', 'test')),
    FOREIGN KEY (txn_id) REFERENCES transactions (txn_id)
);

CREATE TABLE IF NOT EXISTS account_features (
    run_id TEXT NOT NULL,
    account_id TEXT NOT NULL,
    as_of TEXT NOT NULL,
    txn_count_in_24h INTEGER,
    txn_count_out_24h INTEGER,
    amount_in_24h INTEGER,
    amount_out_24h INTEGER,
    unique_senders_24h INTEGER,
    unique_receivers_24h INTEGER,
    small_txn_ratio_24h REAL,
    pass_through_ratio_24h REAL,
    balance_left_ratio REAL,
    merchant_ratio REAL,
    bill_ratio REAL,
    salary_ratio REAL,
    peer_volume_ratio REAL,
    baseline_daily_count REAL,
    baseline_daily_amount REAL,
    activity_change REAL,
    amount_zscore REAL,
    dormant_days REAL,
    night_ratio_7d REAL,
    interval_cv_7d REAL,
    new_counterparty_ratio REAL,
    account_age_days REAL,
    history_days REAL,
    recurring_counterparty_ratio REAL,
    has_baseline INTEGER NOT NULL CHECK (has_baseline IN (0, 1)),
    PRIMARY KEY (run_id, account_id, as_of),
    FOREIGN KEY (account_id) REFERENCES accounts (account_id)
);

CREATE TABLE IF NOT EXISTS behaviour_flags (
    run_id TEXT NOT NULL,
    flag_id TEXT NOT NULL,
    detector TEXT NOT NULL,
    account_id TEXT NOT NULL,
    txn_ids_json TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    PRIMARY KEY (run_id, flag_id),
    FOREIGN KEY (account_id) REFERENCES accounts (account_id)
);

CREATE TABLE IF NOT EXISTS rejected_rows (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    source_row INTEGER NOT NULL,
    raw_json TEXT NOT NULL,
    reason_code TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_txn_sender_ts ON transactions (sender_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_txn_receiver_ts ON transactions (receiver_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_txn_ts ON transactions (timestamp);
CREATE INDEX IF NOT EXISTS idx_labels_scenario ON labels (scenario_id);
CREATE INDEX IF NOT EXISTS idx_labels_split ON labels (split);
"""


def connect_db(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def init_m1_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(M1_DDL)
    conn.commit()


def _none_if_nan(val: object) -> object:
    if val is None:
        return None
    if pd.isna(val):  # type: ignore[arg-type]
        return None
    if hasattr(val, "item"):
        return val.item()
    return val


def write_accounts(conn: sqlite3.Connection, accounts_df: pd.DataFrame) -> None:
    cols = ["account_id", "account_type", "business_category", "opened_at", "opening_balance_paise"]
    rows = [
        tuple(_none_if_nan(r[c]) for c in cols)
        for r in accounts_df[cols].to_dict(orient="records")
    ]
    conn.executemany(
        """
        INSERT OR REPLACE INTO accounts
            (account_id, account_type, business_category, opened_at, opening_balance_paise)
        VALUES (?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()


def write_transactions(conn: sqlite3.Connection, txns_df: pd.DataFrame) -> None:
    cols = [
        "txn_id", "sender_id", "receiver_id", "amount_paise",
        "timestamp", "channel", "purpose_code", "status",
    ]
    rows = [
        tuple(_none_if_nan(r[c]) for c in cols)
        for r in txns_df[cols].to_dict(orient="records")
    ]
    conn.executemany(
        """
        INSERT OR REPLACE INTO transactions
            (txn_id, sender_id, receiver_id, amount_paise, timestamp, channel, purpose_code, status)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()


def write_labels(conn: sqlite3.Connection, labels_df: pd.DataFrame) -> None:
    cols = ["txn_id", "scenario_id", "scenario_type", "is_suspicious", "split"]
    rows = [
        tuple(_none_if_nan(r[c]) for c in cols)
        for r in labels_df[cols].to_dict(orient="records")
    ]
    conn.executemany(
        """
        INSERT OR REPLACE INTO labels
            (txn_id, scenario_id, scenario_type, is_suspicious, split)
        VALUES (?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()


def write_account_features(conn: sqlite3.Connection, features_df: pd.DataFrame) -> None:
    cols = [
        "run_id", "account_id", "as_of",
        "txn_count_in_24h", "txn_count_out_24h",
        "amount_in_24h", "amount_out_24h",
        "unique_senders_24h", "unique_receivers_24h",
        "small_txn_ratio_24h", "pass_through_ratio_24h", "balance_left_ratio",
        "merchant_ratio", "bill_ratio", "salary_ratio", "peer_volume_ratio",
        "baseline_daily_count", "baseline_daily_amount",
        "activity_change", "amount_zscore", "dormant_days",
        "night_ratio_7d", "interval_cv_7d", "new_counterparty_ratio",
        "account_age_days", "history_days", "recurring_counterparty_ratio",
        "has_baseline",
    ]
    placeholders = ", ".join(["?"] * len(cols))
    col_list = ", ".join(cols)
    rows = [
        tuple(_none_if_nan(r[c]) for c in cols)
        for r in features_df[cols].to_dict(orient="records")
    ]
    conn.executemany(
        f"INSERT OR REPLACE INTO account_features ({col_list}) VALUES ({placeholders})",
        rows,
    )
    conn.commit()


def write_rejected_rows(conn: sqlite3.Connection, rejected_rows: Iterable[dict]) -> None:
    rows = [
        (r["run_id"], int(r["source_row"]), json.dumps(r["raw"], default=str), r["reason_code"])
        for r in rejected_rows
    ]
    if not rows:
        return
    conn.executemany(
        """
        INSERT INTO rejected_rows (run_id, source_row, raw_json, reason_code)
        VALUES (?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()

"""Chunked CSV transaction ingestion and validation (Section 4.2)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from contracts.schemas import IngestReport
from m1_data.schema import connect_db, init_m1_schema, write_rejected_rows, write_transactions
from m1_data.validate import normalize_timestamp_utc, validate_transaction_row


@dataclass
class IngestResult:
    report: IngestReport
    transactions: pd.DataFrame
    rejected_rows: list[dict[str, Any]]


def ingest(
    csv_path: str | Path,
    *,
    known_accounts: Optional[set[str]] = None,
    config: Optional[dict[str, Any]] = None,
    run_id: Optional[str] = None,
    db_path: Optional[str | Path] = None,
    chunk_size: Optional[int] = None,
) -> IngestResult:
    """Ingest a transaction CSV in chunks, validate every row, and normalize to UTC + paise.

    Only SUCCESS transactions enter balances, features, and graph edges downstream;
    FAILED and REVERSED rows are kept in the accepted transactions table for audit.
    """
    ing_cfg = (config or {}).get("ingestion", {})
    eff_chunk_size = int(chunk_size or ing_cfg.get("chunk_size", 5000))
    valid_channels = {str(c).upper() for c in ing_cfg.get("valid_channels", ["UPI", "IMPS"])}
    valid_statuses = {str(s).upper() for s in ing_cfg.get("valid_statuses", ["SUCCESS", "FAILED", "REVERSED"])}

    max_ts_str = ing_cfg.get("max_allowed_timestamp_utc")
    if max_ts_str:
        max_allowed_utc = normalize_timestamp_utc(max_ts_str)
        if max_allowed_utc is None:
            raise ValueError(f"Invalid max_allowed_timestamp_utc: {max_ts_str}")
    else:
        max_allowed_utc = datetime.now(timezone.utc)

    eff_run_id = run_id or f"RUN_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

    seen_txn_ids: set[str] = set()
    accepted_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    reject_counts: Counter[str] = Counter()
    rows_read = 0

    reader = pd.read_csv(
        csv_path,
        chunksize=eff_chunk_size,
        dtype=str,
        keep_default_na=False,
    )
    for chunk in reader:
        records = chunk.to_dict(orient="records")
        for rec in records:
            rows_read += 1
            cleaned, reason = validate_transaction_row(
                rec,
                seen_txn_ids=seen_txn_ids,
                known_accounts=known_accounts,
                valid_channels=valid_channels,
                valid_statuses=valid_statuses,
                max_allowed_utc=max_allowed_utc,
            )
            if reason is not None:
                reject_counts[reason] += 1
                rejected_rows.append(
                    {
                        "run_id": eff_run_id,
                        "source_row": rows_read,
                        "raw": rec,
                        "reason_code": reason,
                    }
                )
            else:
                accepted_rows.append(cleaned)  # type: ignore[arg-type]

    if accepted_rows:
        txns_df = pd.DataFrame(accepted_rows)
        txns_df = txns_df.sort_values(["timestamp", "txn_id"], kind="mergesort").reset_index(drop=True)
        date_start = str(txns_df["timestamp"].iloc[0])
        date_end = str(txns_df["timestamp"].iloc[-1])
    else:
        txns_df = pd.DataFrame(
            columns=[
                "txn_id", "sender_id", "receiver_id", "amount_paise",
                "timestamp", "channel", "purpose_code", "status",
            ]
        )
        date_start = None
        date_end = None

    report = IngestReport(
        run_id=eff_run_id,
        rows_read=rows_read,
        accepted=len(accepted_rows),
        rejected=len(rejected_rows),
        rejected_by_reason=dict(sorted(reject_counts.items())),
        date_range_start=date_start,
        date_range_end=date_end,
    )

    if db_path is not None:
        conn = connect_db(db_path)
        try:
            init_m1_schema(conn)
            if not txns_df.empty:
                write_transactions(conn, txns_df)
            write_rejected_rows(conn, rejected_rows)
        finally:
            conn.close()

    return IngestResult(report=report, transactions=txns_df, rejected_rows=rejected_rows)


def filter_success_transactions(txns_df: pd.DataFrame) -> pd.DataFrame:
    """Return only SUCCESS transactions for balance, feature, and graph computation."""
    if txns_df.empty:
        return txns_df.copy()
    return txns_df[txns_df["status"] == "SUCCESS"].reset_index(drop=True)

"""Transaction validation and normalization helpers (Section 4.2)."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Optional


REQUIRED_FIELDS = ("txn_id", "sender_id", "receiver_id", "timestamp", "channel", "status")

REASON_MISSING_REQUIRED = "MISSING_REQUIRED_FIELD"
REASON_DUPLICATE_TXN_ID = "DUPLICATE_TXN_ID"
REASON_NON_POSITIVE_AMOUNT = "NON_POSITIVE_AMOUNT"
REASON_UNPARSEABLE_TIMESTAMP = "UNPARSEABLE_TIMESTAMP"
REASON_FUTURE_TIMESTAMP = "FUTURE_TIMESTAMP"
REASON_UNKNOWN_ACCOUNT = "UNKNOWN_ACCOUNT"
REASON_SELF_TRANSFER = "SELF_TRANSFER"
REASON_INVALID_CHANNEL = "INVALID_CHANNEL"
REASON_INVALID_STATUS = "INVALID_STATUS"


def _is_blank(val: Any) -> bool:
    if val is None:
        return True
    s = str(val).strip()
    return s == "" or s.lower() in {"nan", "none", "null"}


def rupees_to_paise(value: Any) -> Optional[int]:
    """Convert rupee amount to integer paise using Decimal ROUND_HALF_UP."""
    if _is_blank(value):
        return None
    try:
        dec = Decimal(str(value).strip().replace(",", ""))
    except (InvalidOperation, ValueError):
        return None
    if not dec.is_finite():
        return None
    paise = (dec * Decimal("100")).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    return int(paise)


def parse_amount_paise(row: dict[str, Any]) -> tuple[bool, Optional[int]]:
    """Parse either `amount_paise` (integer paise) or `amount_rupees`/`amount` (rupees)."""
    if "amount_paise" in row and not _is_blank(row.get("amount_paise")):
        raw = row["amount_paise"]
        try:
            dec = Decimal(str(raw).strip().replace(",", ""))
            if not dec.is_finite() or dec != dec.to_integral_value():
                return True, None
            return True, int(dec)
        except (InvalidOperation, ValueError):
            return True, None
    for key in ("amount_rupees", "amount"):
        if key in row and not _is_blank(row.get(key)):
            return True, rupees_to_paise(row[key])
    return False, None


def normalize_timestamp_utc(value: Any) -> Optional[datetime]:
    """Parse ISO 8601 (or common) timestamp and return timezone-aware UTC datetime."""
    if _is_blank(value):
        return None
    s = str(value).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f", "%d-%m-%Y %H:%M:%S", "%Y/%m/%d %H:%M:%S"):
            try:
                dt = datetime.strptime(s, fmt)
                break
            except ValueError:
                dt = None  # type: ignore[assignment]
        if dt is None:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt


def format_utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_transaction_row(
    row: dict[str, Any],
    *,
    seen_txn_ids: set[str],
    known_accounts: Optional[set[str]],
    valid_channels: set[str],
    valid_statuses: set[str],
    max_allowed_utc: datetime,
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Validate one raw transaction dict.

    Returns `(cleaned_row, None)` on accept, or `(None, reason_code)` on reject.
    """
    # 1. Required fields (plus presence of an amount column)
    for field in REQUIRED_FIELDS:
        if _is_blank(row.get(field)):
            return None, REASON_MISSING_REQUIRED

    has_amount, amount_paise = parse_amount_paise(row)
    if not has_amount:
        return None, REASON_MISSING_REQUIRED

    txn_id = str(row["txn_id"]).strip()
    sender_id = str(row["sender_id"]).strip()
    receiver_id = str(row["receiver_id"]).strip()
    channel = str(row["channel"]).strip().upper()
    status = str(row["status"]).strip().upper()
    purpose_raw = row.get("purpose_code")
    purpose_code = None if _is_blank(purpose_raw) else str(purpose_raw).strip().upper()

    # 2. Duplicate txn_id
    if txn_id in seen_txn_ids:
        return None, REASON_DUPLICATE_TXN_ID

    # 3. Positive amount
    if amount_paise is None or amount_paise <= 0:
        return None, REASON_NON_POSITIVE_AMOUNT

    # 4. Timestamp parseable and not in future
    dt = normalize_timestamp_utc(row["timestamp"])
    if dt is None:
        return None, REASON_UNPARSEABLE_TIMESTAMP
    if dt > max_allowed_utc:
        return None, REASON_FUTURE_TIMESTAMP

    # 5. Channel and status
    if channel not in valid_channels:
        return None, REASON_INVALID_CHANNEL
    if status not in valid_statuses:
        return None, REASON_INVALID_STATUS

    # 6. Self transfer
    if sender_id == receiver_id:
        return None, REASON_SELF_TRANSFER

    # 7. Unknown accounts
    if known_accounts is not None:
        if sender_id not in known_accounts or receiver_id not in known_accounts:
            return None, REASON_UNKNOWN_ACCOUNT

    seen_txn_ids.add(txn_id)
    cleaned = {
        "txn_id": txn_id,
        "sender_id": sender_id,
        "receiver_id": receiver_id,
        "amount_paise": int(amount_paise),
        "timestamp": format_utc_iso(dt),
        "channel": channel,
        "purpose_code": purpose_code,
        "status": status,
    }
    return cleaned, None

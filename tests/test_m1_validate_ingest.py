"""Unit tests for M1 validation & ingestion (Sections 4.2, 4.7).

Compatible with both pytest and stdlib unittest.
"""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from contracts.config import load_config
from m1_data.ingest import filter_success_transactions, ingest
from m1_data.validate import (
    REASON_DUPLICATE_TXN_ID,
    REASON_FUTURE_TIMESTAMP,
    REASON_INVALID_CHANNEL,
    REASON_INVALID_STATUS,
    REASON_MISSING_REQUIRED,
    REASON_NON_POSITIVE_AMOUNT,
    REASON_SELF_TRANSFER,
    REASON_UNKNOWN_ACCOUNT,
    REASON_UNPARSEABLE_TIMESTAMP,
    rupees_to_paise,
)


class TestValidationAndIngestion(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config("config.yaml")
        self.known = {"ACC_000001", "ACC_000002", "ACC_000003"}

    def test_rupees_to_paise_decimal_rounding(self) -> None:
        self.assertEqual(rupees_to_paise("4999"), 499900)
        self.assertEqual(rupees_to_paise("4999.99"), 499999)
        self.assertEqual(rupees_to_paise("10.005"), 1001)  # ROUND_HALF_UP
        self.assertEqual(rupees_to_paise("1,250.50"), 125050)
        self.assertIsNone(rupees_to_paise("not_a_number"))

    def test_every_rejection_reason_and_success_filter(self) -> None:
        rows = [
            # Valid SUCCESS (rupees)
            ["TXN_0000000001", "ACC_000001", "ACC_000002", "100.50", "2026-10-01T10:00:00Z", "UPI", "P2P", "SUCCESS"],
            # Valid FAILED (accepted into table, excluded from balance/features/graph)
            ["TXN_0000000002", "ACC_000001", "ACC_000002", "50.00", "2026-10-01T09:00:00Z", "IMPS", "BILL", "FAILED"],
            # Valid REVERSED
            ["TXN_0000000003", "ACC_000002", "ACC_000003", "25.00", "2026-10-01T09:30:00Z", "UPI", "P2P", "REVERSED"],
            # Missing required field
            ["TXN_0000000004", "", "ACC_000002", "100", "2026-10-01T10:00:00Z", "UPI", "", "SUCCESS"],
            # Duplicate txn_id
            ["TXN_0000000001", "ACC_000001", "ACC_000003", "100", "2026-10-01T10:05:00Z", "UPI", "", "SUCCESS"],
            # Non-positive amount (zero)
            ["TXN_0000000005", "ACC_000001", "ACC_000002", "0", "2026-10-01T10:05:00Z", "UPI", "", "SUCCESS"],
            # Non-positive amount (negative)
            ["TXN_0000000006", "ACC_000001", "ACC_000002", "-12.50", "2026-10-01T10:05:00Z", "UPI", "", "SUCCESS"],
            # Unparseable timestamp
            ["TXN_0000000007", "ACC_000001", "ACC_000002", "10", "not-a-date", "UPI", "", "SUCCESS"],
            # Future timestamp (beyond config max 2027-01-01T00:00:00Z)
            ["TXN_0000000008", "ACC_000001", "ACC_000002", "10", "2028-05-01T00:00:00Z", "UPI", "", "SUCCESS"],
            # Unknown account
            ["TXN_0000000009", "ACC_000001", "ACC_999999", "10", "2026-10-01T10:05:00Z", "UPI", "", "SUCCESS"],
            # Self transfer
            ["TXN_0000000010", "ACC_000001", "ACC_000001", "10", "2026-10-01T10:05:00Z", "UPI", "", "SUCCESS"],
            # Invalid channel
            ["TXN_0000000011", "ACC_000001", "ACC_000002", "10", "2026-10-01T10:05:00Z", "CRYPTO", "", "SUCCESS"],
            # Invalid status
            ["TXN_0000000012", "ACC_000001", "ACC_000002", "10", "2026-10-01T10:05:00Z", "UPI", "", "PENDING"],
        ]
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "txns.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["txn_id", "sender_id", "receiver_id", "amount_rupees", "timestamp", "channel", "purpose_code", "status"])
                w.writerows(rows)

            res = ingest(csv_path, known_accounts=self.known, config=self.config, run_id="RUN_TEST", chunk_size=4)

        self.assertEqual(res.report.rows_read, 13)
        self.assertEqual(res.report.accepted, 3)
        self.assertEqual(res.report.rejected, 10)
        self.assertEqual(res.report.rejected_by_reason[REASON_MISSING_REQUIRED], 1)
        self.assertEqual(res.report.rejected_by_reason[REASON_DUPLICATE_TXN_ID], 1)
        self.assertEqual(res.report.rejected_by_reason[REASON_NON_POSITIVE_AMOUNT], 2)
        self.assertEqual(res.report.rejected_by_reason[REASON_UNPARSEABLE_TIMESTAMP], 1)
        self.assertEqual(res.report.rejected_by_reason[REASON_FUTURE_TIMESTAMP], 1)
        self.assertEqual(res.report.rejected_by_reason[REASON_UNKNOWN_ACCOUNT], 1)
        self.assertEqual(res.report.rejected_by_reason[REASON_SELF_TRANSFER], 1)
        self.assertEqual(res.report.rejected_by_reason[REASON_INVALID_CHANNEL], 1)
        self.assertEqual(res.report.rejected_by_reason[REASON_INVALID_STATUS], 1)

        # Sorted by (timestamp, txn_id)
        self.assertEqual(list(res.transactions["txn_id"]), ["TXN_0000000002", "TXN_0000000003", "TXN_0000000001"])
        # Decimal conversion check
        row1 = res.transactions[res.transactions["txn_id"] == "TXN_0000000001"].iloc[0]
        self.assertEqual(int(row1["amount_paise"]), 10050)
        # SUCCESS filter excludes FAILED and REVERSED
        succ = filter_success_transactions(res.transactions)
        self.assertEqual(list(succ["txn_id"]), ["TXN_0000000001"])


if __name__ == "__main__":
    unittest.main()

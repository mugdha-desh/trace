"""Unit tests for M1 leakage-safe behavioural features (Sections 4.5, 4.7)."""

from __future__ import annotations

import math
import unittest

import pandas as pd

from contracts.config import load_config
from m1_data.features import compute_account_features


class TestBehaviouralFeatures(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config("config.yaml")
        self.accounts = pd.DataFrame([
            {"account_id": "ACC_000001", "account_type": "INDIVIDUAL", "business_category": None, "opened_at": "2026-06-01T00:00:00Z", "opening_balance_paise": 5000000},
            {"account_id": "ACC_000002", "account_type": "INDIVIDUAL", "business_category": None, "opened_at": "2026-06-01T00:00:00Z", "opening_balance_paise": 5000000},
            {"account_id": "ACC_000003", "account_type": "MSME", "business_category": "SHOP", "opened_at": "2026-06-01T00:00:00Z", "opening_balance_paise": 5000000},
            {"account_id": "ACC_000004", "account_type": "INDIVIDUAL", "business_category": None, "opened_at": "2026-09-01T00:00:00Z", "opening_balance_paise": 100000},
        ])
        self.txns = pd.DataFrame([
            # Baseline recurring peer ACC_000002 across 3 distinct IST months (Jul, Aug, Sep 2026)
            {"txn_id": "TXN_1", "sender_id": "ACC_000002", "receiver_id": "ACC_000001", "amount_paise": 100000, "timestamp": "2026-07-15T10:00:00Z", "channel": "UPI", "purpose_code": "P2P", "status": "SUCCESS"},
            {"txn_id": "TXN_2", "sender_id": "ACC_000002", "receiver_id": "ACC_000001", "amount_paise": 200000, "timestamp": "2026-08-15T10:00:00Z", "channel": "UPI", "purpose_code": "SALARY", "status": "SUCCESS"},
            {"txn_id": "TXN_3", "sender_id": "ACC_000002", "receiver_id": "ACC_000001", "amount_paise": 300000, "timestamp": "2026-09-15T10:00:00Z", "channel": "UPI", "purpose_code": "P2P", "status": "SUCCESS"},
            # Recent 24h before as_of = 2026-10-02T12:00:00Z
            # Inbound 4,999 INR (strictly < 5,000) from ACC_000002
            {"txn_id": "TXN_4", "sender_id": "ACC_000002", "receiver_id": "ACC_000001", "amount_paise": 499900, "timestamp": "2026-10-02T01:00:00Z", "channel": "UPI", "purpose_code": "BILL", "status": "SUCCESS"},
            # Outbound 2,000 INR to new peer ACC_000003 (MERCHANT)
            {"txn_id": "TXN_5", "sender_id": "ACC_000001", "receiver_id": "ACC_000003", "amount_paise": 200000, "timestamp": "2026-10-02T02:00:00Z", "channel": "UPI", "purpose_code": "MERCHANT", "status": "SUCCESS"},
            # Exact ₹5,000 outbound (NOT strictly below ₹5,000!)
            {"txn_id": "TXN_6", "sender_id": "ACC_000001", "receiver_id": "ACC_000003", "amount_paise": 500000, "timestamp": "2026-10-02T03:00:00Z", "channel": "IMPS", "purpose_code": "MERCHANT", "status": "SUCCESS"},
            # FAILED transaction in recent window — MUST be ignored!
            {"txn_id": "TXN_7", "sender_id": "ACC_000002", "receiver_id": "ACC_000001", "amount_paise": 99999900, "timestamp": "2026-10-02T04:00:00Z", "channel": "IMPS", "purpose_code": "P2P", "status": "FAILED"},
            # REVERSED transaction in recent window — MUST be ignored!
            {"txn_id": "TXN_8", "sender_id": "ACC_000001", "receiver_id": "ACC_000002", "amount_paise": 88888800, "timestamp": "2026-10-02T05:00:00Z", "channel": "UPI", "purpose_code": "P2P", "status": "REVERSED"},
        ])

    def test_hand_calculated_features(self) -> None:
        as_of = "2026-10-02T12:00:00Z"
        feats = compute_account_features(self.accounts, self.txns, [("ACC_000001", as_of), ("ACC_000004", as_of)], config=self.config, run_id="RUN_F1")
        row = feats[feats["account_id"] == "ACC_000001"].iloc[0]

        self.assertEqual(int(row["txn_count_in_24h"]), 1)
        self.assertEqual(int(row["txn_count_out_24h"]), 2)
        self.assertEqual(int(row["amount_in_24h"]), 499900)
        self.assertEqual(int(row["amount_out_24h"]), 700000)
        self.assertEqual(int(row["unique_senders_24h"]), 1)
        self.assertEqual(int(row["unique_receivers_24h"]), 1)
        # 1 of 3 recent txns strictly < ₹5,000 (TXN_4=499900, TXN_5=200000 -> actually 2 of 3!)
        self.assertAlmostEqual(float(row["small_txn_ratio_24h"]), 2.0 / 3.0, places=6)
        # pass_through_ratio_24h = min(700000, 499900) / max(499900, 1) = 1.0
        self.assertAlmostEqual(float(row["pass_through_ratio_24h"]), 1.0, places=6)
        # merchant_ratio = 700000 / (499900 + 700000)
        self.assertAlmostEqual(float(row["merchant_ratio"]), 700000 / 1199900, places=6)
        self.assertAlmostEqual(float(row["bill_ratio"]), 499900 / 1199900, places=6)
        self.assertAlmostEqual(float(row["salary_ratio"]), 0.0, places=6)
        # Only 2 outbound txns -> interval_cv_7d MUST be NaN
        self.assertTrue(math.isnan(float(row["interval_cv_7d"])))
        # ACC_000002 seen in Jul/Aug/Sep/Oct (>=3 months), ACC_000003 only Oct -> 0.5
        self.assertAlmostEqual(float(row["recurring_counterparty_ratio"]), 0.5, places=6)
        self.assertEqual(int(row["has_baseline"]), 1)

        # Account with no history stays NaN with has_baseline = 0
        no_hist = feats[feats["account_id"] == "ACC_000004"].iloc[0]
        self.assertEqual(int(no_hist["has_baseline"]), 0)
        self.assertTrue(math.isnan(float(no_hist["baseline_daily_count"])))
        self.assertTrue(math.isnan(float(no_hist["amount_zscore"])))
        self.assertTrue(math.isnan(float(no_hist["new_counterparty_ratio"])))

    def test_no_future_leakage(self) -> None:
        as_of = "2026-10-02T12:00:00Z"
        before = compute_account_features(self.accounts, self.txns, [("ACC_000001", as_of)], config=self.config, run_id="RUN_L")

        future_txns = pd.concat([
            self.txns,
            pd.DataFrame([
                {"txn_id": "TXN_FUT_1", "sender_id": "ACC_000002", "receiver_id": "ACC_000001", "amount_paise": 50000000, "timestamp": "2026-10-02T12:00:01Z", "channel": "IMPS", "purpose_code": "P2P", "status": "SUCCESS"},
                {"txn_id": "TXN_FUT_2", "sender_id": "ACC_000001", "receiver_id": "ACC_000003", "amount_paise": 49000000, "timestamp": "2026-10-03T01:00:00Z", "channel": "IMPS", "purpose_code": "P2P", "status": "SUCCESS"},
            ]),
        ], ignore_index=True)

        after = compute_account_features(self.accounts, future_txns, [("ACC_000001", as_of)], config=self.config, run_id="RUN_L")

        for col in before.columns:
            v1, v2 = before.iloc[0][col], after.iloc[0][col]
            if pd.isna(v1) and pd.isna(v2):
                continue
            self.assertEqual(v1, v2, msg=f"Future transaction leaked into feature column {col}: {v1} vs {v2}")


if __name__ == "__main__":
    unittest.main()

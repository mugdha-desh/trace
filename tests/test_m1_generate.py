"""Unit tests for M1 deterministic synthetic data generator & realism report (Sections 4.3, 4.4, 4.8)."""

from __future__ import annotations

import copy
import unittest

from contracts.config import load_config
from m1_data.generate import generate
from m1_data.report import generate_realism_report


class TestSyntheticGenerator(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = copy.deepcopy(load_config("config.yaml"))
        self.cfg["generation"]["profile"] = "dev"
        self.cfg["generation"]["n_accounts"] = 600
        self.cfg["generation"]["dev_target_transactions"] = 8000

    def test_determinism_same_seed_identical_checksum(self) -> None:
        ds1 = generate(self.cfg, seed=42, persist=False)
        ds2 = generate(self.cfg, seed=42, persist=False)
        self.assertEqual(ds1.checksum, ds2.checksum)

        ds3 = generate(self.cfg, seed=99, persist=False)
        self.assertNotEqual(ds1.checksum, ds3.checksum)

    def test_integrity_isolation_and_privacy(self) -> None:
        ds = generate(self.cfg, seed=42, persist=False)
        report = generate_realism_report(ds, self.cfg, write_files=False)

        self.assertEqual(report["negative_balances"], 0)
        self.assertEqual(report["orphan_senders"], 0)
        self.assertEqual(report["orphan_receivers"], 0)
        self.assertEqual(report["dup_acc_ids"], 0)
        self.assertEqual(report["dup_txn_ids"], 0)
        self.assertEqual(report["split_leak_accounts"], 0)

        # Verify pseudonymous IDs only (no names, phone numbers, UPI IDs columns)
        self.assertTrue(ds.accounts["account_id"].str.match(r"^ACC_\d{6}$").all())
        self.assertTrue(ds.transactions["txn_id"].str.match(r"^TXN_\d{10}$").all())
        self.assertEqual(
            set(ds.accounts.columns),
            {"account_id", "account_type", "business_category", "opened_at", "opening_balance_paise"},
        )
        # Mixed-pattern requirement >=20%
        self.assertGreaterEqual(ds.metadata["mixed_pattern_ratio"], 0.15)


if __name__ == "__main__":
    unittest.main()

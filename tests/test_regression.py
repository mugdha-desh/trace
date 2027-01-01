"""Regression tests locking in determinism, split isolation, and future-row invariance."""

from __future__ import annotations

import copy
import unittest

import pandas as pd

from contracts.config import load_config
from m1_data.features import compute_account_features
from m1_data.generate import generate


EXPECTED_FINAL_SEED42_SHA256 = "73287338c659a5b46ae96aac7cdd297ce930cc9ac59059a7be9f95ce9dadf376"


class TestM1RegressionSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = copy.deepcopy(load_config("config.yaml"))
        cls.ds = generate(cls.cfg, seed=42, persist=False)

    def test_seed42_final_sha256_determinism(self) -> None:
        self.assertEqual(
            self.ds.checksum,
            EXPECTED_FINAL_SEED42_SHA256,
            msg="seed=42 final dataset checksum drifted from baseline!",
        )

    def test_zero_cross_split_account_and_scenario_overlap(self) -> None:
        merged = self.ds.transactions.merge(self.ds.labels, on="txn_id", how="inner")
        # 1. Accounts never cross train/validation/test
        acc_splits: dict[str, set[str]] = {}
        for r in merged.itertuples(index=False):
            acc_splits.setdefault(r.sender_id, set()).add(r.split)
            acc_splits.setdefault(r.receiver_id, set()).add(r.split)
        leaked_accs = {a: sp for a, sp in acc_splits.items() if len(sp) > 1}
        self.assertEqual(leaked_accs, {}, msg=f"Cross-split accounts found: {list(leaked_accs.items())[:5]}")

        # 2. Non-background scenarios never cross train/validation/test
        non_bg = merged[merged["scenario_id"] != "SCN_00000"]
        scn_splits = non_bg.groupby("scenario_id")["split"].nunique()
        leaked_scns = scn_splits[scn_splits > 1]
        self.assertTrue(leaked_scns.empty, msg=f"Cross-split scenarios found: {leaked_scns.to_dict()}")

        # 3. COMMISSION_CUT has exact 18/6/6 and demo verification tags are present
        scn_df = pd.DataFrame(self.ds.metadata["scenario_records"])
        cc_counts = scn_df[(scn_df["is_suspicious"] == 1) & (scn_df["capability"] == "COMMISSION_CUT")]["split"].value_counts().to_dict()
        self.assertEqual(cc_counts, {"train": 18, "validation": 6, "test": 6})
        # Balanced DEMO_CYCLE & DEMO_RING coverage exists in train & validation
        cyc_splits = set(scn_df[scn_df["capability"] == "DEMO_CYCLE"]["split"])
        ring_splits = set(scn_df[scn_df["capability"] == "DEMO_RING"]["split"])
        self.assertEqual(cyc_splits, {"train", "validation", "test"})
        self.assertEqual(ring_splits, {"train", "validation", "test"})

    def test_future_row_invariance_on_real_dataset(self) -> None:
        as_of = str(self.ds.metadata["train_end_utc"])
        sample_accs = sorted(self.ds.accounts["account_id"].unique())[:25]
        pairs = [(aid, as_of) for aid in sample_accs]

        full_feats = compute_account_features(
            self.ds.accounts, self.ds.transactions, pairs, config=self.cfg, run_id="RUN_REG"
        )
        # Drop ALL rows strictly after as_of
        past_only_txns = self.ds.transactions[self.ds.transactions["timestamp"] <= as_of].reset_index(drop=True)
        past_feats = compute_account_features(
            self.ds.accounts, past_only_txns, pairs, config=self.cfg, run_id="RUN_REG"
        )

        # Ensure there actually were future rows removed so test is non-vacuous
        self.assertLess(len(past_only_txns), len(self.ds.transactions))

        pd.testing.assert_frame_equal(full_feats, past_feats, check_exact=False, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()

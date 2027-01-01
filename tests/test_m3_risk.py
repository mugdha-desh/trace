"""Unit & contract tests for M3 using a mocked H4 fixture (Sections 6.1-6.3, 6.5-6.7).

Validates the full training -> calibration -> scoring -> disputed amount ->
pred_contribs (TreeSHAP log-odds) -> evaluation contract BEFORE real M2-M3 integration.
"""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from contracts.config import load_config
from contracts.schemas import CaseRecord, EvidenceItem, RiskResult
from m1_data.features import compute_account_features
from m1_data.generate import generate
from m3_risk.dataset import FORBIDDEN_FEATURE_COLS, build_candidate_dataset, verify_no_cross_split_leakage
from m3_risk.evaluate import dump_error_analysis, evaluate_test_split
from m3_risk.explain import detector_evidence_items, explain_case, resolve_candidate_links
from m3_risk.score import compute_disputed_amount, map_severity, score_candidates
from m3_risk.train import load_model_bundle, train_and_calibrate


def _build_mock_h4_from_m1(
    accounts_df: pd.DataFrame,
    txns_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    seed: int = 7,
    *,
    noisy_overlap: bool = False,
):
    """Create a realistic mocked H4 fixture (candidates, edges, graph_features, detections)
    from M1 scenario groups, strictly preserving split boundaries.
    Includes 1 intentional mixed candidate to verify mixed-row exclusion.
    When `noisy_overlap=True`, graph signals strongly overlap between classes to stress-test
    calibration (Brier score, log-loss), threshold tuning, and FP/FN handling.
    """
    rng = np.random.default_rng(seed)
    merged = txns_df.merge(labels_df, on="txn_id", how="inner")

    cand_rows = []
    edge_rows = []
    gf_rows = []
    det_rows = []
    account_as_of_pairs = set()

    # Use non-background scenarios as mocked candidates
    scn_groups = merged[merged["scenario_id"] != "SCN_00000"].groupby("scenario_id", sort=True)
    cidx = 0
    for sid, grp in scn_groups:
        cidx += 1
        cid = f"CAND_{cidx:06d}"
        grp = grp.sort_values("timestamp")
        w_start = str(grp["timestamp"].iloc[0])
        w_end = str(grp["timestamp"].iloc[-1])
        is_susp = int(grp["is_suspicious"].max())
        stype = str(grp["scenario_type"].iloc[0])

        cand_rows.append(
            {
                "run_id": "RUN_MOCK_H4",
                "candidate_id": cid,
                "window_start": w_start,
                "window_end": w_end,
                "seed_detectors": ["MOCK_D1"],
                "truncated": False,
            }
        )

        # First txn is SOURCE, remaining are RELAY/MERGE
        for i, r in enumerate(grp.itertuples(index=False)):
            role = "SOURCE" if i == 0 else ("MERGE" if i == len(grp) - 1 else "RELAY")
            edge_rows.append(
                {
                    "run_id": "RUN_MOCK_H4",
                    "candidate_id": cid,
                    "txn_id": r.txn_id,
                    "role": role,
                    "hop_index": min(i, 5),
                }
            )
            account_as_of_pairs.add((r.sender_id, w_end))
            account_as_of_pairs.add((r.receiver_id, w_end))

        # Noisy overlapping mock graph features so XGBoost trains realistically
        n_edges = len(grp)
        n_nodes = len(set(grp["sender_id"]).union(set(grp["receiver_id"])))
        if noisy_overlap:
            # Heavily overlapping distributions so precision < 1.0 or FPR > 0 is exercised
            split_b = int(np.clip(rng.normal(3.4 if is_susp else 3.0, 1.5), 1, 8))
            merge_rec = float(np.clip(rng.normal(0.75 if is_susp else 0.70, 0.22), 0.1, 1.0))
            med_gap = float(max(30.0, rng.normal(3800 if is_susp else 4800, 3200)))
            min_gap = float(max(10.0, rng.normal(900 if is_susp else 1200, 900)))
            flag_hit = 0.55
            flag_fp = 0.25
        else:
            split_b = int(rng.integers(1, 6) + (1 if is_susp and rng.random() < 0.6 else 0))
            merge_rec = float(np.clip(rng.normal(0.82 if is_susp else 0.68, 0.16), 0.1, 1.0))
            med_gap = float(max(30.0, rng.normal(1800 if is_susp else 7200, 1500)))
            min_gap = float(max(10.0, rng.normal(300 if is_susp else 1800, 400)))
            flag_hit = 0.85
            flag_fp = 0.0

        def _f(match: bool) -> int:
            if match:
                return int(rng.random() < flag_hit)
            return int(rng.random() < flag_fp)

        gf_rows.append(
            {
                "run_id": "RUN_MOCK_H4",
                "candidate_id": cid,
                "node_count": n_nodes,
                "edge_count": n_edges,
                "max_fan_in": int(max(1, n_edges // 2 + int(rng.integers(-1, 3)))),
                "max_fan_out": int(max(1, n_edges // 2 + int(rng.integers(-1, 3)))),
                "max_depth": int(rng.integers(2, 6)),
                "split_branches": split_b,
                "merge_recovery_ratio": merge_rec,
                "mean_retention": float(np.clip(rng.normal(0.035 if is_susp else 0.045, 0.025), 0.0, 0.2)),
                "retention_std": float(np.clip(rng.normal(0.015, 0.01), 0.0, 0.1)),
                "median_hop_gap_s": med_gap,
                "min_hop_gap_s": min_gap,
                "cycle_count": int(1 if "CYCLE" in stype or "LOOP" in stype else 0),
                "community_size": int(n_nodes + int(rng.integers(0, 6))),
                "internal_flow_ratio": float(np.clip(rng.normal(0.62 if is_susp else 0.48, 0.18), 0.0, 1.0)),
                "total_source_amount_paise": int(grp["amount_paise"].iloc[0]),
                "flag_d1": _f("SMALL_VALUE" in stype),
                "flag_d2": _f("SPLIT_MERGE" in stype),
                "flag_d3": _f("COMMISSION" in stype or "PEEL" in stype),
                "flag_d4_fast": int(1 if ("CHAINS" in stype and rng.random() < 0.5) else (1 if noisy_overlap and rng.random() < 0.1 else 0)),
                "flag_d4_slow": int(1 if ("CHAINS" in stype and rng.random() < 0.5) else (1 if noisy_overlap and rng.random() < 0.1 else 0)),
                "flag_d5": _f("SLEEPER" in stype),
                "flag_d6": _f("TEST_TRANSFER" in stype),
                "flag_d6_weak": 0,
                "flag_d7": _f("LATE_NIGHT" in stype),
                "flag_cycle": _f("LOOP" in stype or "CYCLE" in stype),
            }
        )
        det_rows.append(
            {
                "run_id": "RUN_MOCK_H4",
                "detection_id": f"DET_{cidx:06d}",
                "candidate_id": cid,
                "detector": "MOCK_DET",
                "account_ids": sorted(set(grp["sender_id"]).union(set(grp["receiver_id"]))),
                "txn_ids": list(grp["txn_id"]),
                "metrics": {"mock": True},
            }
        )

    # Inject 1 explicit mixed candidate (1 susp + 3 legit txns in train) to verify exclusion
    tr_susp_tx = merged[(merged["split"] == "train") & (merged["is_suspicious"] == 1)]["txn_id"].iloc[0]
    tr_bg_txs = list(merged[(merged["split"] == "train") & (merged["scenario_id"] == "SCN_00000")]["txn_id"].iloc[:3])
    mixed_cid = "CAND_MIXED_01"
    w_end_mix = str(merged[merged["txn_id"] == tr_susp_tx]["timestamp"].iloc[0])
    cand_rows.append(
        {"run_id": "RUN_MOCK_H4", "candidate_id": mixed_cid, "window_start": w_end_mix, "window_end": w_end_mix, "seed_detectors": ["MOCK"], "truncated": False}
    )
    for i, tid in enumerate([tr_susp_tx, *tr_bg_txs]):
        edge_rows.append({"run_id": "RUN_MOCK_H4", "candidate_id": mixed_cid, "txn_id": tid, "role": "SOURCE" if i == 0 else "RELAY", "hop_index": i})
    gf_rows.append({**gf_rows[0], "candidate_id": mixed_cid})

    return (
        pd.DataFrame(cand_rows),
        pd.DataFrame(edge_rows),
        pd.DataFrame(gf_rows),
        pd.DataFrame(det_rows),
        sorted(account_as_of_pairs),
    )


class TestM3RiskPipelineWithMockH4(unittest.TestCase):
    def test_disputed_amount_counted_once_and_fallback(self) -> None:
        txns = pd.DataFrame([
            {"txn_id": "T1", "sender_id": "A", "receiver_id": "B", "amount_paise": 500000, "timestamp": "2026-10-01T00:00:00Z", "channel": "UPI", "purpose_code": None, "status": "SUCCESS"},
            {"txn_id": "T2", "sender_id": "B", "receiver_id": "C", "amount_paise": 490000, "timestamp": "2026-10-01T00:10:00Z", "channel": "UPI", "purpose_code": None, "status": "SUCCESS"},
            {"txn_id": "T3", "sender_id": "C", "receiver_id": "D", "amount_paise": 480000, "timestamp": "2026-10-01T00:20:00Z", "channel": "UPI", "purpose_code": None, "status": "SUCCESS"},
        ])
        edges_with_source = pd.DataFrame([
            {"candidate_id": "C1", "txn_id": "T1", "role": "SOURCE", "hop_index": 0},
            {"candidate_id": "C1", "txn_id": "T2", "role": "RELAY", "hop_index": 1},
            {"candidate_id": "C1", "txn_id": "T3", "role": "MERGE", "hop_index": 2},
        ])
        amt, basis, tids = compute_disputed_amount(edges_with_source, txns)
        self.assertEqual(amt, 500000)  # NOT 500000+490000+480000!
        self.assertEqual(basis, "SOURCE_TRANSACTIONS_ONCE")
        self.assertEqual(tids, ["T1"])

        edges_no_source = pd.DataFrame([
            {"candidate_id": "C2", "txn_id": "T2", "role": "RELAY", "hop_index": 0},
            {"candidate_id": "C2", "txn_id": "T3", "role": "CONTEXT", "hop_index": 1},
        ])
        amt2, basis2, tids2 = compute_disputed_amount(edges_no_source, txns)
        self.assertEqual(amt2, 490000)
        self.assertEqual(basis2, "FLAGGED_INBOUND_FALLBACK")
        self.assertEqual(tids2, ["T2"])

    def test_cross_split_leakage_assertion_triggers(self) -> None:
        bad_edges = pd.DataFrame([
            {"candidate_id": "C1", "txn_id": "TX_SHARED"},
            {"candidate_id": "C2", "txn_id": "TX_SHARED"},
        ])
        with self.assertRaises(AssertionError):
            verify_no_cross_split_leakage(bad_edges, {"C1": "train", "C2": "test"})

    def test_end_to_end_m3_mock_h4_and_pred_contribs_contract(self) -> None:
        cfg = copy.deepcopy(load_config("config.yaml"))
        cfg["generation"]["profile"] = "dev"
        cfg["generation"]["n_accounts"] = 900
        cfg["generation"]["dev_target_transactions"] = 12000

        ds = generate(cfg, seed=42, persist=False)
        cands, cedges, gfeats, dets, pairs = _build_mock_h4_from_m1(ds.accounts, ds.transactions, ds.labels)
        acc_feats = compute_account_features(ds.accounts, ds.transactions, pairs, config=cfg, run_id="RUN_MOCK_H4")

        m3_ds = build_candidate_dataset(
            cands, cedges, gfeats, acc_feats, ds.transactions,
            labels_df=ds.labels, config=cfg, exclude_mixed_for_training=True, assert_no_leakage=True,
        )
        # Mixed candidate MUST have been excluded
        self.assertEqual(m3_ds.excluded_mixed_count, 1)
        # No forbidden columns leaked into model features
        self.assertFalse(set(m3_ds.feature_columns) & FORBIDDEN_FEATURE_COLS)
        self.assertTrue({"train", "validation", "test"}.issubset(set(m3_ds.split_counts.keys())))

        with tempfile.TemporaryDirectory() as td:
            cfg["paths"]["model_dir"] = td
            cfg["paths"]["eval_metrics_json"] = str(Path(td) / "eval_metrics.json")
            cfg["paths"]["eval_report_md"] = str(Path(td) / "eval_report.md")

            bundle = train_and_calibrate(m3_ds, cfg, data_seed=42, save=True)
            self.assertIsNotNone(bundle.artefact_dir)

            # Verify save/reload roundtrip
            reloaded = load_model_bundle(bundle.artefact_dir)  # type: ignore[arg-type]
            self.assertEqual(reloaded.feature_columns, bundle.feature_columns)
            self.assertAlmostEqual(reloaded.threshold, bundle.threshold, places=8)
            self.assertEqual(reloaded.cfg_hash, bundle.cfg_hash)

            # Score untouched test split
            test_df = m3_ds.df[m3_ds.df["split"] == "test"].reset_index(drop=True)
            risk_results, cases, raw_margins = score_candidates(
                reloaded, test_df, cedges, ds.transactions, config=cfg, run_id="RUN_MOCK_H4"
            )
            self.assertEqual(len(risk_results), len(test_df))
            self.assertTrue(all(isinstance(r, RiskResult) for r in risk_results))
            self.assertTrue(all(isinstance(c, CaseRecord) for c in cases))
            self.assertTrue(all(0 <= r.risk_score <= 100 for r in risk_results))
            self.assertEqual(map_severity(39, cfg), "LOW")
            self.assertEqual(map_severity(40, cfg), "MEDIUM")
            self.assertEqual(map_severity(70, cfg), "HIGH")
            self.assertEqual(map_severity(90, cfg), "CRITICAL")

            # Verify pred_contribs (TreeSHAP log-odds) contract, non-empty links, safe NaN formatting & additive identity!
            first_row = test_df.iloc[0]
            cid = str(first_row["candidate_id"])
            ctxs, caccs = resolve_candidate_links(cid, cedges, ds.transactions)
            self.assertTrue(len(ctxs) > 0 and len(caccs) > 0)
            items, bias, contrib_sum = explain_case(
                reloaded, first_row, case_id="CASE_000001", txn_ids=ctxs, account_ids=caccs,
                top_k=5, require_non_empty_links=True,
            )
            self.assertEqual(len(items), 5)
            self.assertTrue(all(isinstance(it, EvidenceItem) for it in items))
            self.assertTrue(all(it.source == "MODEL" and it.contribution is not None for it in items))
            self.assertTrue(all(len(it.txn_ids) > 0 and len(it.account_ids) > 0 for it in items))
            # Safe NaN formatting: never print literal 'nan' or 'inf' inside plain-language text
            self.assertTrue(all(" nan " not in it.detail.lower() and " inf " not in it.detail.lower() for it in items))
            # Additive TreeSHAP log-odds identity: sum(contribs) + bias == raw_margin
            self.assertAlmostEqual(contrib_sum, float(raw_margins[0]), places=4)

            det_items = detector_evidence_items("CASE_000001", dets, cid)
            self.assertTrue(all(it.source == "DETECTOR" for it in det_items))

            # Evaluation report on untouched test split (includes Brier score & log-loss)
            test_injected = {
                s["scenario_id"]: s["capability"]
                for s in ds.metadata["scenario_records"]
                if s["is_suspicious"] == 1 and s["split"] == "test"
            }
            metrics = evaluate_test_split(
                test_df, risk_results, all_injected_suspicious_scenarios=test_injected,
                config=cfg, write_files=True, mode_label="MOCK_H4_CONTRACT_TEST",
            )
            self.assertEqual(metrics["mode"], "MOCK_H4_CONTRACT_TEST")
            self.assertIn("brier_score", metrics)
            self.assertIn("log_loss", metrics)
            self.assertIn("rules_only_baseline", metrics)
            self.assertIn("pattern_coverage", metrics)
            self.assertTrue((Path(td) / "eval_metrics.json").exists())
            self.assertTrue((Path(td) / "eval_report.md").exists())

            # Error-analysis dump check
            err = dump_error_analysis(
                reloaded, test_df, risk_results, cedges, ds.transactions,
                output_json=Path(td) / "err.json", output_md=Path(td) / "err.md",
                mode_label="MOCK_H4_CONTRACT_TEST",
            )
            self.assertIn("false_negatives", err)
            self.assertTrue((Path(td) / "err.json").exists())
            self.assertTrue((Path(td) / "err.md").exists())

    def test_noisy_overlapping_mock_h4_calibration_stress(self) -> None:
        """Stress-test M3 calibration (Brier, log-loss), explain links, and NaN formatting
        under heavy class overlap so 1.00 precision / 0.00 FPR cannot mask bugs.
        """
        cfg = copy.deepcopy(load_config("config.yaml"))
        cfg["generation"]["profile"] = "dev"
        cfg["generation"]["n_accounts"] = 900
        cfg["generation"]["dev_target_transactions"] = 12000

        ds = generate(cfg, seed=42, persist=False)
        cands, cedges, gfeats, _, pairs = _build_mock_h4_from_m1(
            ds.accounts, ds.transactions, ds.labels, seed=123, noisy_overlap=True
        )
        acc_feats = compute_account_features(ds.accounts, ds.transactions, pairs, config=cfg, run_id="RUN_NOISY_H4")
        m3_ds = build_candidate_dataset(
            cands, cedges, gfeats, acc_feats, ds.transactions,
            labels_df=ds.labels, config=cfg, exclude_mixed_for_training=True, assert_no_leakage=True,
        )
        bundle = train_and_calibrate(m3_ds, cfg, data_seed=42, save=False)
        self.assertTrue(0.0 <= bundle.val_brier_score <= 1.0)
        self.assertTrue(bundle.val_log_loss >= 0.0)

        test_df = m3_ds.df[m3_ds.df["split"] == "test"].reset_index(drop=True)
        risk_results, _, _ = score_candidates(bundle, test_df, cedges, ds.transactions, config=cfg, run_id="RUN_NOISY_H4")
        test_injected = {
            s["scenario_id"]: s["capability"]
            for s in ds.metadata["scenario_records"]
            if s["is_suspicious"] == 1 and s["split"] == "test"
        }
        metrics = evaluate_test_split(
            test_df, risk_results, all_injected_suspicious_scenarios=test_injected,
            config=cfg, write_files=False, mode_label="MOCK_H4_NOISY_STRESS_TEST",
        )
        self.assertTrue(0.0 < metrics["brier_score"] < 1.0)
        self.assertTrue(metrics["log_loss"] > 0.0)
        # Verify empty links are rejected when require_non_empty_links=True
        with self.assertRaises(ValueError):
            explain_case(
                bundle, test_df.iloc[0], case_id="CASE_BAD",
                txn_ids=[], account_ids=[], require_non_empty_links=True,
            )


if __name__ == "__main__":
    unittest.main()

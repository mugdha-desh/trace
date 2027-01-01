"""M3 Untouched test-set evaluation report & rules-only baseline (Section 6.7)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, log_loss

from contracts.schemas import RiskResult
from m3_risk.explain import explain_case, resolve_candidate_links
from m3_risk.train import TrainedModelBundle


def evaluate_test_split(
    test_features_df: pd.DataFrame,
    risk_results: list[RiskResult],
    *,
    all_injected_suspicious_scenarios: dict[str, str],  # scenario_id -> capability (in test split!)
    config: Optional[dict[str, Any]] = None,
    write_files: bool = True,
    mode_label: str = "MOCK_H4_CONTRACT_TEST",
) -> dict[str, Any]:
    """Compute Section 6.7 metrics on the untouched test split + rules-only baseline."""
    res_map = {r.candidate_id: r for r in risk_results}

    y_true: list[int] = []
    y_pred: list[int] = []
    y_prob: list[float] = []
    rule_pred: list[int] = []

    detected_scenarios: set[str] = set()
    hard_neg_total: dict[str, int] = {}
    hard_neg_fp: dict[str, int] = {}

    for row in test_features_df.itertuples(index=False):
        cid = str(row.candidate_id)
        if cid not in res_map:
            continue
        rr = res_map[cid]
        yt = int(row.label)
        if yt not in (0, 1):
            continue
        yp = 1 if rr.classification == "SUSPICIOUS" else 0
        y_true.append(yt)
        y_pred.append(yp)
        y_prob.append(rr.calibrated_probability)

        # Simple rules-only baseline: flag if 2+ detector flags fired
        flag_sum = sum(
            int(getattr(row, col, 0) or 0)
            for col in (
                "g_flag_d1", "g_flag_d2", "g_flag_d3", "g_flag_d4_fast",
                "g_flag_d4_slow", "g_flag_d5", "g_flag_d6", "g_flag_d7", "g_flag_cycle",
            )
            if hasattr(row, col)
        )
        rule_pred.append(1 if flag_sum >= 2 else 0)

        scn_ids = list(getattr(row, "scenario_ids", []))
        if yp == 1:
            for sid in scn_ids:
                if sid in all_injected_suspicious_scenarios:
                    detected_scenarios.add(sid)

        if yt == 0:
            stype = str(getattr(row, "scenario_type", "UNKNOWN"))
            hard_neg_total[stype] = hard_neg_total.get(stype, 0) + 1
            if yp == 1:
                hard_neg_fp[stype] = hard_neg_fp.get(stype, 0) + 1

    yt_arr = np.array(y_true, dtype=int)
    yp_arr = np.array(y_pred, dtype=int)
    pr_arr = np.array(y_prob, dtype=float)
    rp_arr = np.array(rule_pred, dtype=int)

    tp = int(((yt_arr == 1) & (yp_arr == 1)).sum())
    fp = int(((yt_arr == 0) & (yp_arr == 1)).sum())
    tn = int(((yt_arr == 0) & (yp_arr == 0)).sum())
    fn = int(((yt_arr == 1) & (yp_arr == 0)).sum())

    precision = float(tp / (tp + fp)) if (tp + fp) else 0.0
    recall_model = float(tp / (tp + fn)) if (tp + fn) else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) else 0.0
    pr_auc = float(average_precision_score(yt_arr, pr_arr)) if len(np.unique(yt_arr)) > 1 else 0.0
    pr_clip = np.clip(pr_arr, 1e-6, 1.0 - 1e-6)
    brier = float(brier_score_loss(yt_arr, pr_arr)) if yt_arr.size else 0.0
    logloss = float(log_loss(yt_arr, pr_clip, labels=[0, 1])) if yt_arr.size else 0.0

    # End-to-end recall across ALL injected suspicious scenarios (including those missed by M2)
    n_inj = len(all_injected_suspicious_scenarios)
    recall_e2e = float(len(detected_scenarios) / n_inj) if n_inj else 0.0

    # Pattern coverage per capability
    cap_injected: dict[str, int] = {}
    cap_detected: dict[str, int] = {}
    for sid, cap in all_injected_suspicious_scenarios.items():
        cap_injected[cap] = cap_injected.get(cap, 0) + 1
        if sid in detected_scenarios:
            cap_detected[cap] = cap_detected.get(cap, 0) + 1
    pattern_coverage = {
        cap: {
            "detected": cap_detected.get(cap, 0),
            "injected": cnt,
            "ratio": round(cap_detected.get(cap, 0) / cnt, 4),
        }
        for cap, cnt in sorted(cap_injected.items())
    }

    # Rules-only baseline metrics
    r_tp = int(((yt_arr == 1) & (rp_arr == 1)).sum())
    r_fp = int(((yt_arr == 0) & (rp_arr == 1)).sum())
    r_tn = int(((yt_arr == 0) & (rp_arr == 0)).sum())
    r_fn = int(((yt_arr == 1) & (rp_arr == 0)).sum())
    rules_baseline = {
        "precision": round(float(r_tp / (r_tp + r_fp)) if (r_tp + r_fp) else 0.0, 4),
        "recall_model": round(float(r_tp / (r_tp + r_fn)) if (r_tp + r_fn) else 0.0, 4),
        "fpr": round(float(r_fp / (r_fp + r_tn)) if (r_fp + r_tn) else 0.0, 4),
    }

    hn_fpr = {
        k: {
            "fp": hard_neg_fp.get(k, 0),
            "total": tot,
            "fpr": round(hard_neg_fp.get(k, 0) / tot, 4),
        }
        for k, tot in sorted(hard_neg_total.items())
    }

    cm = confusion_matrix(yt_arr, yp_arr, labels=[0, 1]).tolist() if yt_arr.size else [[0, 0], [0, 0]]

    metrics = {
        "mode": mode_label,
        "test_candidates": int(len(yt_arr)),
        "precision": round(precision, 4),
        "recall_model": round(recall_model, 4),
        "recall_end_to_end": round(recall_e2e, 4),
        "false_positive_rate": round(fpr, 4),
        "pr_auc": round(pr_auc, 4),
        "brier_score": round(brier, 4),
        "log_loss": round(logloss, 4),
        "confusion_matrix": {"labels": [0, 1], "matrix": cm},
        "rules_only_baseline": rules_baseline,
        "hard_negative_fpr": hn_fpr,
        "pattern_coverage": pattern_coverage,
    }

    if write_files:
        paths = (config or {}).get("paths", {})
        jpath = Path(paths.get("eval_metrics_json", "data/eval_metrics.json"))
        mpath = Path(paths.get("eval_report_md", "data/eval_report.md"))
        jpath.parent.mkdir(parents=True, exist_ok=True)
        jpath.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        lines = [
            f"# TRACE M3 Evaluation Report ({mode_label})",
            "",
            "> **Note:** When `mode` is `MOCK_H4_CONTRACT_TEST`, these numbers validate the M3 pipeline",
            "> contract against mocked M2 outputs and are **not** real detection performance claims (Section 6.7).",
            "",
            "## Summary Metrics (Untouched Test Split)",
            "",
            "| Metric | XGBoost (Calibrated) | Rules-Only Baseline |",
            "|---|---|---|",
            f"| Precision | {metrics['precision']:.4f} | {rules_baseline['precision']:.4f} |",
            f"| Recall (model) | {metrics['recall_model']:.4f} | {rules_baseline['recall_model']:.4f} |",
            f"| Recall (end-to-end) | {metrics['recall_end_to_end']:.4f} | — |",
            f"| False-Positive Rate | {metrics['false_positive_rate']:.4f} | {rules_baseline['fpr']:.4f} |",
            f"| PR-AUC | {metrics['pr_auc']:.4f} | — |",
            f"| Brier Score (lower is better) | {metrics['brier_score']:.4f} | — |",
            f"| Log-Loss (lower is better) | {metrics['log_loss']:.4f} | — |",
            "",
            "## Confusion Matrix (`[[TN, FP], [FN, TP]]`)",
            f"`{cm}`",
            "",
            "## Pattern Coverage (Capabilities 1–7)",
            "",
            "| Capability | Detected | Injected | Coverage |",
            "|---|---|---|---|",
        ]
        for cap, d in pattern_coverage.items():
            lines.append(f"| `{cap}` | {d['detected']} | {d['injected']} | {d['ratio']*100:.1f}% |")
        lines.extend(["", "## Hard-Negative False-Positive Rate", "", "| Look-alike Type | FP | Total | FPR |", "|---|---|---|---|"])
        for hn, d in hn_fpr.items():
            lines.append(f"| `{hn}` | {d['fp']} | {d['total']} | {d['fpr']*100:.1f}% |")
        mpath.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return metrics


def dump_error_analysis(
    bundle: TrainedModelBundle,
    eval_features_df: pd.DataFrame,
    risk_results: list[RiskResult],
    candidate_edges_df: pd.DataFrame,
    transactions_df: pd.DataFrame,
    *,
    output_json: Optional[str | Path] = None,
    output_md: Optional[str | Path] = None,
    mode_label: str = "MOCK_H4_CONTRACT_TEST",
    top_k: int = 5,
) -> dict[str, Any]:
    """Dump local error analysis for all false negatives (and false positives),
    showing calibrated probability vs threshold and top-k pred_contribs.
    """
    res_map = {r.candidate_id: r for r in risk_results}
    false_negatives: list[dict[str, Any]] = []
    false_positives: list[dict[str, Any]] = []

    for idx in range(len(eval_features_df)):
        row = eval_features_df.iloc[idx]
        cid = str(row["candidate_id"])
        rr = res_map.get(cid)
        if rr is None:
            continue
        yt = int(row["label"])
        yp = 1 if rr.classification == "SUSPICIOUS" else 0
        if yt == yp or yt not in (0, 1):
            continue

        tids, accs = resolve_candidate_links(cid, candidate_edges_df, transactions_df)
        items, bias, contrib_sum = explain_case(
            bundle,
            row,
            case_id=f"ERR_{cid}",
            txn_ids=tids,
            account_ids=accs,
            top_k=top_k,
        )
        entry = {
            "candidate_id": cid,
            "error_type": "FN" if yt == 1 else "FP",
            "scenario_type": str(row.get("scenario_type", "UNKNOWN")),
            "scenario_ids": list(row.get("scenario_ids", [])),
            "calibrated_probability": round(rr.calibrated_probability, 4),
            "threshold": round(bundle.threshold, 4),
            "gap_to_threshold": round(rr.calibrated_probability - bundle.threshold, 4),
            "raw_margin": round(rr.raw_margin, 4),
            "risk_score": rr.risk_score,
            "bias_log_odds": round(bias, 4),
            "contrib_sum_log_odds": round(contrib_sum, 4),
            "txn_count": len(tids),
            "account_count": len(accs),
            "top_contribs": [
                {
                    "stance": it.stance,
                    "title": it.title,
                    "detail": it.detail,
                    "contribution": round(float(it.contribution or 0.0), 4),
                    "feature_value": it.feature_value,
                }
                for it in items
            ],
        }
        if yt == 1:
            false_negatives.append(entry)
        else:
            false_positives.append(entry)

    payload = {
        "mode": mode_label,
        "threshold": round(bundle.threshold, 4),
        "false_negative_count": len(false_negatives),
        "false_positive_count": len(false_positives),
        "false_negatives": false_negatives,
        "false_positives": false_positives,
    }

    if output_json is not None:
        pj = Path(output_json)
        pj.parent.mkdir(parents=True, exist_ok=True)
        pj.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if output_md is not None:
        pm = Path(output_md)
        pm.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"# M3 Error Analysis ({mode_label})",
            "",
            "> **Non-claim diagnostic output** when run on mocked H4 fixtures.",
            "",
            f"- **Validation-tuned threshold:** `{bundle.threshold:.4f}`",
            f"- **False negatives:** `{len(false_negatives)}`",
            f"- **False positives:** `{len(false_positives)}`",
            "",
        ]
        for section_title, bucket in (("False Negatives", false_negatives), ("False Positives", false_positives)):
            lines.append(f"## {section_title}")
            lines.append("")
            if not bucket:
                lines.append("*(none)*")
                lines.append("")
                continue
            for e in bucket:
                lines.extend([
                    f"### `{e['candidate_id']}` — `{e['scenario_type']}`",
                    f"- Probability: `{e['calibrated_probability']:.4f}` vs Threshold: `{e['threshold']:.4f}` "
                    f"(gap: `{e['gap_to_threshold']:+.4f}`, risk_score: `{e['risk_score']}`, raw_margin: `{e['raw_margin']:.4f}`)",
                    f"- Linked evidence: `{e['txn_count']}` txns, `{e['account_count']}` accounts",
                    "- Top `pred_contribs` (log-odds):",
                ])
                for c in e["top_contribs"]:
                    lines.append(f"  - `[{c['stance']}]` **{c['title']}**: {c['detail']}")
                lines.append("")
        pm.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return payload

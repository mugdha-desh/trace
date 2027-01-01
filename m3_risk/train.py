"""M3 XGBoost training, Platt calibration on validation margins, and versioned artefact saving (Section 6.2)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, log_loss, roc_curve

from contracts.config import config_hash
from m3_risk.dataset import CandidateDataset


@dataclass
class TrainedModelBundle:
    model: xgb.XGBClassifier
    calibrator: LogisticRegression
    feature_columns: list[str]
    threshold: float
    model_version: str
    cfg_hash: str
    data_seed: int
    best_params: dict[str, Any]
    val_pr_auc: float
    val_brier_score: float = 0.0
    val_log_loss: float = 0.0
    artefact_dir: Optional[Path] = None


def _select_threshold_on_val(
    y_val: np.ndarray,
    probs_val: np.ndarray,
    *,
    target_max_fpr: float = 0.10,
) -> float:
    """Choose review threshold on validation data balancing recall against FPR."""
    if len(np.unique(y_val)) < 2:
        return 0.50

    fpr, tpr, thresholds = roc_curve(y_val, probs_val)
    # Candidate thresholds meeting target_max_fpr with highest recall
    feasible = np.where((fpr <= target_max_fpr) & np.isfinite(thresholds))[0]
    if feasible.size > 0:
        best_idx = feasible[np.argmax(tpr[feasible])]
        thr = float(thresholds[best_idx])
        return float(np.clip(thr, 0.05, 0.95))

    # Fallback: maximize F1 across grid
    grid = np.linspace(0.05, 0.95, 91)
    best_f1 = -1.0
    best_thr = 0.50
    for g in grid:
        score = f1_score(y_val, (probs_val >= g).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thr = float(g)
    return best_thr


def train_and_calibrate(
    dataset: CandidateDataset,
    config: dict[str, Any],
    *,
    data_seed: Optional[int] = None,
    save: bool = True,
) -> TrainedModelBundle:
    """Train XGBoost on train split, tune & calibrate on validation split ONLY.

    Test split is NEVER touched here.
    """
    mcfg = config.get("model", {})
    seed = int(mcfg.get("random_state", 42))
    eff_data_seed = int(config.get("project", {}).get("seed", 42) if data_seed is None else data_seed)
    base_params = dict(mcfg.get("xgb_params", {}))
    version = str(mcfg.get("version", "xgb_v1.0.0"))
    grid_cfg = mcfg.get("tuning_grid", {})
    target_max_fpr = float(mcfg.get("threshold_selection", {}).get("target_max_fpr", 0.10))

    df = dataset.df
    feat_cols = list(dataset.feature_columns)

    train_df = df[(df["split"] == "train") & (df["label"].isin([0, 1]))]
    val_df = df[(df["split"] == "validation") & (df["label"].isin([0, 1]))]
    if train_df.empty or val_df.empty:
        raise ValueError(f"Need non-empty train ({len(train_df)}) and validation ({len(val_df)}) splits")

    X_train = train_df[feat_cols].to_numpy(dtype=np.float32)
    y_train = train_df["label"].to_numpy(dtype=int)
    X_val = val_df[feat_cols].to_numpy(dtype=np.float32)
    y_val = val_df["label"].to_numpy(dtype=int)

    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"Training split must contain both classes (pos={n_pos}, neg={n_neg})")
    # scale_pos_weight computed strictly from training split ONLY
    scale_pos_weight = float(n_neg / n_pos)

    # Small hyperparameter grid tuned on validation PR-AUC
    max_depths = grid_cfg.get("max_depth", [base_params.get("max_depth", 4)])
    lrs = grid_cfg.get("learning_rate", [base_params.get("learning_rate", 0.05)])
    min_cws = grid_cfg.get("min_child_weight", [1])

    best_ap = -1.0
    best_model: Optional[xgb.XGBClassifier] = None
    best_params: dict[str, Any] = {}

    for md, lr, mcw in product(max_depths, lrs, min_cws):
        clf = xgb.XGBClassifier(
            objective=base_params.get("objective", "binary:logistic"),
            eval_metric=base_params.get("eval_metric", "aucpr"),
            n_estimators=int(base_params.get("n_estimators", 500)),
            learning_rate=float(lr),
            max_depth=int(md),
            subsample=float(base_params.get("subsample", 0.8)),
            colsample_bytree=float(base_params.get("colsample_bytree", 0.8)),
            min_child_weight=float(mcw),
            early_stopping_rounds=int(base_params.get("early_stopping_rounds", 30)),
            scale_pos_weight=scale_pos_weight,
            random_state=seed,
            n_jobs=1,
        )
        clf.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        val_probs_raw = clf.predict_proba(X_val)[:, 1]
        ap = float(average_precision_score(y_val, val_probs_raw)) if len(np.unique(y_val)) > 1 else 0.0
        if ap > best_ap:
            best_ap = ap
            best_model = clf
            best_params = {"max_depth": int(md), "learning_rate": float(lr), "min_child_weight": float(mcw)}

    assert best_model is not None

    # Platt calibration: logistic regression fitted on validation-set raw margins ONLY
    booster = best_model.get_booster()
    dval = xgb.DMatrix(X_val, feature_names=feat_cols)
    val_margins = booster.predict(dval, output_margin=True).reshape(-1, 1)

    calibrator = LogisticRegression(random_state=seed)
    calibrator.fit(val_margins, y_val)
    val_probs_cal = calibrator.predict_proba(val_margins)[:, 1]
    val_probs_clip = np.clip(val_probs_cal, 1e-6, 1.0 - 1e-6)
    val_brier = float(brier_score_loss(y_val, val_probs_cal))
    val_ll = float(log_loss(y_val, val_probs_clip, labels=[0, 1]))

    threshold = _select_threshold_on_val(y_val, val_probs_cal, target_max_fpr=target_max_fpr)
    chash = config_hash(config)

    bundle = TrainedModelBundle(
        model=best_model,
        calibrator=calibrator,
        feature_columns=feat_cols,
        threshold=threshold,
        model_version=version,
        cfg_hash=chash,
        data_seed=eff_data_seed,
        best_params=best_params,
        val_pr_auc=best_ap,
        val_brier_score=val_brier,
        val_log_loss=val_ll,
    )

    if save:
        model_root = Path(config.get("paths", {}).get("model_dir", "data/models"))
        art_dir = model_root / version
        art_dir.mkdir(parents=True, exist_ok=True)
        best_model.save_model(str(art_dir / "xgb_model.json"))
        joblib.dump(calibrator, art_dir / "calibrator.joblib")
        metadata = {
            "model_version": version,
            "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "config_hash": chash,
            "data_seed": eff_data_seed,
            "scale_pos_weight": scale_pos_weight,
            "best_params": best_params,
            "val_pr_auc": best_ap,
            "val_brier_score": val_brier,
            "val_log_loss": val_ll,
            "threshold": threshold,
            "feature_columns": feat_cols,
            "excluded_mixed_count": dataset.excluded_mixed_count,
            "split_counts": dataset.split_counts,
        }
        (art_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        bundle.artefact_dir = art_dir

    return bundle


def load_model_bundle(artefact_dir: str | Path) -> TrainedModelBundle:
    art_dir = Path(artefact_dir)
    meta = json.loads((art_dir / "metadata.json").read_text(encoding="utf-8"))
    model = xgb.XGBClassifier()
    model.load_model(str(art_dir / "xgb_model.json"))
    calibrator = joblib.load(art_dir / "calibrator.joblib")
    return TrainedModelBundle(
        model=model,
        calibrator=calibrator,
        feature_columns=list(meta["feature_columns"]),
        threshold=float(meta["threshold"]),
        model_version=str(meta["model_version"]),
        cfg_hash=str(meta["config_hash"]),
        data_seed=int(meta["data_seed"]),
        best_params=dict(meta.get("best_params", {})),
        val_pr_auc=float(meta.get("val_pr_auc", 0.0)),
        val_brier_score=float(meta.get("val_brier_score", 0.0)),
        val_log_loss=float(meta.get("val_log_loss", 0.0)),
        artefact_dir=art_dir,
    )

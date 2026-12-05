"""
Held-out evaluation, Tier 0 vs Tier 1 vs Tier 2 leakage audit, holdout probability
export, and misclassified session error explanation for Online Store Session Explorer.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import PowerTransformer

from backend.ml.data import DEFAULT_ARTIFACTS_DIR, DEFAULT_CSV_PATH, RANDOM_STATE, load_and_split_dataset
from backend.ml.explain import explain_session
from backend.ml.features import (
    HISTORICAL_GA_RATE_COLUMNS,
    LEAKY_COLUMNS,
    MINIMAL_FORM_COLUMNS,
    PRODUCTION_INPUT_COLUMNS,
    SERVER_CONTEXT_COLUMNS,
    DomainFeatureTransformer,
    sanitize_input_frame,
)
from backend.ml.train import CAT_PARAMS, LGBM_PARAMS
from catboost import CatBoostClassifier
from scipy.special import expit, logit


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute 10-bin Expected Calibration Error (ECE)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi if hi < 1.0 else y_prob <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return round(float(ece), 4)


def evaluate_leakage_tiers_on_holdout(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    test_df: pd.DataFrame,
    y_test: np.ndarray,
) -> dict[str, dict[str, dict[str, float]]]:
    """
    Train lightweight models strictly on Train across Tier 0, Tier 1, Tier 2a,
    and Tier 2b and evaluate once on the untouched Held-Out Test set.
    """
    tier_configs = {
        "Tier_0_Leaky": {
            "cols": PRODUCTION_INPUT_COLUMNS + HISTORICAL_GA_RATE_COLUMNS + LEAKY_COLUMNS,
            "pv": True,
            "be": True,
            "srv": True,
        },
        "Tier_1_Server_GA": {
            "cols": PRODUCTION_INPUT_COLUMNS + HISTORICAL_GA_RATE_COLUMNS,
            "pv": False,
            "be": True,
            "srv": True,
        },
        "Tier_2a_Production": {
            "cols": PRODUCTION_INPUT_COLUMNS,
            "pv": False,
            "be": False,
            "srv": True,
        },
        "Tier_2b_Minimal_Form": {
            "cols": MINIMAL_FORM_COLUMNS,
            "pv": False,
            "be": False,
            "srv": False,
        },
    }

    results: dict[str, dict[str, dict[str, float]]] = {}
    for tier_name, cfg in tier_configs.items():
        X_tr_raw = sanitize_input_frame(train_df, cfg["cols"])
        X_te_raw = sanitize_input_frame(test_df, cfg["cols"])

        tf = DomainFeatureTransformer(
            include_page_values=cfg["pv"],
            include_bounce_exit=cfg["be"],
            include_server_cats=cfg["srv"],
            random_state=RANDOM_STATE,
        )
        X_tr = tf.fit_transform(X_tr_raw, y_train)
        X_te = tf.transform(X_te_raw)

        pt = PowerTransformer(method="yeo-johnson")
        X_tr_s = pt.fit_transform(X_tr)
        X_te_s = pt.transform(X_te)

        lr = LogisticRegression(C=0.1, max_iter=1000, random_state=RANDOM_STATE).fit(X_tr_s, y_train)
        rf = RandomForestClassifier(
            n_estimators=220, max_depth=12, min_samples_leaf=15, max_features="sqrt", n_jobs=4, random_state=RANDOM_STATE
        ).fit(X_tr, y_train)
        hgb = HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.025, max_leaf_nodes=15, min_samples_leaf=45, l2_regularization=8.0, random_state=RANDOM_STATE
        ).fit(X_tr, y_train)
        lgb = LGBMClassifier(**{**LGBM_PARAMS, "n_jobs": 4}).fit(X_tr, y_train)
        cat = CatBoostClassifier(**{**CAT_PARAMS, "thread_count": 4}).fit(X_tr, y_train)

        p_lgb = lgb.predict_proba(X_te)[:, 1]
        p_cat = cat.predict_proba(X_te)[:, 1]
        p_duo = expit(
            0.5 * logit(np.clip(p_lgb, 1e-6, 1.0 - 1e-6))
            + 0.5 * logit(np.clip(p_cat, 1e-6, 1.0 - 1e-6))
        )

        tier_scores: dict[str, dict[str, float]] = {}
        for model_label, p in [
            ("LogReg", lr.predict_proba(X_te_s)[:, 1]),
            ("RandomForest", rf.predict_proba(X_te)[:, 1]),
            ("HistGB", hgb.predict_proba(X_te)[:, 1]),
            ("LightGBM", p_lgb),
            ("CatBoost", p_cat),
            ("LGBM_CatBoost_Duo", p_duo),
        ]:
            tier_scores[model_label] = {
                "roc_auc": round(float(roc_auc_score(y_test, p)), 4),
                "pr_auc": round(float(average_precision_score(y_test, p)), 4),
                "log_loss": round(float(log_loss(y_test, np.clip(p, 1e-6, 1.0 - 1e-6))), 4),
                "brier_score": round(float(brier_score_loss(y_test, p)), 4),
            }
        results[tier_name] = tier_scores

    return results


def _format_feature_snapshot(row: pd.Series) -> dict[str, Any]:
    """Serialize clean JSON-native feature values for one session."""
    snap: dict[str, Any] = {}
    for col in PRODUCTION_INPUT_COLUMNS:
        val = row[col]
        if isinstance(val, (bool, np.bool_)):
            snap[col] = bool(val)
        elif isinstance(val, (int, np.integer)):
            snap[col] = int(val)
        elif isinstance(val, (float, np.floating)):
            snap[col] = round(float(val), 2)
        else:
            snap[col] = str(val)
    return snap


def evaluate_and_export(
    csv_path: Path = DEFAULT_CSV_PATH,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Evaluate serialized production pipeline on untouched held-out Test and write artifacts."""
    pipeline_path = artifacts_dir / "model_pipeline.joblib"
    if not pipeline_path.exists():
        raise FileNotFoundError(f"Trained pipeline not found at {pipeline_path}. Run train.py first.")

    pipeline = joblib.load(pipeline_path)
    splits = load_and_split_dataset(csv_path=csv_path, random_state=RANDOM_STATE)
    training_summary = json.loads((artifacts_dir / "training_summary.json").read_text(encoding="utf-8"))

    test_df = splits.test_df
    y_true = splits.y_test
    threshold = float(pipeline.threshold_)

    # Score untouched holdout set once and round to 4 decimals before thresholded metrics
    # so holdout_predictions.json reproduces exact Precision/Recall in metrics.json.
    raw_probs = pipeline.predict_proba(test_df)[:, 1]
    rounded_probs = np.array([round(float(p), 4) for p in raw_probs], dtype=np.float64)
    y_pred = (rounded_probs >= threshold).astype(int)

    holdout_records = [
        {
            "session_id": str(sid),
            "y_true": int(yt),
            "y_prob": float(yp),
        }
        for sid, yt, yp in zip(test_df["session_id"].tolist(), y_true.tolist(), rounded_probs.tolist())
    ]
    (artifacts_dir / "holdout_predictions.json").write_text(
        json.dumps(holdout_records, indent=2), encoding="utf-8"
    )

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    holdout_metrics = {
        "threshold": threshold,
        "n_test": int(len(y_true)),
        "positive_rate": round(float(np.mean(y_true)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, rounded_probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, rounded_probs)), 4),
        "log_loss": round(float(log_loss(y_true, np.clip(rounded_probs, 1e-6, 1.0 - 1e-6))), 4),
        "brier_score": round(float(brier_score_loss(y_true, rounded_probs)), 4),
        "ece_10bin": compute_ece(y_true, rounded_probs, n_bins=10),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "specificity": round(float(tn / max(tn + fp, 1)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }

    # Explain top-confidence False Positives and False Negatives + measure latency.
    eval_df = test_df.copy()
    eval_df["y_true"] = y_true
    eval_df["y_pred"] = y_pred
    eval_df["y_prob"] = rounded_probs

    fp_df = eval_df[(eval_df["y_true"] == 0) & (eval_df["y_pred"] == 1)].sort_values("y_prob", ascending=False).head(25)
    fn_df = eval_df[(eval_df["y_true"] == 1) & (eval_df["y_pred"] == 0)].sort_values("y_prob", ascending=True).head(25)

    misclassified_entries: list[dict[str, Any]] = []
    explain_latencies_ms: list[float] = []

    # Warm-up call before measuring explanation latency
    _ = explain_session(pipeline, test_df.iloc[[0]], threshold=threshold)

    for err_type, subset_df in [("FP", fp_df), ("FN", fn_df)]:
        for idx in subset_df.index:
            row = eval_df.loc[idx]
            row_input = test_df.loc[[idx], list(PRODUCTION_INPUT_COLUMNS)]
            t0 = time.perf_counter()
            explanation = explain_session(pipeline, row_input, threshold=threshold)
            explain_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            misclassified_entries.append(
                {
                    "session_id": str(row["session_id"]),
                    "error_type": err_type,
                    "y_true": int(row["y_true"]),
                    "y_pred": int(row["y_pred"]),
                    "y_prob": float(row["y_prob"]),
                    "features": _format_feature_snapshot(row),
                    "top_drivers": explanation["top_drivers"],
                    "counterfactual_hint": explanation["counterfactual_hint"],
                }
            )

    misclassified_payload = {
        "threshold": threshold,
        "total_false_positives": int(fp),
        "total_false_negatives": int(fn),
        "exported_count": len(misclassified_entries),
        "examples": misclassified_entries,
    }
    (artifacts_dir / "misclassified.json").write_text(
        json.dumps(misclassified_payload, indent=2), encoding="utf-8"
    )

    print("Running Tier 0 vs Tier 1 vs Tier 2a vs Tier 2b leakage audit on held-out Test...")
    tier_audit = evaluate_leakage_tiers_on_holdout(
        splits.train_df, splits.y_train, splits.test_df, splits.y_test
    )

    threshold_curve = []
    for t in np.arange(0.10, 0.65, 0.05):
        t_val = round(float(t), 2)
        yp_t = (rounded_probs >= t_val).astype(int)
        threshold_curve.append(
            {
                "threshold": t_val,
                "precision": round(float(precision_score(y_true, yp_t, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, yp_t, zero_division=0)), 4),
                "f1": round(float(f1_score(y_true, yp_t, zero_division=0)), 4),
            }
        )

    metrics_payload = {
        "selected_model_name": str(pipeline.model_name_),
        "feature_regime": "Tier_2a_Zero_Leakage_Live_Mid_Session",
        "excluded_leaky_columns": list(LEAKY_COLUMNS),
        "excluded_historical_ga_columns": list(HISTORICAL_GA_RATE_COLUMNS),
        "server_context_columns": list(SERVER_CONTEXT_COLUMNS),
        "holdout": holdout_metrics,
        "explain_latency_ms": {
            "median": round(float(np.median(explain_latencies_ms)), 2),
            "p95": round(float(np.percentile(explain_latencies_ms, 95)), 2),
        },
        "threshold_curve": threshold_curve,
        "cv_and_val_benchmarks_tier2a": training_summary["model_benchmarks_tier2a"],
        "tier_leakage_audit_holdout": tier_audit,
        "input_availability_audit": training_summary["input_availability_audit"],
    }
    (artifacts_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    print("\n=== HELD-OUT TEST METRICS (Production Tier 2a) ===")
    print(
        f"ROC-AUC={holdout_metrics['roc_auc']:.4f} | PR-AUC={holdout_metrics['pr_auc']:.4f} | "
        f"Precision={holdout_metrics['precision']:.4f} | Recall={holdout_metrics['recall']:.4f} | "
        f"F1={holdout_metrics['f1']:.4f} | ECE={holdout_metrics['ece_10bin']:.4f}"
    )
    print(f"Confusion Matrix: {holdout_metrics['confusion_matrix']}")
    print(
        f"explain_session() latency across {len(explain_latencies_ms)} sessions: "
        f"median={metrics_payload['explain_latency_ms']['median']} ms, "
        f"p95={metrics_payload['explain_latency_ms']['p95']} ms"
    )
    print("\n=== TIER 0 vs TIER 1 vs TIER 2 HELD-OUT AUDIT TABLE ===")
    for t_name, models in tier_audit.items():
        print(f"\n[{t_name}]")
        for m_name, sc in models.items():
            print(
                f"  {m_name:18s} | ROC-AUC={sc['roc_auc']:.4f} | PR-AUC={sc['pr_auc']:.4f} | "
                f"LogLoss={sc['log_loss']:.4f} | Brier={sc['brier_score']:.4f}"
            )
    return metrics_payload


if __name__ == "__main__":
    evaluate_and_export()

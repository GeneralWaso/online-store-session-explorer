"""
Training, leakage-tier auditing, Platt calibration, and artifact export script
for Online Store Session Explorer.
"""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import PowerTransformer
from xgboost import XGBClassifier

from backend.ml.data import DEFAULT_ARTIFACTS_DIR, DEFAULT_CSV_PATH, RANDOM_STATE, load_and_split_dataset
from backend.ml.features import (
    HISTORICAL_GA_RATE_COLUMNS,
    INPUT_AVAILABILITY_METADATA,
    LEAKY_COLUMNS,
    MINIMAL_FORM_COLUMNS,
    PRODUCTION_INPUT_COLUMNS,
    DomainFeatureTransformer,
    sanitize_input_frame,
)
from backend.ml.pipeline import SessionPurchasePipeline

# Tuned lightweight model hyperparameters (discovered via 5-fold Train CV).
LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 346,
    "learning_rate": 0.0222,
    "num_leaves": 10,
    "min_child_samples": 97,
    "subsample": 0.918,
    "subsample_freq": 1,
    "colsample_bytree": 0.358,
    "reg_alpha": 1.67,
    "reg_lambda": 2.40,
    "n_jobs": 1,
    "verbose": -1,
    "random_state": RANDOM_STATE,
}

CAT_PARAMS: dict[str, Any] = {
    "iterations": 520,
    "learning_rate": 0.020,
    "depth": 5,
    "l2_leaf_reg": 12.0,
    "rsm": 0.50,
    "thread_count": 1,
    "verbose": 0,
    "allow_writing_files": False,
    "random_seed": RANDOM_STATE,
}


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Compute ranking, probability calibration, and thresholded classification metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "log_loss": round(float(log_loss(y_true, np.clip(y_prob, 1e-6, 1.0 - 1e-6))), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }


def build_reference_baseline(train_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Compute neutral population reference & contrast values strictly from Train."""
    baseline: dict[str, dict[str, Any]] = {}
    for col in PRODUCTION_INPUT_COLUMNS:
        series = train_df[col]
        if pd.api.types.is_bool_dtype(series):
            mode_val = bool(series.mode().iloc[0])
            baseline[col] = {"primary": mode_val, "secondary": not mode_val}
        elif pd.api.types.is_numeric_dtype(series) and col not in (
            "OperatingSystems",
            "Browser",
            "Region",
            "TrafficType",
        ):
            med = float(series.median())
            q75 = float(series.quantile(0.75))
            alt = q75 if abs(q75 - med) > 1e-9 else med + 1.0
            baseline[col] = {"primary": med, "secondary": alt}
        else:
            counts = series.value_counts().index.tolist()
            primary = counts[0]
            secondary = counts[1] if len(counts) > 1 else primary
            if isinstance(primary, (np.integer, int)):
                primary, secondary = int(primary), int(secondary)
            else:
                primary, secondary = str(primary), str(secondary)
            baseline[col] = {"primary": primary, "secondary": secondary}
    return baseline


def _build_model_builders() -> dict[str, Any]:
    """Return lightweight candidate classifiers evaluated across CV and Validation."""
    return {
        "LogReg": lambda s: LogisticRegression(C=0.1, max_iter=1000, random_state=s),
        "RandomForest": lambda s: RandomForestClassifier(
            n_estimators=220, max_depth=12, min_samples_leaf=15, max_features="sqrt", n_jobs=4, random_state=s
        ),
        "HistGB": lambda s: HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.025, max_leaf_nodes=15, min_samples_leaf=45, l2_regularization=8.0, random_state=s
        ),
        "XGBoost": lambda s: XGBClassifier(
            n_estimators=161,
            learning_rate=0.0361,
            max_depth=4,
            min_child_weight=37,
            subsample=0.864,
            colsample_bytree=0.364,
            reg_alpha=1.82,
            reg_lambda=2.01,
            eval_metric="logloss",
            n_jobs=4,
            random_state=s,
        ),
        "LightGBM": lambda s: LGBMClassifier(**{**LGBM_PARAMS, "n_jobs": 4, "random_state": s}),
        "CatBoost": lambda s: CatBoostClassifier(**{**CAT_PARAMS, "thread_count": 4, "random_seed": s}),
    }


def benchmark_production_candidates(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    val_df: pd.DataFrame,
    y_val: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """
    Compare single models and the LGBM+CatBoost logit duo on 5-fold Train CV and Validation.
    Returns benchmark summary, 5-fold OOF duo logits (for Platt calibration), and Val duo probs.
    """
    X_tr_raw = sanitize_input_frame(train_df, PRODUCTION_INPUT_COLUMNS)
    X_va_raw = sanitize_input_frame(val_df, PRODUCTION_INPUT_COLUMNS)
    builders = _build_model_builders()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_probs: dict[str, np.ndarray] = {name: np.zeros(len(X_tr_raw)) for name in builders}

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_tr_raw, y_train)):
        tf = DomainFeatureTransformer(include_page_values=False, include_bounce_exit=False, include_server_cats=True, random_state=RANDOM_STATE + fold)
        X_f_tr = tf.fit_transform(X_tr_raw.iloc[tr_idx].reset_index(drop=True), y_train[tr_idx])
        X_f_va = tf.transform(X_tr_raw.iloc[va_idx].reset_index(drop=True))

        pt = PowerTransformer(method="yeo-johnson")
        X_s_tr = pt.fit_transform(X_f_tr)
        X_s_va = pt.transform(X_f_va)

        for name, make_clf in builders.items():
            clf = make_clf(RANDOM_STATE + fold)
            if name == "LogReg":
                clf.fit(X_s_tr, y_train[tr_idx])
                oof_probs[name][va_idx] = clf.predict_proba(X_s_va)[:, 1]
            else:
                clf.fit(X_f_tr, y_train[tr_idx])
                oof_probs[name][va_idx] = clf.predict_proba(X_f_va)[:, 1]

    # Logit blend OOF for LightGBM + CatBoost
    lgb_lo = logit(np.clip(oof_probs["LightGBM"], 1e-6, 1.0 - 1e-6))
    cat_lo = logit(np.clip(oof_probs["CatBoost"], 1e-6, 1.0 - 1e-6))
    oof_duo_lo = 0.5 * lgb_lo + 0.5 * cat_lo
    oof_probs["Calibrated_LGBM_CatBoost_Duo"] = expit(oof_duo_lo)

    # Fit full-Train models and evaluate on Val
    tf_full = DomainFeatureTransformer(include_page_values=False, include_bounce_exit=False, include_server_cats=True, random_state=RANDOM_STATE)
    X_tr_full = tf_full.fit_transform(X_tr_raw, y_train)
    X_va_full = tf_full.transform(X_va_raw)
    pt_full = PowerTransformer(method="yeo-johnson")
    X_tr_scaled = pt_full.fit_transform(X_tr_full)
    X_va_scaled = pt_full.transform(X_va_full)

    val_probs: dict[str, np.ndarray] = {}
    for name, make_clf in builders.items():
        clf = make_clf(RANDOM_STATE)
        if name == "LogReg":
            clf.fit(X_tr_scaled, y_train)
            val_probs[name] = clf.predict_proba(X_va_scaled)[:, 1]
        else:
            clf.fit(X_tr_full, y_train)
            val_probs[name] = clf.predict_proba(X_va_full)[:, 1]

    val_duo_lo = 0.5 * logit(np.clip(val_probs["LightGBM"], 1e-6, 1.0 - 1e-6)) + 0.5 * logit(
        np.clip(val_probs["CatBoost"], 1e-6, 1.0 - 1e-6)
    )
    platt = LogisticRegression(C=1e6, max_iter=1000)
    platt.fit(oof_duo_lo.reshape(-1, 1), y_train)
    val_probs["Calibrated_LGBM_CatBoost_Duo"] = platt.predict_proba(val_duo_lo.reshape(-1, 1))[:, 1]

    summary: dict[str, Any] = {}
    for name in list(builders.keys()) + ["Calibrated_LGBM_CatBoost_Duo"]:
        summary[name] = {
            "train_5fold_cv": compute_binary_metrics(y_train, oof_probs[name], threshold=0.22),
            "val": compute_binary_metrics(y_val, val_probs[name], threshold=0.22),
        }
    return summary, oof_duo_lo, val_probs["Calibrated_LGBM_CatBoost_Duo"]


def select_optimal_threshold(y_val: np.ndarray, val_probs: np.ndarray) -> float:
    """Choose F1-maximizing operating threshold strictly on Validation."""
    best_t, best_f1 = 0.22, -1.0
    for t in np.arange(0.15, 0.51, 0.01):
        score = float(f1_score(y_val, (val_probs >= t).astype(int), zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_t = round(float(t), 2)
    return best_t


def train_and_export(
    csv_path: Path = DEFAULT_CSV_PATH,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Run full reproducible training pipeline and serialize model + metadata artifacts."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    splits = load_and_split_dataset(csv_path=csv_path, random_state=RANDOM_STATE)

    print("Benchmarking candidates on Train 5-fold CV and Val (Tier 2a zero-leakage schema)...")
    model_benchmarks, oof_duo_lo, val_duo_probs = benchmark_production_candidates(
        splits.train_df, splits.y_train, splits.val_df, splits.y_val
    )

    # Fit production transformer + LGBM & CatBoost (single-thread inference for <20ms latency)
    X_tr_raw = sanitize_input_frame(splits.train_df, PRODUCTION_INPUT_COLUMNS)
    prod_tf = DomainFeatureTransformer(
        include_page_values=False,
        include_bounce_exit=False,
        include_server_cats=True,
        random_state=RANDOM_STATE,
    )
    X_tr_feat = prod_tf.fit_transform(X_tr_raw, splits.y_train)

    lgbm_model = LGBMClassifier(**LGBM_PARAMS).fit(X_tr_feat, splits.y_train)
    cat_model = CatBoostClassifier(**CAT_PARAMS).fit(X_tr_feat, splits.y_train)

    # Fit monotonic Platt calibrator strictly on 5-fold Train OOF logits (zero Val/Test leakage).
    calibrator = LogisticRegression(C=1e6, max_iter=1000)
    calibrator.fit(oof_duo_lo.reshape(-1, 1), splits.y_train)

    optimal_threshold = select_optimal_threshold(splits.y_val, val_duo_probs)
    selected_model_name = "Calibrated_LGBM_CatBoost_Duo"
    baseline_ref = build_reference_baseline(splits.train_df)

    pipeline = SessionPurchasePipeline(
        transformer=prod_tf,
        estimators=[("lgbm", lgbm_model, 0.5), ("catboost", cat_model, 0.5)],
        input_columns=PRODUCTION_INPUT_COLUMNS,
        calibrator=calibrator,
        threshold=optimal_threshold,
        model_name=selected_model_name,
        reference_baseline=baseline_ref,
    )

    model_path = artifacts_dir / "model_pipeline.joblib"
    joblib.dump(pipeline, model_path, compress=3)

    reproducibility_payload = {
        **splits.metadata,
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "selected_model_name": selected_model_name,
        "feature_regime": "Tier_2a_Zero_Leakage_Live_Mid_Session",
        "included_input_columns": list(PRODUCTION_INPUT_COLUMNS),
        "excluded_columns": list(LEAKY_COLUMNS + HISTORICAL_GA_RATE_COLUMNS),
        "selected_threshold": optimal_threshold,
    }
    (artifacts_dir / "reproducibility.json").write_text(
        json.dumps(reproducibility_payload, indent=2), encoding="utf-8"
    )

    training_summary = {
        "model_benchmarks_tier2a": model_benchmarks,
        "selected_model_name": selected_model_name,
        "selected_threshold": optimal_threshold,
        "input_availability_audit": INPUT_AVAILABILITY_METADATA,
        "tier_definitions": {
            "Tier_0_Leaky": "All 17 raw features including PageValues (post-hoc checkout value proxy).",
            "Tier_1_Server_GA": "16 features (drops PageValues; retains historical BounceRates, ExitRates, and server headers).",
            "Tier_2a_Production": "14 features (drops PageValues, BounceRates, ExitRates; strictly mid-session behavioral + session-start context).",
            "Tier_2b_Minimal_Form": f"{len(MINIMAL_FORM_COLUMNS)} intuitive form features only (drops PageValues, BounceRates, ExitRates, and HTTP server headers).",
        },
    }
    (artifacts_dir / "training_summary.json").write_text(
        json.dumps(training_summary, indent=2), encoding="utf-8"
    )

    print(f"Saved model pipeline -> {model_path}")
    print(f"Selected model: {selected_model_name} | Val-optimal F1 threshold: {optimal_threshold:.2f}")
    for m_name, scores in model_benchmarks.items():
        print(
            f"  {m_name:30s} | CV AUC={scores['train_5fold_cv']['roc_auc']:.4f} | "
            f"Val AUC={scores['val']['roc_auc']:.4f} | Val PR={scores['val']['pr_auc']:.4f}"
        )
    return training_summary


if __name__ == "__main__":
    train_and_export()

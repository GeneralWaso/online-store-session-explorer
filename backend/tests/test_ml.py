"""
End-to-end verification tests for reproducibility, zero-leakage guarantees,
holdout metric consistency, explainability contracts, and strict anonymity.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from backend.ml.data import RANDOM_STATE, load_and_split_dataset
from backend.ml.explain import explain_session
from backend.ml.features import ACTIONABLE_NUMERIC_COLUMNS, PRODUCTION_INPUT_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = PROJECT_ROOT / "online_shoppers_intention.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "backend" / "artifacts"


def test_reproducibility_sha256_and_splits() -> None:
    repro = json.loads((ARTIFACTS_DIR / "reproducibility.json").read_text(encoding="utf-8"))
    actual_sha256 = hashlib.sha256(CSV_PATH.read_bytes()).hexdigest()

    assert repro["dataset_sha256"] == actual_sha256
    assert repro["raw_row_count"] == 12330
    assert repro["duplicates_removed"] == 125
    assert repro["clean_row_count"] == 12205
    assert repro["raw_row_count"] - repro["duplicates_removed"] == repro["clean_row_count"]
    assert repro["random_state"] == RANDOM_STATE

    split_sizes = repro["split_sizes"]
    assert set(split_sizes.keys()) == {"train", "val", "test"}
    assert sum(split_sizes.values()) == repro["clean_row_count"]
    assert isinstance(repro["python_version"], str) and len(repro["python_version"]) > 0
    assert isinstance(repro["sklearn_version"], str) and len(repro["sklearn_version"]) > 0
    assert isinstance(repro["selected_model_name"], str) and len(repro["selected_model_name"]) > 0


def test_holdout_predictions_reproduces_metrics_json() -> None:
    repro = json.loads((ARTIFACTS_DIR / "reproducibility.json").read_text(encoding="utf-8"))
    metrics = json.loads((ARTIFACTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    preds = json.loads((ARTIFACTS_DIR / "holdout_predictions.json").read_text(encoding="utf-8"))

    assert isinstance(preds, list)
    assert len(preds) == repro["split_sizes"]["test"]

    expected_keys = {"session_id", "y_true", "y_prob"}
    for row in preds:
        assert set(row.keys()) == expected_keys
        assert row["y_true"] in (0, 1)
        assert 0.0 <= row["y_prob"] <= 1.0
        assert round(row["y_prob"], 4) == row["y_prob"]

    y_true = np.array([r["y_true"] for r in preds], dtype=int)
    y_prob = np.array([r["y_prob"] for r in preds], dtype=float)
    threshold = float(metrics["holdout"]["threshold"])
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    assert metrics["holdout"]["confusion_matrix"] == {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    assert precision_score(y_true, y_pred, zero_division=0) == pytest.approx(
        metrics["holdout"]["precision"], abs=1e-12
    )
    assert recall_score(y_true, y_pred, zero_division=0) == pytest.approx(
        metrics["holdout"]["recall"], abs=1e-12
    )
    assert f1_score(y_true, y_pred, zero_division=0) == pytest.approx(
        metrics["holdout"]["f1"], abs=1e-12
    )


def test_leakage_columns_excluded_and_ignored() -> None:
    pipeline = joblib.load(ARTIFACTS_DIR / "model_pipeline.joblib")
    for forbidden in ("PageValues", "BounceRates", "ExitRates", "Revenue"):
        assert forbidden not in pipeline.input_columns_

    splits = load_and_split_dataset(CSV_PATH)
    sample_a = splits.test_df.iloc[[0]].copy()
    sample_b = sample_a.copy()
    sample_a["PageValues"] = 0.0
    sample_a["BounceRates"] = 0.2
    sample_a["ExitRates"] = 0.2
    sample_b["PageValues"] = 500.0
    sample_b["BounceRates"] = 0.0
    sample_b["ExitRates"] = 0.0

    prob_a = float(pipeline.predict_proba(sample_a)[0, 1])
    prob_b = float(pipeline.predict_proba(sample_b)[0, 1])
    assert prob_a == pytest.approx(prob_b, abs=1e-12)


def test_explain_session_contract_counterfactual_and_latency() -> None:
    pipeline = joblib.load(ARTIFACTS_DIR / "model_pipeline.joblib")
    splits = load_and_split_dataset(CSV_PATH)
    threshold = float(pipeline.threshold_)

    # Warm-up
    row_df = splits.test_df.iloc[[0]][list(PRODUCTION_INPUT_COLUMNS)].copy()
    _ = explain_session(pipeline, row_df, threshold=threshold)

    latencies_ms: list[float] = []
    for i in range(15):
        sample = splits.test_df.iloc[[i]][list(PRODUCTION_INPUT_COLUMNS)].copy()
        t0 = time.perf_counter()
        exp = explain_session(pipeline, sample, threshold=threshold)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        assert len(exp["top_drivers"]) == 3
        for drv in exp["top_drivers"]:
            assert drv["feature"] in PRODUCTION_INPUT_COLUMNS
            assert drv["direction"] in ("up", "down")
            assert isinstance(drv["prob_impact"], float)

        cf = exp["counterfactual_hint"]
        assert "flipped" in cf and "message" in cf
        if cf["flipped"]:
            assert cf["feature"] in ACTIONABLE_NUMERIC_COLUMNS
            mod_df = sample.copy()
            mod_df.iloc[0, mod_df.columns.get_loc(cf["feature"])] = cf["target_value"]
            new_p = float(pipeline.predict_proba(mod_df)[0, 1])
            orig_p = float(pipeline.predict_proba(sample)[0, 1])
            if orig_p < threshold:
                assert new_p >= threshold
            else:
                assert new_p < threshold

    median_ms = float(np.median(latencies_ms))
    assert median_ms < 20.0, f"explain_session median latency {median_ms:.2f}ms exceeded 20ms"


def test_misclassified_artifact_and_strict_anonymity() -> None:
    misc = json.loads((ARTIFACTS_DIR / "misclassified.json").read_text(encoding="utf-8"))
    assert len(misc["examples"]) > 0
    for ex in misc["examples"]:
        assert ex["error_type"] in ("FP", "FN")
        assert ex["y_true"] != ex["y_pred"]
        assert len(ex["top_drivers"]) == 3
        assert isinstance(ex["counterfactual_hint"], dict)

    # Check dynamically against local home path / profile patterns without embedding literals.
    home_dir = Path.home()
    forbidden_tokens = [
        str(home_dir),
        home_dir.as_posix(),
        "github.com/",
    ]
    for root in (PROJECT_ROOT / "backend", PROJECT_ROOT / "notebooks"):
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.resolve() == Path(__file__).resolve():
                continue
            if path.is_file() and path.suffix in (".py", ".json", ".ipynb", ".md"):
                content = path.read_text(encoding="utf-8", errors="ignore")
                for tok in forbidden_tokens:
                    assert tok not in content, f"Forbidden personal path/URL token found in {path}"

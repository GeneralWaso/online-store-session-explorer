"""
Lightweight scikit-learn compatible pipeline wrapper for session purchase scoring.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin

from backend.ml.features import PRODUCTION_INPUT_COLUMNS, sanitize_input_frame


class SessionPurchasePipeline(BaseEstimator, ClassifierMixin):
    """
    End-to-end zero-leakage inference pipeline wrapping:
      1. Strict schema sanitization (drops any leaky/unallowed columns),
      2. Vectorized domain feature transformation,
      3. One or more fast base estimators blended in log-odds space,
      4. Optional monotonic Platt probability calibrator, and
      5. Validated operating threshold + reference baseline for <20ms explanations.
    """

    classes_ = np.array([0, 1], dtype=np.int64)

    def __init__(
        self,
        transformer: Any,
        estimators: list[tuple[str, Any, float]],
        input_columns: tuple[str, ...] = PRODUCTION_INPUT_COLUMNS,
        calibrator: Any | None = None,
        threshold: float = 0.5,
        model_name: str = "LGBMClassifier",
        reference_baseline: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.transformer = transformer
        self.estimators = estimators
        self.input_columns = tuple(input_columns)
        self.calibrator = calibrator
        self.threshold = float(threshold)
        self.model_name = model_name
        self.reference_baseline = reference_baseline or {}
        # Expose scikit-learn-style fitted attributes for downstream inspection.
        self.input_columns_ = self.input_columns
        self.threshold_ = self.threshold
        self.model_name_ = self.model_name
        self.reference_baseline_ = self.reference_baseline

    def _raw_logit(self, X: pd.DataFrame) -> np.ndarray:
        clean_df = sanitize_input_frame(X, self.input_columns)
        X_mat = self.transformer.transform(clean_df)
        total_weight = sum(w for _, _, w in self.estimators)
        combined = np.zeros(len(clean_df), dtype=np.float64)
        for _, est, weight in self.estimators:
            probs = np.clip(est.predict_proba(X_mat)[:, 1], 1e-6, 1.0 - 1e-6)
            combined += (weight / total_weight) * logit(probs)
        return combined

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return calibrated [P(y=0), P(y=1)] probabilities for a session DataFrame."""
        logits = self._raw_logit(X)
        if self.calibrator is not None:
            p1 = self.calibrator.predict_proba(logits.reshape(-1, 1))[:, 1]
        else:
            p1 = expit(logits)
        p1 = np.clip(p1, 0.0, 1.0)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return binary predictions using the validated operating threshold."""
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(np.int64)

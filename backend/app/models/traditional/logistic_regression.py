"""Logistic Regression linear baseline detector."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from app.models.traditional.base import BaseDetector


class LogisticRegressionDetector(BaseDetector):
    """Binary Logistic Regression baseline operating on standardized pipeline features."""

    model_name: str = "logistic_regression"

    def __init__(
        self,
        C: float = 1.0,
        penalty: str = "l2",
        class_weight: str | dict[int, float] | None = "balanced",
        max_iter: int = 200,
        tol: float = 5e-3,
        random_state: int = 42,
    ) -> None:
        self.C = float(C)
        self.penalty = str(penalty)
        self.class_weight = class_weight
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.random_state = int(random_state)
        self._estimator: LogisticRegression | None = None

    def _build_estimator(self) -> LogisticRegression:
        if self.penalty == "l1":
            solver = "saga"
        elif self.penalty == "l2":
            solver = "lbfgs"
        else:
            raise ValueError(f"Unsupported penalty for LogisticRegressionDetector: {self.penalty!r}")
        return LogisticRegression(
            C=self.C,
            penalty=self.penalty,
            solver=solver,
            class_weight=self.class_weight,
            max_iter=self.max_iter,
            tol=self.tol,
            random_state=self.random_state,
        )

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        eval_set: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> "LogisticRegressionDetector":
        del eval_set  # Linear baseline does not use early stopping.
        est = self._build_estimator()
        est.fit(X, np.asarray(y, dtype=np.int64), sample_weight=sample_weight)
        self._estimator = est
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._estimator is None:
            raise RuntimeError("LogisticRegressionDetector must be fitted before calling predict_proba().")
        probs = self._estimator.predict_proba(X)
        classes = list(self._estimator.classes_)
        if 1 in classes:
            pos_idx = classes.index(1)
            out = probs[:, pos_idx]
        else:
            out = np.zeros(len(X), dtype=np.float64)
        return np.clip(np.asarray(out, dtype=np.float64), 0.0, 1.0)

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        del deep
        return {
            "C": self.C,
            "penalty": self.penalty,
            "class_weight": self.class_weight,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "random_state": self.random_state,
        }

    def set_params(self, **params: Any) -> "LogisticRegressionDetector":
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(f"Invalid parameter {key!r} for LogisticRegressionDetector")
            setattr(self, key, value)
        return self

"""Random Forest detector implementation."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from app.models.traditional.base import BaseDetector


class RandomForestDetector(BaseDetector):
    """Binary Random Forest intrusion detector using parallel tree training (n_jobs=-1)."""

    model_name: str = "random_forest"

    def __init__(
        self,
        n_estimators: int = 150,
        max_depth: int | None = 20,
        max_features: str | float | int = "sqrt",
        min_samples_leaf: int = 2,
        class_weight: str | dict[int, float] | None = "balanced_subsample",
        n_jobs: int = -1,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.max_depth = None if max_depth is None else int(max_depth)
        self.max_features = max_features
        self.min_samples_leaf = int(min_samples_leaf)
        self.class_weight = class_weight
        self.n_jobs = int(n_jobs)
        self.random_state = int(random_state)
        self._estimator: RandomForestClassifier | None = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        eval_set: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> "RandomForestDetector":
        del eval_set  # Random Forest does not use early stopping.
        est = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            max_features=self.max_features,
            min_samples_leaf=self.min_samples_leaf,
            class_weight=self.class_weight,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        )
        est.fit(X, np.asarray(y, dtype=np.int64), sample_weight=sample_weight)
        self._estimator = est
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._estimator is None:
            raise RuntimeError("RandomForestDetector must be fitted before calling predict_proba().")
        probs = self._estimator.predict_proba(X)
        classes = list(self._estimator.classes_)
        if 1 in classes:
            out = probs[:, classes.index(1)]
        else:
            out = np.zeros(len(X), dtype=np.float64)
        return np.clip(np.asarray(out, dtype=np.float64), 0.0, 1.0)

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        del deep
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "max_features": self.max_features,
            "min_samples_leaf": self.min_samples_leaf,
            "class_weight": self.class_weight,
            "n_jobs": self.n_jobs,
            "random_state": self.random_state,
        }

    def set_params(self, **params: Any) -> "RandomForestDetector":
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(f"Invalid parameter {key!r} for RandomForestDetector")
            setattr(self, key, value)
        return self

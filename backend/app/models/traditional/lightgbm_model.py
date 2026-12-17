"""LightGBM detector implementation with validation early stopping."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np

from app.models.traditional.base import BaseDetector


class LightGBMDetector(BaseDetector):
    """Binary LightGBM intrusion detector with validation early stopping."""

    model_name: str = "lightgbm"

    def __init__(
        self,
        n_estimators: int = 500,
        num_leaves: int = 63,
        learning_rate: float = 0.1,
        min_child_samples: int = 20,
        feature_fraction: float = 0.8,
        class_weight: str | dict[int, float] | None = "balanced",
        early_stopping_rounds: int | None = 20,
        eval_metric: str = "average_precision",
        n_jobs: int = -1,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.num_leaves = int(num_leaves)
        self.learning_rate = float(learning_rate)
        self.min_child_samples = int(min_child_samples)
        self.feature_fraction = float(feature_fraction)
        self.class_weight = class_weight
        self.early_stopping_rounds = None if early_stopping_rounds is None else int(early_stopping_rounds)
        self.eval_metric = str(eval_metric)
        self.n_jobs = int(n_jobs)
        self.random_state = int(random_state)

        self._estimator: lgb.LGBMClassifier | None = None
        self.best_iteration_: int | None = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        eval_set: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> "LightGBMDetector":
        y_arr = np.asarray(y, dtype=np.int64)
        est = lgb.LGBMClassifier(
            n_estimators=self.n_estimators,
            num_leaves=self.num_leaves,
            learning_rate=self.learning_rate,
            min_child_samples=self.min_child_samples,
            colsample_bytree=self.feature_fraction,
            class_weight=self.class_weight,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
            deterministic=True,
            verbosity=-1,
        )

        fit_kwargs: dict[str, Any] = {}
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = sample_weight
        use_es = eval_set is not None and self.early_stopping_rounds is not None
        if use_es and eval_set is not None:
            X_val, y_val = eval_set
            fit_kwargs["eval_X"] = X_val
            fit_kwargs["eval_y"] = np.asarray(y_val, dtype=np.int64)
            fit_kwargs["eval_metric"] = self.eval_metric
            fit_kwargs["callbacks"] = [
                lgb.early_stopping(stopping_rounds=self.early_stopping_rounds, verbose=False)
            ]

        est.fit(X, y_arr, **fit_kwargs)
        self._estimator = est
        if use_es and getattr(est, "best_iteration_", None):
            self.best_iteration_ = int(est.best_iteration_)
        else:
            self.best_iteration_ = self.n_estimators
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._estimator is None:
            raise RuntimeError("LightGBMDetector must be fitted before calling predict_proba().")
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
            "num_leaves": self.num_leaves,
            "learning_rate": self.learning_rate,
            "min_child_samples": self.min_child_samples,
            "feature_fraction": self.feature_fraction,
            "class_weight": self.class_weight,
            "early_stopping_rounds": self.early_stopping_rounds,
            "eval_metric": self.eval_metric,
            "n_jobs": self.n_jobs,
            "random_state": self.random_state,
        }

    def set_params(self, **params: Any) -> "LightGBMDetector":
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(f"Invalid parameter {key!r} for LightGBMDetector")
            setattr(self, key, value)
        return self

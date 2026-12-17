"""XGBoost detector implementation with scale_pos_weight and validation early stopping."""

from __future__ import annotations

from typing import Any

import numpy as np
from xgboost import XGBClassifier

from app.models.traditional.base import BaseDetector


class XGBoostDetector(BaseDetector):
    """Binary XGBoost intrusion detector using histogram trees and early stopping."""

    model_name: str = "xgboost"

    def __init__(
        self,
        n_estimators: int = 500,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        scale_pos_weight: float | None = None,
        early_stopping_rounds: int | None = 20,
        eval_metric: str = "aucpr",
        tree_method: str = "hist",
        n_jobs: int = -1,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.subsample = float(subsample)
        self.colsample_bytree = float(colsample_bytree)
        self.scale_pos_weight = None if scale_pos_weight is None else float(scale_pos_weight)
        self.early_stopping_rounds = None if early_stopping_rounds is None else int(early_stopping_rounds)
        self.eval_metric = str(eval_metric)
        self.tree_method = str(tree_method)
        self.n_jobs = int(n_jobs)
        self.random_state = int(random_state)

        self._estimator: XGBClassifier | None = None
        self.best_iteration_: int | None = None
        self.computed_scale_pos_weight_: float | None = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        eval_set: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> "XGBoostDetector":
        y_arr = np.asarray(y, dtype=np.int64)
        if self.scale_pos_weight is not None:
            spw = self.scale_pos_weight
        else:
            n_neg = int((y_arr == 0).sum())
            n_pos = int((y_arr == 1).sum())
            spw = float(n_neg / max(1, n_pos))
        self.computed_scale_pos_weight_ = spw

        kwargs: dict[str, Any] = {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "scale_pos_weight": spw,
            "eval_metric": self.eval_metric,
            "tree_method": self.tree_method,
            "n_jobs": self.n_jobs,
            "random_state": self.random_state,
        }
        use_es = eval_set is not None and self.early_stopping_rounds is not None
        if use_es:
            kwargs["early_stopping_rounds"] = self.early_stopping_rounds

        est = XGBClassifier(**kwargs)
        fit_kwargs: dict[str, Any] = {}
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = sample_weight
        if use_es and eval_set is not None:
            X_val, y_val = eval_set
            fit_kwargs["eval_set"] = [(X_val, np.asarray(y_val, dtype=np.int64))]
            fit_kwargs["verbose"] = False

        est.fit(X, y_arr, **fit_kwargs)
        self._estimator = est
        if use_es and hasattr(est, "best_iteration"):
            self.best_iteration_ = int(est.best_iteration)
        else:
            self.best_iteration_ = self.n_estimators - 1
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._estimator is None:
            raise RuntimeError("XGBoostDetector must be fitted before calling predict_proba().")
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
            "learning_rate": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "scale_pos_weight": self.scale_pos_weight,
            "early_stopping_rounds": self.early_stopping_rounds,
            "eval_metric": self.eval_metric,
            "tree_method": self.tree_method,
            "n_jobs": self.n_jobs,
            "random_state": self.random_state,
        }

    def set_params(self, **params: Any) -> "XGBoostDetector":
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(f"Invalid parameter {key!r} for XGBoostDetector")
            setattr(self, key, value)
        return self

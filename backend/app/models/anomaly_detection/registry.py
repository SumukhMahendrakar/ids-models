"""Benign-only anomaly detectors (spec section 7): Isolation Forest and One-Class SVM.

The third detector, the autoencoder, is a deep model and lives in `models/deep_learning` (Phase 4); it follows exactly the
same protocol, so all three are comparable:

  * trained on BENIGN training rows only (attack rows of the training split are never seen),
  * anomaly score = higher means more anomalous,
  * threshold = a chosen percentile of the score on BENIGN validation rows (no attack label is used to set it).

No label-driven hyperparameter search is run for these detectors: tuning on attack labels would contradict the point of
an anomaly detector (and, in leave-one-attack-class-out runs, would need attacks the detector is supposed not to know).
Fixed, documented defaults are used instead and recorded with every result.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from pydantic import BaseModel, Field
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

from app.evaluation.metrics import FIXED_FPR_TARGETS


@dataclass(frozen=True)
class AnomalySpec:
    key: str
    display: str
    build: Callable[..., Any]                  # (params, seed, n_jobs) -> estimator
    score: Callable[[Any, np.ndarray], np.ndarray]   # (fitted estimator, X) -> anomaly score, higher = more anomalous
    defaults: dict[str, Any]
    train_cap: int | None = None               # max BENIGN training rows (None = all benign training rows)
    eval_cap: int | None = None
    notes: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)
    proba: bool = False                        # scores are not probabilities (evaluate_fitted uses decision_function)


def _iforest(p, seed, n_jobs):
    return IsolationForest(**p, random_state=seed, n_jobs=n_jobs)


def _ocsvm(p, seed, n_jobs):
    return OneClassSVM(**p, cache_size=1000)


ANOMALY_SPECS: dict[str, AnomalySpec] = {s.key: s for s in [
    AnomalySpec("isolation_forest", "Isolation Forest", _iforest, lambda m, X: -m.score_samples(X),
                {"n_estimators": 200, "max_samples": 256, "max_features": 1.0},
                notes="Random trees isolate points; anomalies need fewer splits. Each tree sees a small sample (max_samples), so it "
                      "trains on all benign training rows quickly. Score = negated sklearn score_samples.",
                tags=("unsupervised", "anomaly", "ensemble")),
    AnomalySpec("one_class_svm", "One-Class SVM (RBF)", _ocsvm, lambda m, X: -m.decision_function(X),
                {"kernel": "rbf", "nu": 0.01, "gamma": "scale"},
                train_cap=20_000, eval_cap=200_000,
                notes="Learns a boundary around benign traffic. Kernel training is ~quadratic in rows, so it is fitted on a random "
                      "sample of benign training rows (default 20k) and val/test scoring is capped at 200k rows. Score = negated decision function.",
                tags=("unsupervised", "anomaly", "kernel")),
]}


def get_anomaly_spec(key: str) -> AnomalySpec:
    if key not in ANOMALY_SPECS:
        raise KeyError(f"Unknown anomaly detector '{key}'. Available: {sorted(ANOMALY_SPECS)}")
    return ANOMALY_SPECS[key]


class AnomalyRunConfig(BaseModel):
    model: str
    params: dict = Field(default_factory=dict)
    threshold_percentile: float = Field(99.0, gt=50.0, lt=100.0)   # percentile of BENIGN validation scores
    train_cap: int | None = Field(None, ge=1000)
    eval_cap: int | None = Field(None, ge=1000)
    no_caps: bool = False
    fixed_fpr_targets: list[float] = Field(default_factory=lambda: list(FIXED_FPR_TARGETS))
    n_jobs: int = -1
    family: str = "anomaly"
    tuning: dict | None = None                 # accepted for API symmetry; always ignored (see module docstring)


class AnomalyModel:
    """Fitted detector + calibrated threshold, with the prediction interface the shared evaluation code expects."""

    def __init__(self, key: str, estimator: Any, threshold: float | None = None):
        self.key, self.estimator, self.threshold = key, estimator, threshold

    def anomaly_score(self, X: np.ndarray, batch: int = 50_000) -> np.ndarray:
        fn = ANOMALY_SPECS[self.key].score
        return np.concatenate([fn(self.estimator, X[i:i + batch]) for i in range(0, len(X), batch)]) if len(X) else np.empty(0)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Anomaly score minus the calibrated threshold (>= 0 means flagged as anomalous)."""
        return self.anomaly_score(X) - float(self.threshold)

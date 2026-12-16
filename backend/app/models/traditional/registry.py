"""The seven required traditional ML algorithms (spec section 5): configuration, search spaces, and scale caps.

Scale policy (important for ~2M-row CIC-IDS2017): tree ensembles, boosting, decision trees and logistic regression are
trained on the FULL training split. SVM (cost ~ O(n^2)) and KNN (cost per prediction ~ O(n_train)) have default training
and evaluation caps; every cap that was applied is written into the experiment record so the benchmark stays honest.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


@dataclass(frozen=True)
class AlgoSpec:
    key: str
    display: str
    build: Callable[..., Any]                  # (params, class_weight, seed, n_jobs) -> estimator
    defaults: dict[str, Any]
    random_space: dict[str, Any]               # scipy distributions / lists for RandomizedSearchCV
    grid_space: dict[str, list]                # small grid for GridSearchCV
    weight_mode: str                           # 'native' (class_weight arg) | 'sample_weight' | 'none'
    proba: bool                                # has predict_proba (else decision_function scores are used)
    train_cap: int | None = None               # default max training rows (None = full split)
    tune_cap: int = 200_000                    # max rows used inside the hyperparameter search
    eval_cap: int | None = None                # default max rows scored on val/test (None = all)
    notes: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)


def _rf(p, cw, seed, n_jobs):
    return RandomForestClassifier(**p, class_weight=cw, random_state=seed, n_jobs=n_jobs)


def _dt(p, cw, seed, n_jobs):
    return DecisionTreeClassifier(**p, class_weight=cw, random_state=seed)


def _lr(p, cw, seed, n_jobs):
    return LogisticRegression(**p, class_weight=cw, random_state=seed)


def _knn(p, cw, seed, n_jobs):
    return KNeighborsClassifier(**p, n_jobs=n_jobs)


def _svm(p, cw, seed, n_jobs):
    return SVC(**p, class_weight=cw, random_state=seed, cache_size=1000)


def _xgb(p, cw, seed, n_jobs):
    from xgboost import XGBClassifier
    return XGBClassifier(**p, tree_method="hist", random_state=seed, n_jobs=n_jobs, verbosity=0)


def _lgbm(p, cw, seed, n_jobs):
    from lightgbm import LGBMClassifier
    return LGBMClassifier(**p, class_weight=cw, random_state=seed, n_jobs=n_jobs, verbose=-1)


SPECS: dict[str, AlgoSpec] = {s.key: s for s in [
    AlgoSpec("random_forest", "Random Forest", _rf,
             {"n_estimators": 100, "max_depth": 30, "min_samples_leaf": 2, "max_features": "sqrt"},
             {"n_estimators": randint(50, 251), "max_depth": randint(10, 41), "min_samples_leaf": randint(1, 6), "max_features": ["sqrt", "log2"]},
             {"n_estimators": [100, 200], "max_depth": [20, 30], "min_samples_leaf": [1, 3]},
             "native", True, notes="Depth and leaf-size limits keep the model file and memory bounded on millions of rows.", tags=("ensemble",)),
    AlgoSpec("xgboost", "XGBoost", _xgb,
             {"n_estimators": 300, "learning_rate": 0.1, "max_depth": 8, "subsample": 0.8, "colsample_bytree": 0.8},
             {"n_estimators": randint(100, 401), "learning_rate": loguniform(0.03, 0.3), "max_depth": randint(4, 12),
              "subsample": uniform(0.6, 0.4), "colsample_bytree": uniform(0.6, 0.4)},
             {"n_estimators": [200, 400], "learning_rate": [0.05, 0.1], "max_depth": [6, 10]},
             "sample_weight", True, notes="Histogram tree method (fast on large data). Class weights applied as sample weights.", tags=("boosting",)),
    AlgoSpec("lightgbm", "LightGBM", _lgbm,
             {"n_estimators": 300, "learning_rate": 0.1, "num_leaves": 63, "subsample": 0.8, "colsample_bytree": 0.8, "subsample_freq": 1},
             {"n_estimators": randint(100, 401), "learning_rate": loguniform(0.03, 0.3), "num_leaves": randint(15, 128),
              "min_child_samples": randint(10, 101), "colsample_bytree": uniform(0.6, 0.4)},
             {"n_estimators": [200, 400], "learning_rate": [0.05, 0.1], "num_leaves": [31, 63]},
             "native", True, notes="Leaf-wise boosting; the most scalable option for the full 2M-row training split.", tags=("boosting",)),
    AlgoSpec("svm", "Support Vector Machine (RBF)", _svm,
             {"C": 1.0, "kernel": "rbf", "gamma": "scale"},
             {"C": loguniform(0.1, 100), "gamma": loguniform(1e-3, 1.0), "kernel": ["rbf"]},
             {"C": [1.0, 10.0], "gamma": ["scale", 0.01]},
             "native", False, train_cap=50_000, tune_cap=8_000, eval_cap=100_000,
             notes="Kernel SVM training is ~quadratic in rows, so it is trained on a class-aware subsample (default 50k) and "
                   "tuned on 8k rows. Scores are decision-function values (no Platt probabilities).", tags=("kernel",)),
    AlgoSpec("knn", "K-Nearest Neighbours", _knn,
             {"n_neighbors": 5, "weights": "uniform", "p": 2},
             {"n_neighbors": randint(3, 26), "weights": ["uniform", "distance"], "p": [1, 2]},
             {"n_neighbors": [3, 5, 11], "weights": ["uniform", "distance"]},
             "none", True, train_cap=200_000, tune_cap=30_000, eval_cap=100_000,
             notes="Prediction cost grows with the stored training set, so the reference set is capped (default 200k) and "
                   "val/test scoring is limited to 100k rows. KNN ignores class weights.", tags=("instance",)),
    AlgoSpec("decision_tree", "Decision Tree", _dt,
             {"max_depth": 30, "min_samples_leaf": 2, "criterion": "gini"},
             {"max_depth": randint(5, 41), "min_samples_leaf": randint(1, 21), "criterion": ["gini", "entropy"]},
             {"max_depth": [10, 20, 30], "min_samples_leaf": [1, 5], "criterion": ["gini"]},
             "native", True, tags=("tree",)),
    AlgoSpec("logistic_regression", "Logistic Regression", _lr,
             {"C": 1.0, "max_iter": 300, "solver": "lbfgs"},
             {"C": loguniform(1e-3, 1e2), "max_iter": [300]},
             {"C": [0.1, 1.0, 10.0], "max_iter": [300]},
             "native", True, tags=("linear",)),
]}


def get_spec(key: str) -> AlgoSpec:
    if key not in SPECS:
        raise KeyError(f"Unknown traditional model '{key}'. Available: {sorted(SPECS)}")
    return SPECS[key]


def sample_weights(y: np.ndarray, class_weight: dict[int, float] | None) -> np.ndarray | None:
    if not class_weight:
        return None
    lut = np.ones(int(y.max()) + 1, dtype="float32")
    for k, v in class_weight.items():
        if k <= y.max():
            lut[int(k)] = v
    return lut[y]


def describe_space(space: dict) -> dict[str, str]:
    out = {}
    for k, v in space.items():
        if isinstance(v, list):
            out[k] = f"one of {v}"
        else:
            d = getattr(v, "dist", None)
            name = getattr(d, "name", type(v).__name__)
            a = getattr(v, "args", ())
            out[k] = f"{name}{tuple(round(float(x), 4) for x in a)}"
    return out

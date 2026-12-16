"""Configurable, cancellable, progress-reporting hyperparameter search (RandomizedSearchCV / GridSearchCV).

Fairness: every model gets the SAME search budget (n_iter candidates, k stratified folds, one scoring metric) unless a cap
makes that impossible; caps (tuning rows) are recorded. Tuning data is a class-aware subsample of the TRAINING split only,
so validation and test never influence hyperparameters.
"""
from __future__ import annotations

import time
import warnings
from typing import Any, Callable, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.metrics import get_scorer
from sklearn.model_selection import GridSearchCV, ParameterGrid, RandomizedSearchCV, StratifiedKFold

from app.data.preprocessing import class_aware_sample
from app.models.traditional.registry import AlgoSpec, sample_weights


class Cancelled(Exception):
    """Raised cooperatively when the user cancels a running experiment."""


class TuningConfig(BaseModel):
    method: Literal["none", "random", "grid"] = "random"
    n_iter: int = Field(10, ge=1, le=200)           # candidates for random search (same for every model)
    cv: int = Field(3, ge=2, le=10)
    scoring: Literal["f1", "average_precision", "roc_auc", "f1_macro", "f1_weighted"] = "f1"
    tuning_rows: int = Field(200_000, ge=1000)
    use_cache: bool = True
    trial_epochs: int = Field(3, ge=1, le=50)     # deep models only: epochs per random-search trial
    space_override: dict[str, list] | None = None   # custom search space (lists of values) for this model


def default_scoring(task: str) -> str:
    return "f1" if task == "binary" else "f1_macro"


def run_search(spec: AlgoSpec, estimator_factory: Callable[[dict], Any], X: np.ndarray, y: np.ndarray,
               class_weight: dict | None, cfg: TuningConfig, seed: int, task: str,
               progress: Callable[[float, str], None] | None = None, cancel: Callable[[], bool] | None = None) -> dict:
    t0 = time.perf_counter()
    scoring = cfg.scoring if (task == "binary") == (cfg.scoring in ("f1", "average_precision", "roc_auc")) else default_scoring(task)
    n_rows = min(cfg.tuning_rows, spec.tune_cap, len(y))
    idx = np.arange(len(y))
    if n_rows < len(y):
        idx = class_aware_sample(pd.DataFrame({"c": y}), "c", n_rows, seed).index.to_numpy()
    Xt, yt = X[idx], y[idx]
    counts = np.bincount(yt)
    too_rare = np.flatnonzero((counts > 0) & (counts < cfg.cv))
    notes = []
    if len(too_rare):
        keep = ~np.isin(yt, too_rare)
        Xt, yt = Xt[keep], yt[keep]
        notes.append(f"classes {too_rare.tolist()} have fewer than cv={cfg.cv} samples in the tuning subsample and were left out of tuning only")
        _, yt = np.unique(yt, return_inverse=True)  # keep labels contiguous for boosting libraries

    space = cfg.space_override or (spec.grid_space if cfg.method == "grid" else spec.random_space)
    n_cand = len(ParameterGrid(space)) if cfg.method == "grid" or all(isinstance(v, list) for v in space.values()) else cfg.n_iter
    n_cand = min(n_cand, cfg.n_iter) if cfg.method == "random" else n_cand
    total = n_cand * cfg.cv
    done = [0]
    base = get_scorer(scoring)

    def scorer(est, Xv, yv):
        if cancel and cancel():
            raise Cancelled()
        s = base(est, Xv, yv)
        done[0] += 1
        if progress:
            progress(min(done[0] / total, 1.0), f"tuning {spec.display}: fit {done[0]}/{total}")
        return s

    est = estimator_factory({})
    cv = StratifiedKFold(cfg.cv, shuffle=True, random_state=seed)
    common = dict(scoring=scorer, cv=cv, n_jobs=1, refit=False, error_score="raise")  # n_jobs=1: estimator parallelises itself
    if cfg.method == "grid":
        search = GridSearchCV(est, space, **common)
    else:
        search = RandomizedSearchCV(est, space, n_iter=n_cand, random_state=seed, **common)
    fit_kwargs = {}
    w = sample_weights(yt, class_weight) if spec.weight_mode == "sample_weight" else None
    if w is not None:
        fit_kwargs["sample_weight"] = w
    with warnings.catch_warnings():  # tuning folds are scored unweighted on purpose (we report unweighted F1)
        warnings.filterwarnings("ignore", message=".*does not support sample_weight.*")
        search.fit(Xt, yt, **fit_kwargs)

    r = search.cv_results_
    order = np.argsort(r["rank_test_score"])
    top = [{"params": {k: (v.item() if hasattr(v, "item") else v) for k, v in r["params"][i].items()},
            "mean_score": float(r["mean_test_score"][i]), "std_score": float(r["std_test_score"][i]),
            "mean_fit_time_s": float(r["mean_fit_time"][i])} for i in order[:10]]
    best = {k: (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()}
    return {"method": cfg.method, "scoring": scoring, "cv": cfg.cv, "n_candidates": int(n_cand), "n_fits": int(total),
            "tuning_rows": int(len(yt)), "best_params": best, "best_cv_score": float(search.best_score_), "top": top,
            "wall_time_s": round(time.perf_counter() - t0, 2), "notes": notes,
            "search_space": {k: (v if isinstance(v, list) else str(v)) for k, v in space.items()}}

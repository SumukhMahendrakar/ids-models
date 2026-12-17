"""Unit, determinism, save/load, early-stopping, and leakage tests for XGBoostDetector."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from app.experiments.traditional_closed_set import evaluate_and_refit_model, run_random_search
from app.models.registry import build_model
from app.models.traditional.xgboost_model import XGBoostDetector


def _make_synthetic_splits(seed: int = 42):
    rng = np.random.default_rng(seed)
    X_tr = np.vstack([rng.normal(-1.5, 1.0, (180, 8)), rng.normal(1.5, 1.0, (60, 8))])
    y_tr = np.array([0] * 180 + [1] * 60, dtype=np.int64)
    X_va = np.vstack([rng.normal(-1.5, 1.0, (90, 8)), rng.normal(1.5, 1.0, (30, 8))])
    y_va = np.array([0] * 90 + [1] * 30, dtype=np.int64)
    X_te = np.vstack([rng.normal(-1.5, 1.0, (90, 8)), rng.normal(1.5, 1.0, (30, 8))])
    y_te = np.array([0] * 90 + [1] * 30, dtype=np.int64)
    return X_tr, y_tr, X_va, y_va, X_te, y_te


def test_xgboost_unit_determinism_early_stopping_and_round_trip(tmp_path: Path) -> None:
    X_tr, y_tr, X_va, y_va, _, _ = _make_synthetic_splits()

    m1 = build_model("xgboost", {"n_estimators": 60, "early_stopping_rounds": 10, "random_state": 42})
    m2 = XGBoostDetector(n_estimators=60, early_stopping_rounds=10, random_state=42)
    m1.fit(X_tr, y_tr, eval_set=(X_va, y_va))
    m2.fit(X_tr, y_tr, eval_set=(X_va, y_va))

    assert m1.computed_scale_pos_weight_ == 3.0
    assert m1.best_iteration_ is not None and m1.best_iteration_ >= 0

    p1 = m1.predict_proba(X_va)
    p2 = m2.predict_proba(X_va)
    assert p1.shape == (len(X_va),)
    assert np.all((p1 >= 0.0) & (p1 <= 1.0))
    np.testing.assert_allclose(p1, p2)

    preds = m1.predict(X_va, threshold=0.5)
    assert set(np.unique(preds)).issubset({0, 1})

    saved = m1.save(tmp_path / "xgb.joblib")
    loaded = XGBoostDetector.load(saved)
    np.testing.assert_array_equal(p1, loaded.predict_proba(X_va))


def test_xgboost_leakage_isolation(tmp_path: Path) -> None:
    """Corrupting test rows must not change search, early stopping, val scores, or threshold."""
    X_tr, y_tr, X_va, y_va, X_te, y_te = _make_synthetic_splits()

    s1 = run_random_search("xgboost", X_tr, y_tr, n_trials=4, cv_folds=3, seed=42)
    r1 = evaluate_and_refit_model(
        "xgboost",
        X_tr,
        y_tr,
        X_va,
        y_va,
        X_te,
        y_te,
        best_params=s1["best_trial"]["params"],
        best_trial_index=s1["best_trial"]["trial_index"],
        best_trial_rank=1,
        n_trials=4,
        subsample_fraction=1.0,
        split_hash="h",
        pipeline_hash="p",
        exp_dir=tmp_path / "exp1",
    )

    X_te_corrupt = np.full_like(X_te, 1e9)
    y_te_corrupt = 1 - y_te

    s2 = run_random_search("xgboost", X_tr, y_tr, n_trials=4, cv_folds=3, seed=42)
    r2 = evaluate_and_refit_model(
        "xgboost",
        X_tr,
        y_tr,
        X_va,
        y_va,
        X_te_corrupt,
        y_te_corrupt,
        best_params=s2["best_trial"]["params"],
        best_trial_index=s2["best_trial"]["trial_index"],
        best_trial_rank=1,
        n_trials=4,
        subsample_fraction=1.0,
        split_hash="h",
        pipeline_hash="p",
        exp_dir=tmp_path / "exp2",
    )

    assert s1["best_trial"]["params"] == s2["best_trial"]["params"]
    assert r1["best_iteration"] == r2["best_iteration"]
    assert r1["val_metrics"] == r2["val_metrics"]
    assert r1["operating_point_1pct"]["val"]["threshold"] == r2["operating_point_1pct"]["val"]["threshold"]
    assert r1["operating_point_0_1pct"]["val"]["threshold"] == r2["operating_point_0_1pct"]["val"]["threshold"]

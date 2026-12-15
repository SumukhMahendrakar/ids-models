"""Leakage, persistence round-trip, and imbalance-handling tests for FittedPipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.preprocessing.config import PreprocessingConfig
from app.preprocessing.pipeline import FittedPipeline


def _make_dataset():
    rng = np.random.default_rng(7)
    n_train, n_val, n_test = 120, 40, 40
    total = n_train + n_val + n_test
    df = pd.DataFrame(
        {
            "f_num1": rng.normal(10.0, 2.0, size=total),
            "f_num2": rng.normal(50.0, 5.0, size=total),
            "f_const": np.ones(total, dtype=float),
            "f_cat": rng.choice(["tcp", "udp", "icmp"], size=total),
        }
    )
    # Introduce NaNs in train
    df.loc[[0, 5, 10], "f_num1"] = np.nan
    y = np.array(["Normal"] * 150 + ["DoS"] * 50)
    rng.shuffle(y)
    return (
        df.iloc[:n_train].copy(),
        y[:n_train],
        df.iloc[n_train : n_train + n_val].copy(),
        df.iloc[n_train + n_val :].copy(),
    )


def test_leakage_corrupted_test_does_not_change_fitted_parameters() -> None:
    """Corrupting test rows with extreme values must not alter any fitted pipeline parameter."""
    X_train, y_train, _, X_test = _make_dataset()
    cfg = PreprocessingConfig(
        imputation_strategy="median",
        scaling_strategy="standard",
        drop_constant_features=True,
        feature_selection="f_classif",
        max_features=2,
        seed=42,
    )

    pipe_clean = FittedPipeline(cfg, ["f_num1", "f_num2", "f_const"], ["f_cat"])
    pipe_clean.fit(X_train, y_train)
    out_clean_train = pipe_clean.transform(X_train)

    # Corrupt X_test with extreme outliers and unseen categories
    X_test_corrupt = X_test.copy()
    X_test_corrupt["f_num1"] = 1e12
    X_test_corrupt["f_num2"] = -999999.0
    X_test_corrupt["f_const"] = 42.0
    X_test_corrupt["f_cat"] = "NEVER_SEEN_PROTO"

    # Re-fit on identical X_train (test split is never passed to fit)
    pipe_refit = FittedPipeline(cfg, ["f_num1", "f_num2", "f_const"], ["f_cat"])
    pipe_refit.fit(X_train, y_train)
    out_refit_train = pipe_refit.transform(X_train)

    # Also verify calling transform on corrupted test never mutates fitted statistics
    _ = pipe_refit.transform(X_test_corrupt)

    np.testing.assert_allclose(
        pipe_clean.column_transformer.named_transformers_["num"].statistics_,
        pipe_refit.column_transformer.named_transformers_["num"].statistics_,
    )
    np.testing.assert_allclose(pipe_clean.scaler_.mean_, pipe_refit.scaler_.mean_)
    np.testing.assert_allclose(pipe_clean.scaler_.scale_, pipe_refit.scaler_.scale_)
    assert pipe_clean.selected_feature_names_ == pipe_refit.selected_feature_names_
    assert "f_const" not in pipe_clean.encoded_feature_names_ or "f_const" not in pipe_clean.selected_feature_names_
    np.testing.assert_array_equal(out_clean_train, out_refit_train)


def test_pipeline_save_load_round_trip(tmp_path) -> None:
    """Saved and reloaded FittedPipeline must produce identical transform outputs."""
    X_train, y_train, X_val, X_test = _make_dataset()
    cfg = PreprocessingConfig(imputation_strategy="mean", scaling_strategy="robust", seed=42)
    pipe = FittedPipeline(cfg, ["f_num1", "f_num2", "f_const"], ["f_cat"])
    pipe.fit(X_train, y_train)

    expected_val = pipe.transform(X_val)
    expected_test = pipe.transform(X_test)

    saved_dir = pipe.save(artifacts_dir=tmp_path)
    assert (saved_dir / "pipeline.joblib").is_file()
    assert (saved_dir / "metadata.json").is_file()

    reloaded = FittedPipeline.load(saved_dir)
    np.testing.assert_array_equal(expected_val, reloaded.transform(X_val))
    np.testing.assert_array_equal(expected_test, reloaded.transform(X_test))


@pytest.mark.parametrize(
    "strategy",
    ["none", "class_weights", "random_oversample", "smote", "random_undersample"],
)
def test_imbalance_strategies_apply_to_train_only(strategy: str) -> None:
    """Imbalance handling applies to training output only and never alters val/test transform."""
    X_train, y_train, X_val, _ = _make_dataset()
    cfg = PreprocessingConfig(imbalance_strategy=strategy, seed=42)  # type: ignore[arg-type]
    pipe = FittedPipeline(cfg, ["f_num1", "f_num2"], ["f_cat"])
    X_tr_res, y_tr_res = pipe.fit_transform_train(X_train, y_train)
    X_val_t = pipe.transform(X_val)

    assert len(X_val_t) == len(X_val)
    if strategy == "class_weights":
        assert pipe.class_weights_ is not None
        assert len(X_tr_res) == len(X_train)
    elif strategy in ("random_oversample", "smote"):
        assert len(X_tr_res) >= len(X_train)
        _, counts = np.unique(y_tr_res, return_counts=True)
        assert len(set(counts.tolist())) == 1
    elif strategy == "random_undersample":
        assert len(X_tr_res) <= len(X_train)
        _, counts = np.unique(y_tr_res, return_counts=True)
        assert len(set(counts.tolist())) == 1

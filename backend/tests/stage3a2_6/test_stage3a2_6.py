"""Tests for Stage 3A-2.6 group assignment determinism, Wilson CI, and cross-split validation."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import binomtest

from app.experiments.stage3a2_6_closing_gaps import (
    assign_groups,
    build_and_verify_group_split,
    verify_no_cross_split_exact_matches,
    wilson_interval,
)


def test_group_assignment_and_split_identical_across_reruns(tmp_path) -> None:
    """Group assignments and split indices are identical across reruns with same seed and delta."""
    rng = np.random.default_rng(123)
    rows = []
    cats = []
    for g in range(12):
        base = rng.normal(0.0, 2.0, size=6)
        for k in range(3):
            rows.append(base + k * 1e-4)
            cats.append("Normal" if g < 8 else "DoS")
    X = np.asarray(rows, dtype=np.float32)
    cats_arr = np.asarray(cats, dtype=str)

    g1 = assign_groups(X, method="quantized", delta=0.01)
    g2 = assign_groups(X, method="quantized", delta=0.01)
    np.testing.assert_array_equal(g1, g2)

    s1, gid1, stats1 = build_and_verify_group_split(
        cats_arr, X, method="quantized", delta=0.01, dataset_version="v1", seed=42, artifacts_dir=tmp_path, save=False
    )
    s2, gid2, stats2 = build_and_verify_group_split(
        cats_arr, X, method="quantized", delta=0.01, dataset_version="v1", seed=42, artifacts_dir=tmp_path, save=False
    )
    np.testing.assert_array_equal(gid1, gid2)
    assert s1.split_hash == s2.split_hash
    assert s1.train_indices == s2.train_indices
    assert s1.val_indices == s2.val_indices
    assert s1.test_indices == s2.test_indices
    assert stats1 == stats2

    # Also test nn_graph determinism
    ng1 = assign_groups(X, method="nn_graph", delta=0.01)
    ng2 = assign_groups(X, method="nn_graph", delta=0.01)
    np.testing.assert_array_equal(ng1, ng2)


def test_wilson_interval_matches_reference_values() -> None:
    """Wilson 95% confidence interval matches scipy.stats.binomtest(..., method='wilson')."""
    for k, n in ((5, 10), (0, 10), (2, 2), (4, 7), (288, 288)):
        res = wilson_interval(k, n)
        ref = binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
        assert res["recall"] == pytest.approx(k / n)
        assert res["ci_low"] == pytest.approx(ref.low, abs=1e-12)
        assert res["ci_high"] == pytest.approx(ref.high, abs=1e-12)

    # Zero support -> None
    res_empty = wilson_interval(0, 0)
    assert res_empty["recall"] is None
    assert res_empty["ci_low"] is None
    assert res_empty["ci_high"] is None


def test_cross_split_exact_match_check_reports_and_fails_on_leak(tmp_path) -> None:
    """Grouping method reports cross-split counts and fails if any exact match crosses partitions."""
    X_tr = np.array([[0.0, 0.0], [10.0, 10.0]], dtype=np.float32)
    X_va = np.array([[20.0, 20.0]], dtype=np.float32)
    X_te_clean = np.array([[30.0, 30.0]], dtype=np.float32)

    stats = verify_no_cross_split_exact_matches(X_tr, X_va, X_te_clean)
    assert stats["train_test_exact_matches"] == 0
    assert stats["train_val_exact_matches"] == 0
    assert stats["val_test_exact_matches"] == 0
    assert stats["train_test_1e_4_neighbors"] == 0

    # Inject an exact duplicate across train and test -> MUST raise AssertionError
    X_te_leaked = np.array([[0.0, 0.0], [30.0, 30.0]], dtype=np.float32)
    with pytest.raises(AssertionError, match="Cross-split exact matches detected"):
        verify_no_cross_split_exact_matches(X_tr, X_va, X_te_leaked)

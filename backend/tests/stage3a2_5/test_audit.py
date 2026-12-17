"""Tests for near-duplicate counter, group-aware split, and per-category metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.data.splits import SplitConfig
from app.experiments.stage3a2_5_audit import (
    assign_quantized_groups,
    build_group_aware_split,
    compute_per_category_metrics,
    count_near_duplicates,
)


def test_near_duplicate_counter_detects_exact_and_tolerance_pairs() -> None:
    """Constructed exact and near-duplicate pairs are counted accurately."""
    X_train = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [5.0, 5.0, 5.0, 5.0],
        ],
        dtype=np.float32,
    )
    X_test = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],     # exact match (dist = 0.0)
            [5.004, 5.0, 5.0, 5.0],   # near-duplicate (dist = 0.004 < 0.01)
            [2.0, 2.0, 2.0, 2.0],     # distinct point (dist > 3.0)
        ],
        dtype=np.float32,
    )
    res = count_near_duplicates(X_train, X_test, thresholds=(1e-3, 1e-2, 1e-1), primary_threshold=1e-2)
    assert res["exact_matches"] == 1
    assert res["exact_share"] == pytest.approx(1 / 3)
    assert res["primary_near_matches"] == 2
    assert res["primary_near_share"] == pytest.approx(2 / 3)
    assert res["near_duplicate_counts"]["0.001"] == 1
    assert res["near_duplicate_counts"]["0.01"] == 2


def test_group_aware_split_never_splits_duplicate_groups(tmp_path: Path) -> None:
    """Duplicate and near-duplicate groups never span train, val, and test partitions."""
    rng = np.random.default_rng(42)
    rows = []
    cats = []
    # Create 10 groups of Normal (each group has 4 near-identical rows) and 6 groups of DoS (4 rows each)
    for g in range(10):
        base = rng.normal(0.0, 2.0, size=6)
        for k in range(4):
            rows.append(base + (k * 1e-4))
            cats.append("Normal")
    for g in range(6):
        base = rng.normal(10.0, 2.0, size=6)
        for k in range(4):
            rows.append(base + (k * 1e-4))
            cats.append("DoS")

    X = np.asarray(rows, dtype=np.float32)
    cats_arr = np.asarray(cats, dtype=str)
    group_ids = assign_quantized_groups(X, delta=1e-2)

    cfg = SplitConfig(dataset_id="cic2017", seed=42)
    split_idx = build_group_aware_split(
        cats_arr,
        group_ids,
        cfg,
        dataset_version="test_v1",
        artifacts_dir=tmp_path,
        save=False,
    )

    tr_groups = set(group_ids[split_idx.train_indices].tolist())
    va_groups = set(group_ids[split_idx.val_indices].tolist())
    te_groups = set(group_ids[split_idx.test_indices].tolist())

    assert not (tr_groups & va_groups)
    assert not (tr_groups & te_groups)
    assert not (va_groups & te_groups)

    dup_check = count_near_duplicates(X[split_idx.train_indices], X[split_idx.test_indices], primary_threshold=1e-2)
    assert dup_check["exact_matches"] == 0
    assert dup_check["primary_near_matches"] == 0


def test_per_category_metrics_zero_support_returns_null_and_benign_excluded() -> None:
    """Zero-support categories return None (not 0.0); BENIGN excludes recall; <50 rows flagged high-variance."""
    cats = np.array(["Normal", "Normal", "Normal", "Normal", "DoS Hulk", "DoS Hulk", "Infiltration"])
    scores = np.array([0.1, 0.2, 0.8, 0.3, 0.9, 0.7, 0.6])

    rows = compute_per_category_metrics(
        cats,
        scores,
        threshold=0.5,
        expected_categories=["Normal", "DoS Hulk", "Infiltration", "Heartbleed"],
        high_variance_threshold=50,
    )
    by_cat = {r["category"]: r for r in rows}

    # Zero-support category MUST return None, never 0.0
    hb = by_cat["Heartbleed"]
    assert hb["support"] == 0
    assert hb["high_variance"] is True
    assert hb["recall"] is None
    assert hb["precision"] is None
    assert hb["f1"] is None
    assert hb["fpr"] is None

    # BENIGN/Normal excluded from recall
    norm = by_cat["Normal"]
    assert norm["support"] == 4
    assert norm["recall"] is None
    assert norm["fpr"] == pytest.approx(0.25)

    # Low-support attack (< 50) flagged as high-variance
    inf = by_cat["Infiltration"]
    assert inf["support"] == 1
    assert inf["high_variance"] is True
    assert inf["recall"] == pytest.approx(1.0)

    # DoS Hulk metrics against BENIGN false positives (TP=2, FP_benign=1)
    hulk = by_cat["DoS Hulk"]
    assert hulk["support"] == 2
    assert hulk["recall"] == pytest.approx(1.0)
    assert hulk["precision"] == pytest.approx(2.0 / 3.0)
    assert hulk["fpr"] == pytest.approx(0.25)

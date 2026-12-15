"""Tests for deterministic stratified splitting, rare-class warnings, and cross-split uniqueness."""

from __future__ import annotations

import pandas as pd
import pytest

from app.data.loader import _row_pair_hashes, load_unsw_nb15
from app.data.splits import SplitConfig, SplitIndex, build_split


def _make_synthetic_df() -> pd.DataFrame:
    rows = []
    # Common classes (plenty of rows)
    for i in range(60):
        rows.append({"f1": float(i), "f2": float(i * 2), "standard_category": "Normal"})
    for i in range(30):
        rows.append({"f1": float(100 + i), "f2": float(i), "standard_category": "DoS"})
    # Rare class with fewer rows than 3 splits
    for i in range(2):
        rows.append({"f1": float(1000 + i), "f2": float(i), "standard_category": "Heartbleed"})
    return pd.DataFrame(rows)


def test_split_determinism_and_seed_sensitivity(tmp_path) -> None:
    """Same seed/config yield identical indices; a different seed yields different indices."""
    df = _make_synthetic_df()
    cfg_a1 = SplitConfig(dataset_id="cic2017", seed=42)
    cfg_a2 = SplitConfig(dataset_id="cic2017", seed=42)
    cfg_b = SplitConfig(dataset_id="cic2017", seed=99)

    s_a1 = build_split(df, cfg_a1, dataset_version="v1", artifacts_dir=tmp_path, save=True)
    s_a2 = build_split(df, cfg_a2, dataset_version="v1", artifacts_dir=tmp_path, save=False)
    s_b = build_split(df, cfg_b, dataset_version="v1", artifacts_dir=tmp_path, save=False)

    assert s_a1.split_hash == s_a2.split_hash
    assert s_a1.train_indices == s_a2.train_indices
    assert s_a1.val_indices == s_a2.val_indices
    assert s_a1.test_indices == s_a2.test_indices
    assert s_a1.train_indices != s_b.train_indices

    saved_file = tmp_path / "splits" / f"{s_a1.split_hash}.json"
    assert saved_file.is_file()
    reloaded = SplitIndex.load(saved_file)
    assert reloaded.train_indices == s_a1.train_indices


def test_split_coverage_and_rare_category_warning(tmp_path) -> None:
    """Every category with >=3 rows appears in all 3 splits; <3 rows goes to train with warning."""
    df = _make_synthetic_df()
    cfg = SplitConfig(dataset_id="cic2017", seed=42)
    split_idx = build_split(df, cfg, dataset_version="v1", artifacts_dir=tmp_path, save=False)

    for cat in ("Normal", "DoS"):
        assert split_idx.per_split_counts["train"].get(cat, 0) >= 1
        assert split_idx.per_split_counts["val"].get(cat, 0) >= 1
        assert split_idx.per_split_counts["test"].get(cat, 0) >= 1

    # Heartbleed (2 rows < 3 splits) must be in train only and trigger a warning
    assert split_idx.per_split_counts["train"].get("Heartbleed", 0) == 2
    assert split_idx.per_split_counts["val"].get("Heartbleed", 0) == 0
    assert split_idx.per_split_counts["test"].get("Heartbleed", 0) == 0
    assert any("Heartbleed" in w for w in split_idx.warnings)


def test_no_duplicate_rows_across_splits_real_unsw(tmp_path) -> None:
    """After cleaning, train, val, and test have zero shared duplicate feature+label rows."""
    loaded = load_unsw_nb15(unsw_policy="official")
    cfg = SplitConfig(dataset_id="unsw_nb15", unsw_policy="official", seed=42)
    split_idx = build_split(loaded, cfg, artifacts_dir=tmp_path, save=False)

    # Disjoint row indices
    t_set = set(split_idx.train_indices)
    v_set = set(split_idx.val_indices)
    te_set = set(split_idx.test_indices)
    assert not (t_set & v_set)
    assert not (t_set & te_set)
    assert not (v_set & te_set)

    dedup_cols = loaded.feature_columns + ["standard_category"]
    tr_h = set(_row_pair_hashes(loaded.df.iloc[split_idx.train_indices], dedup_cols))
    va_h = set(_row_pair_hashes(loaded.df.iloc[split_idx.val_indices], dedup_cols))
    te_h = set(_row_pair_hashes(loaded.df.iloc[split_idx.test_indices], dedup_cols))
    assert not (tr_h & va_h)
    assert not (tr_h & te_h)
    assert not (va_h & te_h)


def test_split_config_rejects_invalid_ratios() -> None:
    with pytest.raises(ValueError, match="must equal 1.0"):
        SplitConfig(dataset_id="cic2017", train_ratio=0.5, val_ratio=0.2, test_ratio=0.2)

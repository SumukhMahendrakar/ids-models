"""Tests for dataset loading, manifest hash enforcement, cleaning, and UNSW overlap."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.data.loader import _row_pair_hashes, load_cic2017, load_unsw_nb15
from app.data.manifest import repo_root


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_tampered_raw_file_refuses_to_load(tmp_path: Path) -> None:
    """Altering one byte of a raw file must make the loader refuse to run and name the file."""
    real_root = repo_root()
    raw_dir = tmp_path / "datasets" / "raw" / "MachineLearningCVE"
    raw_dir.mkdir(parents=True)
    # Copy label maps so loader setup succeeds if reached
    maps_dst = tmp_path / "backend" / "app" / "data" / "label_maps"
    shutil.copytree(real_root / "backend" / "app" / "data" / "label_maps", maps_dst)

    sample_src = real_root / "datasets" / "raw" / "MachineLearningCVE" / "Monday-WorkingHours.pcap_ISCX.csv"
    sample_dst = raw_dir / "Monday-WorkingHours.pcap_ISCX.csv"
    with sample_src.open("rb") as src, sample_dst.open("wb") as dst:
        for _ in range(5):
            dst.write(src.readline())

    orig_sha = _sha256(sample_dst)
    orig_size = sample_dst.stat().st_size
    manifest_path = tmp_path / "datasets" / "manifest_raw.json"
    manifest_path.write_text(
        json.dumps(
            {
                "manifest_version": "1.0",
                "files": [
                    {
                        "path": "datasets/raw/MachineLearningCVE/Monday-WorkingHours.pcap_ISCX.csv",
                        "role": "cic_ids2017",
                        "sha256": orig_sha,
                        "size_bytes": orig_size,
                        "row_count": 4,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # Flip one byte while keeping identical file size
    data = bytearray(sample_dst.read_bytes())
    data[-2] = ord("X") if data[-2] != ord("X") else ord("Y")
    sample_dst.write_bytes(bytes(data))
    assert sample_dst.stat().st_size == orig_size

    with pytest.raises(ValueError, match="Monday-WorkingHours.pcap_ISCX.csv"):
        load_cic2017(root=tmp_path, manifest_path=manifest_path)


def test_cic_chunked_loader_cleaning_and_traceability() -> None:
    """Chunked CIC load strips headers, keeps source_file, replaces inf/negatives, and removes dups."""
    loaded = load_cic2017(chunksize=500, max_rows_per_file=1000)
    assert loaded.dataset_id == "cic2017"
    assert len(loaded.feature_columns) == 76
    assert "Destination Port" not in loaded.feature_columns
    assert "Label" not in loaded.feature_columns
    assert "source_file" in loaded.df.columns
    assert loaded.df["source_file"].nunique() == 8

    # All infinities and impossible negatives must have been converted to NaN
    num_vals = loaded.df[loaded.feature_columns].to_numpy(dtype=np.float64)
    assert not np.isinf(num_vals).any()
    assert not np.any(num_vals[~np.isnan(num_vals)] < 0)
    assert loaded.cleaning_report.raw_rows == 8000
    assert loaded.cleaning_report.final_rows <= 8000


def test_unsw_official_removes_train_test_overlap() -> None:
    """Under official policy, 4,247 overlapping rows are removed and zero test rows match train."""
    loaded = load_unsw_nb15(unsw_policy="official")
    assert loaded.dataset_id == "unsw_nb15"
    assert len(loaded.feature_columns) == 42
    for forbidden in ("id", "attack_cat", "label"):
        assert forbidden not in loaded.feature_columns

    assert loaded.cleaning_report.unsw_overlap_rows_removed == 4247
    assert len(loaded.cleaning_report.unsw_overlap_row_hashes) == 4247

    df = loaded.df
    dedup_cols = loaded.feature_columns + ["standard_category"]
    train_df = df[df["official_split"] == "train"]
    test_df = df[df["official_split"] == "test"]
    train_hashes = set(_row_pair_hashes(train_df, dedup_cols))
    test_hashes = set(_row_pair_hashes(test_df, dedup_cols))
    assert len(train_hashes & test_hashes) == 0


def test_unsw_merged_stratified_deduplicates_across_files() -> None:
    """Under merged_stratified policy, both UNSW files are combined and deduplicated together."""
    loaded = load_unsw_nb15(unsw_policy="merged_stratified")
    assert loaded.cleaning_report.raw_rows == 175341 + 82332
    assert loaded.cleaning_report.exact_duplicates_removed > 0
    dedup_cols = loaded.feature_columns + ["standard_category"]
    hashes = _row_pair_hashes(loaded.df, dedup_cols)
    assert len(hashes) == len(set(hashes))

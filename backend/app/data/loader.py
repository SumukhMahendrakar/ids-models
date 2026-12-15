"""Chunked, manifest-verified dataset loader and Phase 2 cleaning engine."""

from __future__ import annotations

import csv
import hashlib
import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from app.core.logging import get_logger, log_event
from app.data.manifest import load_manifest, repo_root, verify_manifest
from app.data.schema import (
    extract_cic_feature_columns,
    extract_unsw_feature_columns,
    load_label_map,
    map_label_strict,
    normalize_cic_header,
)
from app.data.splits import normalize_dataset_id

logger = get_logger(__name__)


@dataclass
class CleaningReport:
    """Audit counts for every cleaning and deduplication step."""

    raw_rows: int = 0
    final_rows: int = 0
    inf_replaced_by_col: dict[str, int] = field(default_factory=dict)
    negatives_replaced_by_col: dict[str, int] = field(default_factory=dict)
    exact_duplicates_removed: int = 0
    unsw_overlap_rows_removed: int = 0
    unsw_overlap_row_hashes: list[str] = field(default_factory=list)
    per_file_raw_rows: dict[str, int] = field(default_factory=dict)
    per_file_kept_rows: dict[str, int] = field(default_factory=dict)

    @property
    def total_inf_replaced(self) -> int:
        return sum(self.inf_replaced_by_col.values())

    @property
    def total_negatives_replaced(self) -> int:
        return sum(self.negatives_replaced_by_col.values())

    @property
    def total_rows_removed(self) -> int:
        return self.raw_rows - self.final_rows

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_rows": self.raw_rows,
            "final_rows": self.final_rows,
            "total_rows_removed": self.total_rows_removed,
            "exact_duplicates_removed": self.exact_duplicates_removed,
            "unsw_overlap_rows_removed": self.unsw_overlap_rows_removed,
            "unsw_overlap_hashes_count": len(self.unsw_overlap_row_hashes),
            "unsw_overlap_hashes_sample": self.unsw_overlap_row_hashes[:10],
            "total_inf_replaced": self.total_inf_replaced,
            "total_negatives_replaced": self.total_negatives_replaced,
            "inf_replaced_by_col": self.inf_replaced_by_col,
            "negatives_replaced_by_col": self.negatives_replaced_by_col,
            "per_file_raw_rows": self.per_file_raw_rows,
            "per_file_kept_rows": self.per_file_kept_rows,
        }


@dataclass
class LoadedDataset:
    """Cleaned dataset ready for deterministic splitting and training-only preprocessing."""

    dataset_id: str
    dataset_version: str
    df: pd.DataFrame
    feature_columns: list[str]
    numeric_columns: list[str]
    categorical_columns: list[str]
    cleaning_report: CleaningReport


def _dataset_version_from_entries(entries: list[dict[str, Any]]) -> str:
    joined = "|".join(sorted(f"{e['path']}:{e['sha256']}" for e in entries))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def _row_pair_hashes(df: pd.DataFrame, cols: list[str]) -> list[tuple[int, int]]:
    """Compute 128-bit pair hashes per row across feature+label columns."""
    mid = max(1, len(cols) // 2)
    h1 = pd.util.hash_pandas_object(df[cols[:mid]], index=False).to_numpy(dtype=np.uint64)
    h2 = pd.util.hash_pandas_object(df[cols[mid:]], index=False).to_numpy(dtype=np.uint64)
    return list(zip(h1.tolist(), h2.tolist()))


def _row_sha256_hex(df: pd.DataFrame, cols: list[str]) -> list[str]:
    """Compute canonical per-row SHA-256 hex strings for audit logging."""
    sub = df[cols]
    out: list[str] = []
    for tup in sub.itertuples(index=False, name=None):
        joined = "\x1f".join("NaN" if pd.isna(v) else repr(v) for v in tup)
        out.append(hashlib.sha256(joined.encode("utf-8")).hexdigest())
    return out


def _clean_numeric_infs_and_negatives(
    df: pd.DataFrame,
    numeric_cols: list[str],
    inf_counts: Counter[str],
    neg_counts: Counter[str],
) -> None:
    """Replace +inf/-inf and impossible negative values with NaN in place."""
    for col in numeric_cols:
        series = pd.to_numeric(df[col], errors="coerce")
        is_inf = np.isinf(series.to_numpy(dtype=np.float64, copy=False))
        n_inf = int(is_inf.sum())
        if n_inf > 0:
            inf_counts[col] += n_inf
            series = series.mask(is_inf, np.nan)

        arr = series.to_numpy(dtype=np.float64, copy=False)
        is_neg = (~np.isnan(arr)) & (arr < 0)
        n_neg = int(is_neg.sum())
        if n_neg > 0:
            neg_counts[col] += n_neg
            series = series.mask(is_neg, np.nan)

        df[col] = series.astype(np.float32)


def _map_labels_column(series: pd.Series, label_map: dict[str, str]) -> pd.Series:
    raw_unique = series.astype(str).unique().tolist()
    for lbl in raw_unique:
        map_label_strict(lbl, label_map)
    return series.astype(str).map(label_map)


def load_cic2017(
    *,
    root: Path | None = None,
    manifest_path: Path | None = None,
    chunksize: int = 100_000,
    max_rows_per_file: int | None = None,
) -> LoadedDataset:
    """Verify raw manifest and load CIC-IDS2017 in chunks with Phase 2 cleaning."""
    base = root or repo_root()
    m_path = manifest_path or (base / "datasets" / "manifest_raw.json")
    verified = verify_manifest(m_path, base)
    cic_entries = sorted(
        [e for e in verified if e["role"] == "cic_ids2017"],
        key=lambda e: e["path"],
    )
    if not cic_entries:
        raise ValueError("No cic_ids2017 entries found in manifest_raw.json")

    label_map = load_label_map("cic_ids2017", base)
    dataset_version = _dataset_version_from_entries(cic_entries)
    report = CleaningReport()
    inf_counts: Counter[str] = Counter()
    neg_counts: Counter[str] = Counter()

    seen_hashes: set[tuple[int, int]] = set()
    kept_chunks: list[pd.DataFrame] = []
    feature_cols: list[str] = []

    for entry in cic_entries:
        fpath = base / entry["path"]
        file_name = fpath.name
        with fpath.open("r", encoding="utf-8-sig", newline="") as handle:
            raw_hdr = next(csv.reader(handle))
        kept_cols, kept_indices, renames = normalize_cic_header(raw_hdr)
        if not feature_cols:
            feature_cols = extract_cic_feature_columns(kept_cols)
        if renames:
            log_event(
                logger,
                "cic_header_normalized",
                f"Stripped whitespace on {len(renames)} columns in {file_name}",
                file=file_name,
                rename_count=len(renames),
            )

        reader = pd.read_csv(
            fpath,
            encoding="utf-8-sig",
            header=0,
            usecols=kept_indices,
            chunksize=chunksize,
            nrows=max_rows_per_file,
            low_memory=False,
        )
        for chunk in reader:
            chunk.columns = kept_cols
            # Guard against any accidental repeated header rows
            if (chunk["Label"].astype(str) == "Label").any():
                chunk = chunk[chunk["Label"].astype(str) != "Label"].copy()

            n_raw = len(chunk)
            report.raw_rows += n_raw
            report.per_file_raw_rows[file_name] = report.per_file_raw_rows.get(file_name, 0) + n_raw

            raw_labels = chunk["Label"].astype(str)
            canonical_labels = _map_labels_column(raw_labels, label_map)

            feat_df = chunk[feature_cols].copy()
            _clean_numeric_infs_and_negatives(feat_df, feature_cols, inf_counts, neg_counts)

            feat_df["raw_label"] = raw_labels.values
            feat_df["standard_category"] = canonical_labels.values
            feat_df["binary_label"] = (canonical_labels.values != "Normal").astype(np.int8)
            feat_df["source_file"] = file_name

            dedup_cols = feature_cols + ["standard_category"]
            hashes = _row_pair_hashes(feat_df, dedup_cols)
            keep_mask = np.zeros(len(feat_df), dtype=bool)
            for idx, h in enumerate(hashes):
                if h not in seen_hashes:
                    seen_hashes.add(h)
                    keep_mask[idx] = True

            dups = int((~keep_mask).sum())
            report.exact_duplicates_removed += dups
            kept = feat_df.loc[keep_mask].copy()
            report.per_file_kept_rows[file_name] = (
                report.per_file_kept_rows.get(file_name, 0) + len(kept)
            )
            kept_chunks.append(kept)

    df = pd.concat(kept_chunks, ignore_index=True)
    for meta_col in ("raw_label", "standard_category", "source_file"):
        df[meta_col] = df[meta_col].astype("category")

    report.final_rows = len(df)
    report.inf_replaced_by_col = dict(sorted(inf_counts.items()))
    report.negatives_replaced_by_col = dict(sorted(neg_counts.items()))

    log_event(
        logger,
        "dataset_loaded",
        "Loaded and cleaned CIC-IDS2017",
        dataset_id="cic2017",
        dataset_version=dataset_version,
        raw_rows=report.raw_rows,
        final_rows=report.final_rows,
        exact_duplicates_removed=report.exact_duplicates_removed,
        total_inf_replaced=report.total_inf_replaced,
        total_negatives_replaced=report.total_negatives_replaced,
    )

    return LoadedDataset(
        dataset_id="cic2017",
        dataset_version=dataset_version,
        df=df,
        feature_columns=feature_cols,
        numeric_columns=list(feature_cols),
        categorical_columns=[],
        cleaning_report=report,
    )


def load_unsw_nb15(
    *,
    unsw_policy: Literal["official", "merged_stratified"] = "official",
    root: Path | None = None,
    manifest_path: Path | None = None,
    max_rows_per_file: int | None = None,
) -> LoadedDataset:
    """Verify raw manifest and load UNSW-NB15 according to split policy."""
    base = root or repo_root()
    m_path = manifest_path or (base / "datasets" / "manifest_raw.json")
    verified = verify_manifest(m_path, base)
    train_entry = next(e for e in verified if e["role"] == "unsw_nb15_train")
    test_entry = next(e for e in verified if e["role"] == "unsw_nb15_test")
    entries = [train_entry, test_entry]
    dataset_version = _dataset_version_from_entries(entries)

    label_map = load_label_map("unsw_nb15", base)
    report = CleaningReport()
    inf_counts: Counter[str] = Counter()
    neg_counts: Counter[str] = Counter()

    def _load_one(entry: dict[str, Any], split_tag: str) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
        fpath = base / entry["path"]
        raw_df = pd.read_csv(fpath, encoding="utf-8-sig", nrows=max_rows_per_file, low_memory=False)
        report.raw_rows += len(raw_df)
        report.per_file_raw_rows[fpath.name] = len(raw_df)

        feat_cols = extract_unsw_feature_columns(list(raw_df.columns))
        cat_cols = [c for c in feat_cols if raw_df[c].dtype == object or str(raw_df[c].dtype) == "string"]
        num_cols = [c for c in feat_cols if c not in cat_cols]

        raw_labels = raw_df["attack_cat"].astype(str)
        canonical_labels = _map_labels_column(raw_labels, label_map)

        clean_df = raw_df[feat_cols].copy()
        _clean_numeric_infs_and_negatives(clean_df, num_cols, inf_counts, neg_counts)
        for col in cat_cols:
            clean_df[col] = clean_df[col].astype(str)

        clean_df["raw_label"] = raw_labels.values
        clean_df["standard_category"] = canonical_labels.values
        clean_df["binary_label"] = (canonical_labels.values != "Normal").astype(np.int8)
        clean_df["source_file"] = fpath.name
        clean_df["official_split"] = split_tag
        return clean_df, feat_cols, num_cols, cat_cols

    train_df, feat_cols, num_cols, cat_cols = _load_one(train_entry, "train")
    test_df, _, _, _ = _load_one(test_entry, "test")

    dedup_cols = feat_cols + ["standard_category"]

    if unsw_policy == "official":
        # Deduplicate train first
        train_hashes = _row_pair_hashes(train_df, dedup_cols)
        seen_train: set[tuple[int, int]] = set()
        train_keep = np.zeros(len(train_df), dtype=bool)
        for i, h in enumerate(train_hashes):
            if h not in seen_train:
                seen_train.add(h)
                train_keep[i] = True
        report.exact_duplicates_removed += int((~train_keep).sum())
        train_clean = train_df.loc[train_keep].copy()

        # Identify test rows overlapping with train, log count + hashes, and remove them
        test_hashes = _row_pair_hashes(test_df, dedup_cols)
        overlap_mask = np.array([h in seen_train for h in test_hashes], dtype=bool)
        overlap_count = int(overlap_mask.sum())
        if overlap_count > 0:
            overlap_sha256 = _row_sha256_hex(test_df.loc[overlap_mask], dedup_cols)
            report.unsw_overlap_rows_removed = overlap_count
            report.unsw_overlap_row_hashes = overlap_sha256
            agg_hash = hashlib.sha256(",".join(sorted(overlap_sha256)).encode("utf-8")).hexdigest()
            log_event(
                logger,
                "unsw_official_overlap_removed",
                f"Removed {overlap_count} test rows overlapping training set under official policy",
                overlap_count=overlap_count,
                overlap_aggregate_sha256=agg_hash,
                sample_row_hashes=overlap_sha256[:10],
            )
        non_overlap_test = test_df.loc[~overlap_mask].copy()

        # Deduplicate remaining test rows
        rem_hashes = _row_pair_hashes(non_overlap_test, dedup_cols)
        seen_test: set[tuple[int, int]] = set()
        test_keep = np.zeros(len(non_overlap_test), dtype=bool)
        for i, h in enumerate(rem_hashes):
            if h not in seen_test:
                seen_test.add(h)
                test_keep[i] = True
        report.exact_duplicates_removed += int((~test_keep).sum())
        test_clean = non_overlap_test.loc[test_keep].copy()

        report.per_file_kept_rows[Path(train_entry["path"]).name] = len(train_clean)
        report.per_file_kept_rows[Path(test_entry["path"]).name] = len(test_clean)
        df = pd.concat([train_clean, test_clean], ignore_index=True)
    else:
        combined = pd.concat([train_df, test_df], ignore_index=True)
        comb_hashes = _row_pair_hashes(combined, dedup_cols)
        seen: set[tuple[int, int]] = set()
        keep_mask = np.zeros(len(combined), dtype=bool)
        for i, h in enumerate(comb_hashes):
            if h not in seen:
                seen.add(h)
                keep_mask[i] = True
        report.exact_duplicates_removed = int((~keep_mask).sum())
        df = combined.loc[keep_mask].copy()
        for fname, cnt in df["source_file"].value_counts().items():
            report.per_file_kept_rows[str(fname)] = int(cnt)

    report.final_rows = len(df)
    report.inf_replaced_by_col = dict(sorted(inf_counts.items()))
    report.negatives_replaced_by_col = dict(sorted(neg_counts.items()))

    log_event(
        logger,
        "dataset_loaded",
        "Loaded and cleaned UNSW-NB15",
        dataset_id="unsw_nb15",
        unsw_policy=unsw_policy,
        dataset_version=dataset_version,
        raw_rows=report.raw_rows,
        final_rows=report.final_rows,
        exact_duplicates_removed=report.exact_duplicates_removed,
        unsw_overlap_rows_removed=report.unsw_overlap_rows_removed,
    )

    return LoadedDataset(
        dataset_id="unsw_nb15",
        dataset_version=dataset_version,
        df=df,
        feature_columns=feat_cols,
        numeric_columns=num_cols,
        categorical_columns=cat_cols,
        cleaning_report=report,
    )


def load_dataset(
    dataset_id: str,
    *,
    unsw_policy: Literal["official", "merged_stratified"] = "official",
    root: Path | None = None,
    manifest_path: Path | None = None,
    chunksize: int = 100_000,
    max_rows_per_file: int | None = None,
) -> LoadedDataset:
    """Dispatch manifest-verified loading for cic2017 or unsw_nb15."""
    canonical = normalize_dataset_id(dataset_id)
    if canonical == "cic2017":
        return load_cic2017(
            root=root,
            manifest_path=manifest_path,
            chunksize=chunksize,
            max_rows_per_file=max_rows_per_file,
        )
    return load_unsw_nb15(
        unsw_policy=unsw_policy,
        root=root,
        manifest_path=manifest_path,
        max_rows_per_file=max_rows_per_file,
    )

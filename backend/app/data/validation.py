"""Chunked dataset profiling: missing / infinite / negative values, duplicates, constants, class distribution.

Everything is computed in a single streaming pass so multi-GB CIC-IDS2017 files stay within memory.
Profiling is descriptive only; it never mutates data and never fits anything (leakage-safe by construction).
"""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.data.dataset_mapping import detect_label_columns

MISSING_LABEL = "<missing>"
MAX_TRACKED_CLASSES = 500
CAT_CARDINALITY_CAP = 50


class DatasetValidationError(ValueError):
    pass


def _clean_columns(cols) -> tuple[list[str], bool]:
    stripped = [str(c).strip() for c in cols]
    return stripped, stripped != [str(c) for c in cols]


def profile_csv(path: Path, chunk_rows: int = 200_000) -> dict[str, Any]:
    try:
        reader = pd.read_csv(path, chunksize=chunk_rows, low_memory=False, encoding_errors="replace")
    except Exception as e:  # unreadable / not CSV
        raise DatasetValidationError(f"Could not parse file as CSV: {e}") from e

    stats: dict[str, dict[str, Any]] = {}
    labels: Counter = Counter()
    hashes: list[np.ndarray] = []
    n_rows, whitespace_stripped, label_cols = 0, False, {"label_column": None, "binary_column": None}
    columns: list[str] = []

    try:
        for i, chunk in enumerate(reader):
            chunk.columns, ws = _clean_columns(chunk.columns)
            if i == 0:
                columns, whitespace_stripped = list(chunk.columns), ws
                label_cols = detect_label_columns(columns)
                for c in columns:
                    stats[c] = dict(missing=0, inf=0, negative=0, finite=0, sum=0.0, min=math.inf, max=-math.inf,
                                    numeric=True, uniques=set())
            n_rows += len(chunk)
            hashes.append(pd.util.hash_pandas_object(chunk, index=False).to_numpy())
            for c in columns:
                s, col = stats[c], chunk[c]
                s["missing"] += int(col.isna().sum())
                if s["numeric"] and pd.api.types.is_numeric_dtype(col):
                    v = col.to_numpy(dtype="float64", na_value=np.nan)
                    isinf = np.isinf(v)
                    fin = v[np.isfinite(v)]
                    s["inf"] += int(isinf.sum())
                    s["negative"] += int((fin < 0).sum())
                    if fin.size:
                        s["finite"] += int(fin.size)
                        s["sum"] += float(fin.sum())
                        s["min"], s["max"] = min(s["min"], float(fin.min())), max(s["max"], float(fin.max()))
                else:
                    s["numeric"] = False
                if len(s["uniques"]) <= CAT_CARDINALITY_CAP:
                    s["uniques"].update(col.dropna().astype(str).unique().tolist()[: CAT_CARDINALITY_CAP + 1])
            lc = label_cols["label_column"]
            if lc:
                vc = chunk[lc].fillna(MISSING_LABEL).astype(str).str.strip().value_counts()
                for k, v in vc.items():
                    if k in labels or len(labels) < MAX_TRACKED_CLASSES:
                        labels[k] += int(v)
    except DatasetValidationError:
        raise
    except Exception as e:
        raise DatasetValidationError(f"Failed while reading CSV: {e}") from e

    if n_rows == 0 or not columns:
        raise DatasetValidationError("CSV contains no data rows")
    if len(columns) < 2:
        raise DatasetValidationError("CSV must contain at least 2 columns (features and a label)")

    n_dupes = n_rows - int(np.unique(np.concatenate(hashes)).size)  # hash-based; 64-bit collisions negligible

    col_profiles, constants, warnings = [], [], []
    for c in columns:
        s = stats[c]
        is_num = s["numeric"] and s["finite"] > 0
        constant = (is_num and s["min"] == s["max"]) or (not is_num and len(s["uniques"]) <= 1)
        if constant:
            constants.append(c)
        col_profiles.append({
            "name": c,
            "kind": "numeric" if is_num else "categorical",
            "missing": s["missing"], "inf": s["inf"], "negative": s["negative"],
            "min": s["min"] if is_num else None, "max": s["max"] if is_num else None,
            "mean": (s["sum"] / s["finite"]) if is_num else None,
            "n_unique": None if is_num else min(len(s["uniques"]), CAT_CARDINALITY_CAP + 1),
            "constant": bool(constant),
        })

    lc = label_cols["label_column"]
    if not lc:
        warnings.append("No label column detected (looked for: label, class, attack_cat, ...). Set one before experiments.")
    if whitespace_stripped:
        warnings.append("Column names had leading/trailing whitespace (common in CIC-IDS2017); trimmed in the profile.")
    n_missing = sum(c["missing"] for c in col_profiles)
    n_inf = sum(c["inf"] for c in col_profiles)
    if n_inf:
        warnings.append(f"{n_inf} infinite values found; they must be handled in the Phase 2 cleaning pipeline.")
    if n_missing:
        warnings.append(f"{n_missing} missing values found.")
    if n_dupes:
        warnings.append(f"{n_dupes} duplicate rows ({n_dupes / n_rows:.2%}).")

    return {
        "n_rows": n_rows, "n_cols": len(columns),
        "label_column": lc, "binary_column": label_cols["binary_column"],
        "class_distribution": dict(labels.most_common()) if lc else {},
        "duplicates": n_dupes, "missing_total": n_missing, "inf_total": n_inf,
        "constant_features": constants,
        "n_numeric": sum(c["kind"] == "numeric" for c in col_profiles),
        "n_categorical": sum(c["kind"] == "categorical" for c in col_profiles),
        "columns": col_profiles, "warnings": warnings,
    }


def preview_csv(path: Path, n: int) -> dict[str, Any]:
    df = pd.read_csv(path, nrows=n, low_memory=False, encoding_errors="replace")
    df.columns, _ = _clean_columns(df.columns)
    df = df.replace([np.inf, -np.inf], np.nan).astype(object)
    df = df.where(df.notna(), None)  # NaN/inf -> null so the payload is valid JSON
    return {"columns": list(df.columns), "rows": df.values.tolist()}

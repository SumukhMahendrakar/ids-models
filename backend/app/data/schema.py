"""Strict label maps, column normalization, and common feature space helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.app.data.manifest import repo_root
from backend.app.data.yaml_utils import load_yaml_file

# Columns that must never enter model feature matrices.
FORBIDDEN_IDENTIFIER_COLS = frozenset(
    {
        "id",
        "srcip",
        "dstip",
        "sport",
        "dsport",
        "Destination Port",
        "Stime",
        "Ltime",
        "Label",
        "label",
        "attack_cat",
    }
)


def load_label_map(dataset_name: str, root: Path | None = None) -> dict[str, str]:
    """Load an explicit strict label map for 'cic_ids2017' or 'unsw_nb15'."""
    base = root or repo_root()
    map_files = {
        "cic_ids2017": base / "backend" / "app" / "data" / "label_maps" / "cic2017_map.yaml",
        "unsw_nb15": base / "backend" / "app" / "data" / "label_maps" / "unsw_map.yaml",
    }
    if dataset_name not in map_files:
        raise ValueError(f"Unsupported dataset_name for label map: {dataset_name!r}")
    data = load_yaml_file(map_files[dataset_name])
    labels = data.get("labels")
    if not isinstance(labels, dict) or not labels:
        raise ValueError(f"Invalid label map in {map_files[dataset_name]}")
    return {str(k): str(v) for k, v in labels.items()}


def map_label_strict(raw_label: str, label_map: dict[str, str]) -> str:
    """Map an exact raw label string strictly; raise KeyError if unmapped."""
    if raw_label not in label_map:
        raise KeyError(
            f"Unmapped label encountered: {raw_label!r} (bytes={raw_label.encode('utf-8', errors='replace')!r})"
        )
    return label_map[raw_label]


def load_common_features(root: Path | None = None) -> dict[str, Any]:
    """Load backend/app/data/common_features.yaml."""
    base = root or repo_root()
    return load_yaml_file(base / "backend" / "app" / "data" / "common_features.yaml")


def normalize_cic_header(raw_columns: list[str]) -> tuple[list[str], list[int], list[dict[str, str]]]:
    """Strip whitespace from CIC headers and identify duplicate columns to drop.

    Returns:
        (kept_columns, kept_indices, rename_records)
    """
    seen: set[str] = set()
    kept_cols: list[str] = []
    kept_indices: list[int] = []
    renames: list[dict[str, str]] = []

    for idx, raw_col in enumerate(raw_columns):
        stripped = raw_col.strip()
        if raw_col != stripped:
            renames.append({"raw": raw_col, "stripped": stripped})
        if stripped in seen:
            # CIC-IDS2017 contains a redundant second 'Fwd Header Length' at col 55.
            continue
        seen.add(stripped)
        kept_cols.append(stripped)
        kept_indices.append(idx)
    return kept_cols, kept_indices, renames


def extract_unsw_feature_columns(header: list[str]) -> list[str]:
    """Return UNSW feature columns excluding IDs, labels, ports, IPs, and timestamps."""
    return [col for col in header if col not in FORBIDDEN_IDENTIFIER_COLS]


def extract_cic_feature_columns(stripped_unique_header: list[str]) -> list[str]:
    """Return CIC feature columns excluding ports and label."""
    return [col for col in stripped_unique_header if col not in FORBIDDEN_IDENTIFIER_COLS]

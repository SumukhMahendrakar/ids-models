"""Streaming dataset profiler tied to datasets/manifest_raw.json."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.app.data.manifest import load_manifest, repo_root, verify_manifest
from backend.app.data.schema import (
    extract_cic_feature_columns,
    extract_unsw_feature_columns,
    load_common_features,
    load_label_map,
    map_label_strict,
    normalize_cic_header,
)


class RunningStats:
    """Streaming Welford accumulator for numeric feature statistics."""

    def __init__(self) -> None:
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.min_val: float | None = None
        self.max_val: float | None = None
        self.neg_count = 0

    def update(self, value: float) -> None:
        if value < 0:
            self.neg_count += 1
        self.count += 1
        if self.min_val is None or value < self.min_val:
            self.min_val = value
        if self.max_val is None or value > self.max_val:
            self.max_val = value
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)

    def to_dict(self) -> dict[str, Any]:
        std = math.sqrt(self.m2 / self.count) if self.count > 0 else 0.0
        return {
            "count": self.count,
            "min": self.min_val,
            "max": self.max_val,
            "mean": round(self.mean, 6),
            "std": round(std, 6),
            "negative_count": self.neg_count,
        }


def _compute_common_values(dataset_key: str, col_val: dict[str, float]) -> dict[str, float]:
    if dataset_key == "cic_ids2017":
        dur_us = col_val["Flow Duration"]
        dur_s = dur_us * 1e-6
        spkts = col_val["Total Fwd Packets"]
        dpkts = col_val["Total Backward Packets"]
        sbytes = col_val["Total Length of Fwd Packets"]
        dbytes = col_val["Total Length of Bwd Packets"]
        return {
            "duration_s": dur_s,
            "fwd_packets": spkts,
            "bwd_packets": dpkts,
            "fwd_bytes": sbytes,
            "bwd_bytes": dbytes,
            "fwd_pkt_len_mean": col_val["Fwd Packet Length Mean"],
            "bwd_pkt_len_mean": col_val["Bwd Packet Length Mean"],
            "fwd_iat_mean_s": col_val["Fwd IAT Mean"] * 1e-6,
            "bwd_iat_mean_s": col_val["Bwd IAT Mean"] * 1e-6,
            "flow_pkt_rate_per_s": (spkts + dpkts) / dur_s if dur_s > 0 else 0.0,
            "flow_byte_rate_per_s": (sbytes + dbytes) / dur_s if dur_s > 0 else 0.0,
        }
    dur_s = col_val["dur"]
    spkts = col_val["spkts"]
    dpkts = col_val["dpkts"]
    sbytes = col_val["sbytes"]
    dbytes = col_val["dbytes"]
    return {
        "duration_s": dur_s,
        "fwd_packets": spkts,
        "bwd_packets": dpkts,
        "fwd_bytes": sbytes,
        "bwd_bytes": dbytes,
        "fwd_pkt_len_mean": col_val["smean"],
        "bwd_pkt_len_mean": col_val["dmean"],
        "fwd_iat_mean_s": col_val["sinpkt"] * 1e-3,
        "bwd_iat_mean_s": col_val["dinpkt"] * 1e-3,
        "flow_pkt_rate_per_s": (spkts + dpkts) / dur_s if dur_s > 0 else 0.0,
        "flow_byte_rate_per_s": (sbytes + dbytes) / dur_s if dur_s > 0 else 0.0,
    }


def _profile_cic(entries: list[dict[str, Any]], root: Path) -> dict[str, Any]:
    label_map = load_label_map("cic_ids2017", root)
    common_spec = load_common_features(root)
    feature_names = [f["name"] for f in common_spec["features"]]
    stats = {name: RunningStats() for name in feature_names}
    needed_cols = {c for f in common_spec["features"] for c in f["cic_ids2017"]["columns"]}

    raw_label_counts: Counter[str] = Counter()
    mapped_label_counts: Counter[str] = Counter()
    total_rows = 0
    kept_header: list[str] | None = None
    feature_cols: list[str] = []

    for entry in entries:
        fpath = root / entry["path"]
        with fpath.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            raw_hdr = next(reader)
            cols, kept_idx, _ = normalize_cic_header(raw_hdr)
            if kept_header is None:
                kept_header = cols
                feature_cols = extract_cic_feature_columns(cols)
            col_pos = {cols[j]: kept_idx[j] for j in range(len(cols))}
            label_pos = col_pos["Label"]
            needed_pos = {c: col_pos[c] for c in needed_cols}

            for row in reader:
                if not row or row == raw_hdr:
                    continue
                total_rows += 1
                raw_lbl = row[label_pos]
                mapped_lbl = map_label_strict(raw_lbl, label_map)
                raw_label_counts[raw_lbl] += 1
                mapped_label_counts[mapped_lbl] += 1

                vals = {c: float(row[p]) for c, p in needed_pos.items()}
                common_vals = _compute_common_values("cic_ids2017", vals)
                for fname, fval in common_vals.items():
                    stats[fname].update(fval)

    return {
        "dataset": "cic_ids2017_combined",
        "source_files": entries,
        "row_count": total_rows,
        "cleaned_column_count": len(kept_header or []),
        "model_feature_count": len(feature_cols),
        "excluded_columns": sorted(set(kept_header or []) - set(feature_cols)),
        "label_counts_raw": dict(sorted(raw_label_counts.items())),
        "label_counts_canonical": dict(sorted(mapped_label_counts.items())),
        "common_feature_stats": {k: v.to_dict() for k, v in stats.items()},
    }


def _profile_unsw(entry: dict[str, Any], name: str, root: Path) -> dict[str, Any]:
    label_map = load_label_map("unsw_nb15", root)
    common_spec = load_common_features(root)
    feature_names = [f["name"] for f in common_spec["features"]]
    stats = {fname: RunningStats() for fname in feature_names}
    needed_cols = {c for f in common_spec["features"] for c in f["unsw_nb15"]["columns"]}

    raw_label_counts: Counter[str] = Counter()
    mapped_label_counts: Counter[str] = Counter()
    total_rows = 0

    fpath = root / entry["path"]
    with fpath.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        feature_cols = extract_unsw_feature_columns(header)
        col_pos = {c: i for i, c in enumerate(header)}
        ac_pos = col_pos["attack_cat"]
        needed_pos = {c: col_pos[c] for c in needed_cols}

        for row in reader:
            if not row or row == header:
                continue
            total_rows += 1
            raw_lbl = row[ac_pos]
            mapped_lbl = map_label_strict(raw_lbl, label_map)
            raw_label_counts[raw_lbl] += 1
            mapped_label_counts[mapped_lbl] += 1

            vals = {c: float(row[p]) for c, p in needed_pos.items()}
            common_vals = _compute_common_values("unsw_nb15", vals)
            for fname, fval in common_vals.items():
                stats[fname].update(fval)

    return {
        "dataset": name,
        "source_files": [entry],
        "row_count": total_rows,
        "cleaned_column_count": len(header),
        "model_feature_count": len(feature_cols),
        "excluded_columns": sorted(set(header) - set(feature_cols)),
        "label_counts_raw": dict(sorted(raw_label_counts.items())),
        "label_counts_canonical": dict(sorted(mapped_label_counts.items())),
        "common_feature_stats": {k: v.to_dict() for k, v in stats.items()},
    }


def build_combined_profile(output_path: Path | None = None, root: Path | None = None) -> dict[str, Any]:
    """Verify raw manifest hashes and produce the Stage 0 combined dataset profile."""
    base = root or repo_root()
    manifest_file = base / "datasets" / "manifest_raw.json"
    manifest = load_manifest(manifest_file)
    entries = verify_manifest(manifest_file, base)

    cic_entries = [e for e in entries if e["role"] == "cic_ids2017"]
    unsw_train_entry = next(e for e in entries if e["role"] == "unsw_nb15_train")
    unsw_test_entry = next(e for e in entries if e["role"] == "unsw_nb15_test")

    profile = {
        "profile_version": "1.0",
        "stage": "stage0",
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "manifest_ref": "datasets/manifest_raw.json",
        "manifest_captured_at": manifest["captured_at"],
        "datasets": {
            "cic_ids2017_combined": _profile_cic(cic_entries, base),
            "unsw_nb15_train": _profile_unsw(unsw_train_entry, "unsw_nb15_train", base),
            "unsw_nb15_test": _profile_unsw(unsw_test_entry, "unsw_nb15_test", base),
        },
    }

    target = output_path or (base / "datasets" / "profiles" / "stage0_combined_profile.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    return profile


if __name__ == "__main__":
    result = build_combined_profile()
    for ds_name, ds_prof in result["datasets"].items():
        print(f"{ds_name}: rows={ds_prof['row_count']}, features={ds_prof['model_feature_count']}")

"""Stratified split configuration, deterministic index builder, and persistence."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.logging import get_logger, log_event
from app.data.manifest import repo_root

if TYPE_CHECKING:
    from app.data.loader import LoadedDataset

logger = get_logger(__name__)


def normalize_dataset_id(value: str) -> str:
    """Normalize dataset identifier aliases to canonical Stage 3A-1 IDs."""
    aliases = {
        "cic2017": "cic2017",
        "cic_ids2017": "cic2017",
        "cic-ids2017": "cic2017",
        "unsw": "unsw_nb15",
        "unsw_nb15": "unsw_nb15",
        "unsw-nb15": "unsw_nb15",
    }
    key = value.strip().lower()
    if key not in aliases:
        raise ValueError(f"Unsupported dataset_id: {value!r}")
    return aliases[key]


def _canonical_json(obj: Any) -> str:
    def _norm(val: Any) -> Any:
        if isinstance(val, dict):
            return {str(k): _norm(v) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))}
        if isinstance(val, (list, tuple)):
            return [_norm(v) for v in val]
        if isinstance(val, float):
            return float(f"{val:.12g}")
        return val

    return json.dumps(_norm(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


class SplitConfig(BaseModel):
    """Pydantic configuration for reproducible dataset splitting."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str = "cic2017"
    unsw_policy: Literal["official", "merged_stratified"] = "official"
    train_ratio: float = Field(default=0.6, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.2, gt=0.0, lt=1.0)
    test_ratio: float = Field(default=0.2, gt=0.0, lt=1.0)
    seed: int = 42
    stratify_by: str = "standard_category"

    @field_validator("dataset_id")
    @classmethod
    def _validate_dataset_id(cls, value: str) -> str:
        return normalize_dataset_id(value)

    @model_validator(mode="after")
    def _validate_ratios(self) -> "SplitConfig":
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"train_ratio + val_ratio + test_ratio must equal 1.0, got {total:.6f}"
            )
        return self


class SplitIndex(BaseModel):
    """Saved row-index split referencing a manifest-verified dataset version."""

    model_config = ConfigDict(extra="forbid")

    split_hash: str
    dataset_id: str
    dataset_version: str
    config: SplitConfig
    train_indices: list[int]
    val_indices: list[int]
    test_indices: list[int]
    per_split_counts: dict[str, dict[str, int]]
    warnings: list[str] = Field(default_factory=list)

    def save(self, artifacts_dir: Path | None = None) -> Path:
        """Persist SplitIndex JSON under artifacts/splits/<split_hash>.json."""
        base = artifacts_dir or (repo_root() / "artifacts")
        out_path = base / "splits" / f"{self.split_hash}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: Path) -> "SplitIndex":
        """Load SplitIndex JSON from disk."""
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


def compute_split_hash(config: SplitConfig, dataset_version: str) -> str:
    """Compute deterministic SHA-256 of SplitConfig plus dataset_version."""
    payload = {"config": config.model_dump(mode="json"), "dataset_version": dataset_version}
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _allocate_counts(total: int, ratios: list[float]) -> list[int]:
    """Allocate integer counts >= 1 per split using largest-remainder rounding."""
    k = len(ratios)
    if total < k:
        raise ValueError(f"Cannot allocate at least 1 row to {k} splits when total={total}")
    counts = [1] * k
    remaining = total - k
    if remaining == 0:
        return counts
    raw = [remaining * r for r in ratios]
    floors = [int(x) for x in raw]
    for i in range(k):
        counts[i] += floors[i]
    leftover = remaining - sum(floors)
    remainders = sorted(range(k), key=lambda i: (raw[i] - floors[i], -i), reverse=True)
    for i in remainders[:leftover]:
        counts[i] += 1
    return counts


def _stratify_groups(
    indices_by_cat: dict[str, list[int]],
    split_names: list[str],
    ratios: list[float],
    seed: int,
) -> tuple[dict[str, list[int]], list[str]]:
    rng = np.random.Generator(np.random.PCG64(seed))
    allocated: dict[str, list[int]] = {name: [] for name in split_names}
    warnings: list[str] = []
    num_splits = len(split_names)

    for cat in sorted(indices_by_cat.keys()):
        cat_indices = np.array(indices_by_cat[cat], dtype=np.int64)
        rng.shuffle(cat_indices)
        n = len(cat_indices)
        if n < num_splits:
            allocated["train"].extend(cat_indices.tolist())
            msg = (
                f"Category {cat!r} has {n} row(s), fewer than {num_splits} splits; "
                "placed in train split only."
            )
            warnings.append(msg)
            log_event(
                logger,
                "split_rare_category_warning",
                msg,
                level=logging.WARNING,
                category=cat,
                row_count=n,
                num_splits=num_splits,
            )
            continue

        counts = _allocate_counts(n, ratios)
        cursor = 0
        for s_name, cnt in zip(split_names, counts):
            allocated[s_name].extend(cat_indices[cursor : cursor + cnt].tolist())
            cursor += cnt

    for s_name in split_names:
        allocated[s_name].sort()
    return allocated, warnings


def build_split(
    dataset: "LoadedDataset | pd.DataFrame",
    config: SplitConfig,
    *,
    dataset_version: str | None = None,
    artifacts_dir: Path | None = None,
    save: bool = True,
) -> SplitIndex:
    """Build deterministic stratified SplitIndex storing row indices only."""
    if isinstance(dataset, pd.DataFrame):
        df = dataset
        ds_version = dataset_version or "dataframe-ad-hoc"
    else:
        df = dataset.df
        ds_version = dataset_version or dataset.dataset_version

    if config.stratify_by not in df.columns:
        raise KeyError(f"Stratify column {config.stratify_by!r} not found in dataset columns")

    strat_series = df[config.stratify_by].astype(str)

    if config.dataset_id == "unsw_nb15" and config.unsw_policy == "official":
        if "official_split" not in df.columns:
            raise KeyError("UNSW official policy requires 'official_split' metadata column")
        official = df["official_split"].astype(str)
        train_pool_mask = official == "train"
        test_indices = sorted(int(i) for i in df.index[official == "test"].tolist())

        groups: dict[str, list[int]] = {}
        for idx, cat in zip(df.index[train_pool_mask].tolist(), strat_series[train_pool_mask].tolist()):
            groups.setdefault(cat, []).append(int(idx))

        tv_sum = config.train_ratio + config.val_ratio
        tv_ratios = [config.train_ratio / tv_sum, config.val_ratio / tv_sum]
        alloc, warnings = _stratify_groups(groups, ["train", "val"], tv_ratios, config.seed)
        train_indices = alloc["train"]
        val_indices = alloc["val"]
    else:
        groups = {}
        for idx, cat in zip(df.index.tolist(), strat_series.tolist()):
            groups.setdefault(cat, []).append(int(idx))

        ratios = [config.train_ratio, config.val_ratio, config.test_ratio]
        alloc, warnings = _stratify_groups(groups, ["train", "val", "test"], ratios, config.seed)
        train_indices = alloc["train"]
        val_indices = alloc["val"]
        test_indices = alloc["test"]

    def _counts_for(idxs: list[int]) -> dict[str, int]:
        if not idxs:
            return {}
        vc = strat_series.iloc[idxs].value_counts()
        return {str(k): int(v) for k, v in sorted(vc.items(), key=lambda kv: str(kv[0]))}

    per_split_counts = {
        "train": _counts_for(train_indices),
        "val": _counts_for(val_indices),
        "test": _counts_for(test_indices),
    }

    split_hash = compute_split_hash(config, ds_version)
    split_index = SplitIndex(
        split_hash=split_hash,
        dataset_id=config.dataset_id,
        dataset_version=ds_version,
        config=config,
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices,
        per_split_counts=per_split_counts,
        warnings=warnings,
    )
    if save:
        saved_path = split_index.save(artifacts_dir)
        log_event(
            logger,
            "split_saved",
            f"Saved SplitIndex to {saved_path}",
            split_hash=split_hash,
            dataset_id=config.dataset_id,
            train_rows=len(train_indices),
            val_rows=len(val_indices),
            test_rows=len(test_indices),
        )
    return split_index

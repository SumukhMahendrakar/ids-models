"""Persistent cache of fully prepared experiment matrices.

Why: with ~2M rows, preprocessing is the slowest step and must not be repeated per model. All models that share a
(dataset, preprocessing-config, seed) key load byte-identical train/val/test matrices, which is also what makes the
model comparison fair and reproducible. The key includes the dataset content hash, so a new upload never reuses it.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np

from app.core.config import Settings
from app.core.database import Dataset
from app.data.dataset_mapping import DatasetAdapter
from app.data.frame_cache import get_frame
from app.data.preprocessing import PreparedData, PreprocessingConfig, prepare_experiment

log = logging.getLogger(__name__)
_ARRAYS = ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test", "cat_val", "cat_test")


def store_key(d: Dataset, cfg: PreprocessingConfig) -> str:
    return f"ds{d.id}_{d.sha256[:8]}_{cfg.config_hash()}"


def _paths(settings: Settings, d: Dataset, cfg: PreprocessingConfig) -> tuple[Path, Path]:
    return (settings.artifacts_dir / "prepared" / store_key(d, cfg),
            settings.artifacts_dir / "preprocessing" / f"ds{d.id}_{cfg.config_hash()}.joblib")


def save(prep: PreparedData, d: Dataset, cfg: PreprocessingConfig, settings: Settings) -> None:
    folder, pipe_path = _paths(settings, d, cfg)
    folder.mkdir(parents=True, exist_ok=True)
    pipe_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "arrays.npz", **{k: getattr(prep, k) for k in _ARRAYS})
    (folder / "meta.json").write_text(json.dumps({"classes": prep.classes, "class_weight": prep.class_weight, "report": prep.report}))
    joblib.dump({"pipeline": prep.pipeline, "config": cfg.model_dump(), "classes": prep.classes}, pipe_path)
    (folder / "COMPLETE").write_text("ok")  # written last: a crash mid-save never yields a half-written cache hit


def load(d: Dataset, cfg: PreprocessingConfig, settings: Settings) -> PreparedData | None:
    folder, pipe_path = _paths(settings, d, cfg)
    if not (folder / "COMPLETE").exists():
        return None
    z = np.load(folder / "arrays.npz", allow_pickle=True)
    meta = json.loads((folder / "meta.json").read_text())
    cw = {int(k): v for k, v in meta["class_weight"].items()} if meta["class_weight"] else None
    pipe = joblib.load(pipe_path)["pipeline"] if pipe_path.exists() else None
    return PreparedData(**{k: z[k] for k in _ARRAYS}, classes=meta["classes"], pipeline=pipe, class_weight=cw,
                        split_indices={}, report=meta["report"])


def get_or_prepare(d: Dataset, adapter: DatasetAdapter, cfg: PreprocessingConfig, settings: Settings,
                   binary_col: str | None, progress=None, force: bool = False) -> tuple[PreparedData, bool]:
    """Return (prepared data, was_cached)."""
    if not force:
        hit = load(d, cfg, settings)
        if hit is not None:
            if progress:
                progress("loaded prepared data from cache", 0.35)
            return hit, True
    df = get_frame(d, settings, cfg.max_rows, cfg.seed, progress)
    prep = prepare_experiment(df, adapter, cfg, d.label_column, binary_col, progress=progress)
    save(prep, d, cfg, settings)
    return prep, False

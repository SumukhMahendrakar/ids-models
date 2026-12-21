"""File-based storage: every dataset and experiment is one readable JSON file. No database.

    results/datasets/<id>.json        dataset metadata + profile
    results/experiments/<id>.json     configuration, status, metrics, timings of one run
    results/logs/<id>.jsonl           that run's log
    results/models/, results/pipelines/   trained models and fitted preprocessing
    results/summary.csv               one row per completed run (open it in Excel)

Records are loaded once at start-up and written through on every change (atomic: temp file + rename), so the files on
disk are always complete and the app stays fast. Paths inside records are stored RELATIVE to the project folder, so a
cloned copy works on another machine. One process owns the folder (a single local research tool).
"""
from __future__ import annotations

import csv
import io
import json
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path

from app.core.config import Settings


def now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class Dataset:
    id: int = 0
    name: str = ""
    version: int = 1
    source: str = ""
    description: str = ""
    original_filename: str = ""
    stored_path: str = ""            # absolute in memory, relative to the project folder on disk
    sha256: str = ""
    size_bytes: int = 0
    n_rows: int = 0
    n_cols: int = 0
    label_column: str | None = None
    status: str = "profiled"
    error: str | None = None
    profile_data: dict = field(default_factory=dict)
    created_at: datetime = field(default_factory=now)

    def profile(self) -> dict:
        return self.profile_data


@dataclass
class Experiment:
    name: str = ""
    experiment_type: str = "closed_set"   # closed_set | loaco | cross_dataset | hybrid | ablation
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    status: str = "queued"
    dataset_id: int | None = None
    model_name: str | None = None
    seed: int | None = None
    family: str | None = None             # traditional | deep | anomaly
    stage: str | None = None
    progress: float = 0.0
    error: str | None = None
    artifact_path: str | None = None      # absolute in memory, relative on disk
    duration_s: float | None = None
    parent_id: str | None = None          # set when reproduced from another run
    config: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    created_at: datetime = field(default_factory=now)
    updated_at: datetime = field(default_factory=now)


_DS_KEYS = {"profile_data": "profile"}
_EXP_KEYS = {"experiment_type": "type", "model_name": "model"}
_PATHS = {"stored_path", "artifact_path"}


class Store:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.root = settings.results_dir
        self._lock = threading.RLock()
        if not settings.read_only:
            settings.ensure_dirs()
        self._stamp: tuple = ()
        self._reload()

    def _reload(self) -> None:
        self._ds: dict[int, Dataset] = {d.id: d for d in self._load_all("datasets", Dataset, _DS_KEYS)}
        self._exp: dict[str, Experiment] = {e.id: e for e in self._load_all("experiments", Experiment, _EXP_KEYS)}

    def _fresh(self) -> None:
        """Read-only viewers re-read the folder when another process has changed it (cheap: two directory stats)."""
        if not self.settings.read_only:
            return
        stamp = tuple((p.stat().st_mtime_ns if p.exists() else 0) for p in (self.root / "datasets", self.root / "experiments", self.root / "summary.csv"))
        if stamp != self._stamp:
            with self._lock:
                self._reload()
                self._stamp = stamp

    # ------------------------------------------------------------ (de)serialisation
    def _rel(self, p: str | None) -> str | None:
        if not p:
            return p
        try:
            return Path(p).resolve().relative_to(self.settings.data_dir.resolve()).as_posix()
        except ValueError:
            return str(p)                                  # outside the project folder: keep as given

    def _abs(self, p: str | None) -> str | None:
        return p if not p or Path(p).is_absolute() else str(self.settings.data_dir / p)

    def _to_json(self, obj, rename: dict) -> dict:
        out = {}
        for f in fields(obj):
            v = getattr(obj, f.name)
            if isinstance(v, datetime):
                v = v.isoformat()
            elif f.name in _PATHS:
                v = self._rel(v)
            out[rename.get(f.name, f.name)] = v
        return out

    def _from_json(self, cls, d: dict, rename: dict):
        back = {v: k for k, v in rename.items()}
        kw = {}
        names = {f.name for f in fields(cls)}
        for k, v in d.items():
            k = back.get(k, k)
            if k not in names:
                continue
            if k in ("created_at", "updated_at") and isinstance(v, str):
                v = datetime.fromisoformat(v)
            elif k in _PATHS:
                v = self._abs(v)
            kw[k] = v
        return cls(**kw)

    def _load_all(self, sub: str, cls, rename: dict) -> list:
        out = []
        for p in sorted((self.root / sub).glob("*.json")):
            try:
                out.append(self._from_json(cls, json.loads(p.read_text(encoding="utf-8")), rename))
            except (json.JSONDecodeError, TypeError, ValueError):
                continue                                   # a damaged file never stops the app
        return out

    def _write(self, path: Path, text: str) -> None:
        if self.settings.read_only:
            raise PermissionError("This server is a read-only viewer (IDS_READ_ONLY=1): it does not change results.")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        # Windows readers (including the read-only viewer) can briefly block replacement.
        for attempt in range(6):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if os.name != "nt" or attempt == 5:
                    raise
                time.sleep(0.02 * 2**attempt)

    def _save_ds(self, d: Dataset) -> None:
        self._write(self.root / "datasets" / f"{d.id}.json", json.dumps(self._to_json(d, _DS_KEYS), indent=1, default=str))

    def _save_exp(self, e: Experiment) -> None:
        self._write(self.root / "experiments" / f"{e.id}.json", json.dumps(self._to_json(e, _EXP_KEYS), indent=1, default=str))

    # ------------------------------------------------------------ datasets
    def datasets(self) -> list[Dataset]:
        self._fresh()
        with self._lock:
            return sorted(self._ds.values(), key=lambda d: d.created_at, reverse=True)

    def dataset(self, dataset_id: int) -> Dataset | None:
        self._fresh()
        return self._ds.get(int(dataset_id))

    def dataset_by_sha(self, sha: str) -> Dataset | None:
        return next((d for d in self._ds.values() if d.sha256 == sha), None)

    def max_version(self, name: str) -> int:
        return max((d.version for d in self._ds.values() if d.name == name), default=0)

    def add_dataset(self, d: Dataset) -> Dataset:
        with self._lock:
            d.id = max(self._ds, default=0) + 1
            self._ds[d.id] = d
            self._save_ds(d)
        return d

    def save_dataset(self, d: Dataset) -> None:
        with self._lock:
            self._save_ds(d)

    def delete_dataset(self, dataset_id: int) -> None:
        with self._lock:
            self._ds.pop(dataset_id, None)
            (self.root / "datasets" / f"{dataset_id}.json").unlink(missing_ok=True)

    # ------------------------------------------------------------ experiments
    def experiments(self, *, status: str | tuple | None = None, model: str | None = None, dataset_id: int | None = None,
                    types: tuple | None = None, order: str = "created", limit: int | None = None) -> list[Experiment]:
        self._fresh()
        with self._lock:
            rows = list(self._exp.values())
        st = (status,) if isinstance(status, str) else status
        rows = [e for e in rows if (not st or e.status in st) and (not model or e.model_name == model)
                and (not dataset_id or e.dataset_id == dataset_id) and (not types or e.experiment_type in types)]
        rows.sort(key=lambda e: e.updated_at if order == "updated" else e.created_at, reverse=True)
        return rows[:limit] if limit else rows

    def experiment(self, exp_id: str) -> Experiment | None:
        self._fresh()
        return self._exp.get(exp_id)

    def add_experiment(self, e: Experiment) -> Experiment:
        with self._lock:
            self._exp[e.id] = e
            self._save_exp(e)
            # Hybrid evaluations are inserted complete, without a later status transition.
            if e.status == "completed":
                self.export_summary()
        return e

    def update_experiment(self, exp_id: str, **changes) -> None:
        with self._lock:
            e = self._exp.get(exp_id)
            if e is None:
                return
            for k, v in changes.items():
                setattr(e, k, self._abs(v) if k == "artifact_path" else v)
            e.updated_at = now()
            self._save_exp(e)
            if changes.get("status") == "completed":
                self.export_summary()

    def delete_experiment(self, exp_id: str) -> None:
        with self._lock:
            self._exp.pop(exp_id, None)
            (self.root / "experiments" / f"{exp_id}.json").unlink(missing_ok=True)
            self.export_summary()

    # ------------------------------------------------------------ human-readable export
    SUMMARY_COLS = ("experiment_id", "created_at", "type", "dataset", "model", "family", "task", "withheld", "test_dataset",
                    "f1", "precision", "recall", "fpr", "roc_auc", "pr_auc", "tpr_at_1pct_fpr", "tpr_at_0.1pct_fpr",
                    "unseen_detection_rate", "cross_f1", "train_s", "latency_ms_single", "size_mb", "seed", "selection", "n_features", "control_id")

    def export_summary(self) -> None:
        """results/summary.csv: one row per completed run, so results can be read without starting the app."""
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")     # the text-mode write adds the platform's line ending
        w.writerow(self.SUMMARY_COLS)
        names = {d.id: f"{d.name} v{d.version}" for d in self._ds.values()}
        for e in sorted(self._exp.values(), key=lambda e: e.created_at):
            if e.status != "completed":
                continue
            m, c = e.metrics, e.config
            fx = m.get("fixed_fpr") or {}
            row = {"experiment_id": e.id, "created_at": e.created_at.isoformat(timespec="seconds"), "type": e.experiment_type,
                   "dataset": names.get(e.dataset_id, e.dataset_id), "model": e.model_name, "family": e.family,
                   "task": c.get("preprocessing", {}).get("task"), "withheld": "+".join(c.get("preprocessing", {}).get("withheld_categories") or []),
                   "test_dataset": names.get(c.get("test_dataset_id"), c.get("test_dataset_id") or ""),
                   **{k: m.get(k) for k in ("f1", "precision", "recall", "fpr", "roc_auc", "pr_auc", "unseen_detection_rate")},
                   "tpr_at_1pct_fpr": (fx.get("0.01") or {}).get("test_tpr"), "tpr_at_0.1pct_fpr": (fx.get("0.001") or {}).get("test_tpr"),
                   "cross_f1": ((m.get("cross") or {}).get("cross_dataset") or {}).get("f1"),
                   "train_s": (m.get("timing") or {}).get("train_s"), "latency_ms_single": (m.get("timing") or {}).get("latency_ms_single"),
                   "size_mb": (m.get("model_info") or {}).get("size_mb"), "seed": e.seed,
                   "selection": c.get("preprocessing", {}).get("selection"),
                   "n_features": (e.meta.get("preprocessing_report", {}).get("pipeline") or {}).get("n_selected"),
                   "control_id": c.get("control_id")}
            w.writerow(["" if row[k] is None else row[k] for k in self.SUMMARY_COLS])
        self._write(self.root / "summary.csv", buf.getvalue())

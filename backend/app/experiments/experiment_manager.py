"""Experiment records: creation, status/progress updates, listing, comparison, per-experiment logs.

Records are JSON files in results/experiments (they survive restarts and can be read without the app). Log lines are
appended to results/logs/<id>.jsonl so the Training Monitor can tail a long run without loading it into memory.
"""
from __future__ import annotations

import json
import logging
import traceback
from datetime import datetime, timezone
from pathlib import Path

from app.core.config import Settings
from app.core.store import Experiment, Store

log = logging.getLogger(__name__)
ACTIVE = ("queued", "running")
HEADLINE_KEYS = ("accuracy", "precision", "recall", "f1", "fpr", "fnr", "specificity", "roc_auc", "pr_auc")


def log_path(settings: Settings, exp_id: str) -> Path:
    return settings.results_dir / "logs" / f"{exp_id}.jsonl"


class ExperimentLogger:
    def __init__(self, settings: Settings, exp_id: str):
        self.path = log_path(settings, exp_id)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.exp_id = exp_id

    def __call__(self, level: str, msg: str, **ctx) -> None:
        rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "level": level.upper(), "msg": msg, **ctx}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        log.log(getattr(logging, level.upper(), logging.INFO), msg, extra={"ctx": {"experiment": self.exp_id}})


def read_logs(settings: Settings, exp_id: str, after: int = 0, limit: int = 500) -> dict:
    p = log_path(settings, exp_id)
    if not p.exists():
        return {"lines": [], "next": 0}
    lines = p.read_text(encoding="utf-8").splitlines()
    return {"lines": [json.loads(x) for x in lines[after:after + limit]], "next": min(len(lines), after + limit)}


def create_experiment(store: Store, *, name: str, experiment_type: str, dataset_id: int, model: str, seed: int,
                      config: dict, family: str = "traditional", parent_id: str | None = None) -> Experiment:
    return store.add_experiment(Experiment(name=name, experiment_type=experiment_type, status="queued", dataset_id=dataset_id,
                                           model_name=model, seed=seed, config=json.loads(json.dumps(config, default=str)),
                                           family=family, parent_id=parent_id, stage="queued", progress=0.0))


def update(store: Store, exp_id: str, **fields) -> None:
    for k in ("metrics", "meta", "config"):        # store plain JSON (numpy scalars etc. become JSON values)
        if k in fields and fields[k] is not None:
            fields[k] = json.loads(json.dumps(fields[k], default=str))
    store.update_experiment(exp_id, **fields)


def mark_interrupted(store: Store) -> int:
    """After a restart nothing is really running: flag leftovers so the UI never shows a ghost 'running' job."""
    rows = store.experiments(status=ACTIVE)
    for e in rows:
        store.update_experiment(e.id, status="interrupted", error="Server restarted while this experiment was queued or running. Re-run or reproduce it.")
    return len(rows)


def to_dict(e: Experiment, full: bool = True) -> dict:
    m = e.metrics or {}
    d = {"id": e.id, "name": e.name, "type": e.experiment_type, "status": e.status, "family": e.family, "model": e.model_name,
         "dataset_id": e.dataset_id, "seed": e.seed, "stage": e.stage, "progress": e.progress, "error": e.error,
         "duration_s": e.duration_s, "parent_id": e.parent_id, "created_at": e.created_at.isoformat(), "updated_at": e.updated_at.isoformat(),
         "headline": {k: m.get(k) for k in HEADLINE_KEYS if k in m}}
    if full:
        d.update(config=e.config, metrics=m, meta=e.meta, artifact_path=e.artifact_path)
    else:
        t = m.get("timing", {})
        fx = m.get("fixed_fpr", {})
        d["summary"] = {**d["headline"], "train_s": t.get("train_s"), "latency_ms_single": t.get("latency_ms_single"),
                        "throughput": t.get("throughput_samples_per_s"), "size_mb": m.get("model_info", {}).get("size_mb"),
                        "tpr_at_1pct_fpr": (fx.get("0.01") or {}).get("test_tpr"), "tpr_at_0.1pct_fpr": (fx.get("0.001") or {}).get("test_tpr"),
                        "macro_f1": (m.get("multiclass") or {}).get("macro_f1"),
                        "epochs_run": (m.get("convergence") or {}).get("epochs_run"), "best_epoch": (m.get("convergence") or {}).get("best_epoch"),
                        "n_parameters": m.get("model_info", {}).get("n_parameters"), "task": (e.config or {}).get("preprocessing", {}).get("task"),
                        "unseen_detection_rate": m.get("unseen_detection_rate"),
                        "withheld": (m.get("unseen") or {}).get("withheld"),
                        "cross_f1": ((m.get("cross") or {}).get("cross_dataset") or {}).get("f1")}
    return d


def compare(store: Store, ids: list[str]) -> list[dict]:
    return [to_dict(e, full=False) for e in (store.experiment(i) for i in ids) if e is not None]


def failure_text(exc: BaseException) -> str:
    return "".join(traceback.format_exception_only(type(exc), exc)).strip()

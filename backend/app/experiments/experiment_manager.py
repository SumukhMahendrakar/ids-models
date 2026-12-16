"""Experiment records: creation, status/progress updates, listing, comparison, per-experiment logs.

Records live in the database (survive restarts). Log lines are appended to experiments/logs/<id>.jsonl so the Training
Monitor can tail a long run without loading it from memory.
"""
from __future__ import annotations

import json
import logging
import traceback
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.database import Experiment

log = logging.getLogger(__name__)
ACTIVE = ("queued", "running")
HEADLINE_KEYS = ("accuracy", "precision", "recall", "f1", "fpr", "fnr", "specificity", "roc_auc", "pr_auc")


def log_path(settings: Settings, exp_id: str) -> Path:
    return settings.data_dir / "experiments" / "logs" / f"{exp_id}.jsonl"


class ExperimentLogger:
    def __init__(self, settings: Settings, exp_id: str):
        self.path = log_path(settings, exp_id)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.exp_id = exp_id

    def __call__(self, level: str, msg: str, **ctx) -> None:
        rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "level": level.upper(), "msg": msg, **ctx}
        with self.path.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        log.log(getattr(logging, level.upper(), logging.INFO), msg, extra={"ctx": {"experiment": self.exp_id}})


def read_logs(settings: Settings, exp_id: str, after: int = 0, limit: int = 500) -> dict:
    p = log_path(settings, exp_id)
    if not p.exists():
        return {"lines": [], "next": 0}
    lines = p.read_text().splitlines()
    return {"lines": [json.loads(x) for x in lines[after:after + limit]], "next": min(len(lines), after + limit)}


def create_experiment(db: Session, *, name: str, experiment_type: str, dataset_id: int, model: str, seed: int,
                      config: dict, family: str = "traditional", parent_id: str | None = None) -> Experiment:
    e = Experiment(name=name, experiment_type=experiment_type, status="queued", dataset_id=dataset_id, model_name=model,
                   seed=seed, config_json=json.dumps(config, default=str), family=family, parent_id=parent_id,
                   stage="queued", progress=0.0)
    db.add(e)
    db.commit()
    return e


def update(factory: sessionmaker, exp_id: str, **fields) -> None:
    with factory() as db:
        e = db.get(Experiment, exp_id)
        if e is None:
            return
        for k, v in fields.items():
            setattr(e, k, json.dumps(v, default=str) if k in ("metrics_json", "meta_json", "config_json") and not isinstance(v, str) else v)
        db.commit()


def mark_interrupted(factory: sessionmaker) -> int:
    """After a restart nothing is really running: flag leftovers so the UI never shows a ghost 'running' job."""
    with factory() as db:
        rows = list(db.scalars(select(Experiment).where(Experiment.status.in_(ACTIVE))))
        for e in rows:
            e.status, e.error = "interrupted", "Server restarted while this experiment was queued or running. Re-run or reproduce it."
        db.commit()
        return len(rows)


def to_dict(e: Experiment, full: bool = True) -> dict:
    m = json.loads(e.metrics_json or "{}")
    d = {"id": e.id, "name": e.name, "type": e.experiment_type, "status": e.status, "family": e.family, "model": e.model_name,
         "dataset_id": e.dataset_id, "seed": e.seed, "stage": e.stage, "progress": e.progress, "error": e.error,
         "duration_s": e.duration_s, "parent_id": e.parent_id, "created_at": e.created_at.isoformat(), "updated_at": e.updated_at.isoformat(),
         "headline": {k: m.get(k) for k in HEADLINE_KEYS if k in m}}
    if full:
        d.update(config=json.loads(e.config_json or "{}"), metrics=m, meta=json.loads(e.meta_json or "{}"), artifact_path=e.artifact_path)
    else:
        t = m.get("timing", {})
        fx = m.get("fixed_fpr", {})
        d["summary"] = {**d["headline"], "train_s": t.get("train_s"), "latency_ms_single": t.get("latency_ms_single"),
                        "throughput": t.get("throughput_samples_per_s"), "size_mb": m.get("model_info", {}).get("size_mb"),
                        "tpr_at_1pct_fpr": (fx.get("0.01") or {}).get("test_tpr"), "tpr_at_0.1pct_fpr": (fx.get("0.001") or {}).get("test_tpr"),
                        "macro_f1": (m.get("multiclass") or {}).get("macro_f1"),
                        "epochs_run": (m.get("convergence") or {}).get("epochs_run"), "best_epoch": (m.get("convergence") or {}).get("best_epoch"),
                        "n_parameters": m.get("model_info", {}).get("n_parameters"), "task": json.loads(e.config_json or "{}").get("preprocessing", {}).get("task")}
    return d


def compare(db: Session, ids: list[str]) -> list[dict]:
    rows = [db.get(Experiment, i) for i in ids]
    return [to_dict(e, full=False) for e in rows if e is not None]


def failure_text(exc: BaseException) -> str:
    return "".join(traceback.format_exception_only(type(exc), exc)).strip()

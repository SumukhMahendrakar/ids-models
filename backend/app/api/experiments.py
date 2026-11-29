"""Experiment API: create/run (background), monitor, cancel, reproduce, compare, export, delete + dashboard summary.

Every figure returned is derived from persisted rows. With no completed experiments the best-model / FPR / unseen-attack
fields are null (never placeholders).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_settings
from app.core.config import Settings
from app.core.database import Dataset, Experiment
from app.data.preprocessing import PreprocessingConfig
from app.experiments import experiment_manager as em
from app.experiments.closed_set import run_closed_set
from app.models.traditional.registry import SPECS
from app.training.hyperparameter_tuning import TuningConfig
from app.training.trainer import RunConfig

router = APIRouter(prefix="/api/experiments", tags=["experiments"])
log = logging.getLogger(__name__)
MIN_RECALL_FOR_BEST_FPR = 0.90


class ExperimentRequest(BaseModel):
    name: str = ""
    dataset_id: int
    models: list[str] = Field(min_length=1)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    tuning: TuningConfig = Field(default_factory=TuningConfig)
    params: dict[str, dict] = Field(default_factory=dict)      # per-model fixed hyperparameters
    train_cap: int | None = Field(None, ge=1000)
    eval_cap: int | None = Field(None, ge=1000)
    no_caps: bool = False
    fixed_fpr_targets: list[float] = Field(default_factory=lambda: [0.001, 0.01])


def _submit(request: Request, exp: Experiment, dataset_id: int, pre: PreprocessingConfig, run: RunConfig) -> None:
    request.app.state.runner.submit(exp.id, lambda ctx: run_closed_set(ctx, dataset_id, pre, run))


@router.get("")
def list_experiments(status: str | None = None, model: str | None = None, dataset_id: int | None = None, limit: int = 100,
                     db: Session = Depends(get_db)):
    q = select(Experiment).order_by(Experiment.created_at.desc()).limit(max(1, min(limit, 500)))
    if status:
        q = q.where(Experiment.status == status)
    if model:
        q = q.where(Experiment.model_name == model)
    if dataset_id:
        q = q.where(Experiment.dataset_id == dataset_id)
    return [em.to_dict(e, full=False) for e in db.scalars(q)]


@router.get("/summary")
def dashboard_summary(db: Session = Depends(get_db)):
    done = list(db.scalars(select(Experiment).where(Experiment.status == "completed")))
    scored = [(e, json.loads(e.metrics_json or "{}")) for e in done]
    num = lambda m, k: isinstance(m.get(k), (int, float))
    with_f1 = [(e, m) for e, m in scored if num(m, "f1")]
    # a detector that flags nothing has FPR 0 but is useless, so "best FPR" only counts models with real detection ability
    with_fpr = [(e, m) for e, m in scored if num(m, "fpr") and num(m, "recall") and m["recall"] >= MIN_RECALL_FOR_BEST_FPR]
    with_unseen = [m["unseen_detection_rate"] for _, m in scored if num(m, "unseen_detection_rate")]
    best = max(with_f1, key=lambda t: t[1]["f1"]) if with_f1 else None
    best_fpr = min(with_fpr, key=lambda t: t[1]["fpr"]) if with_fpr else None
    recent = db.scalars(select(Experiment).order_by(Experiment.updated_at.desc()).limit(8))
    return {
        "datasets_loaded": db.scalar(select(func.count(Dataset.id))) or 0,
        "models_trained": len({e.model_name for e in done if e.model_name}),
        "experiments_completed": len(done),
        "experiments_total": db.scalar(select(func.count(Experiment.id))) or 0,
        "experiments_running": db.scalar(select(func.count(Experiment.id)).where(Experiment.status.in_(em.ACTIVE))) or 0,
        "best_model": {"name": best[0].model_name, "f1": best[1]["f1"], "experiment_id": best[0].id} if best else None,
        "best_fpr": best_fpr[1]["fpr"] if best_fpr else None,
        "best_fpr_model": best_fpr[0].model_name if best_fpr else None,
        "best_fpr_min_recall": MIN_RECALL_FOR_BEST_FPR,
        "unseen_detection_rate": max(with_unseen) if with_unseen else None,
        "recent": [em.to_dict(e, full=False) for e in recent],
    }


@router.get("/compare")
def compare(ids: str, db: Session = Depends(get_db)):
    return em.compare(db, [i for i in ids.split(",") if i])


@router.post("", status_code=201)
def create_experiments(req: ExperimentRequest, request: Request, db: Session = Depends(get_db)):
    """Create one queued closed-set experiment per requested model and start them in the background."""
    d = db.get(Dataset, req.dataset_id)
    if d is None:
        raise HTTPException(404, f"Dataset {req.dataset_id} not found")
    if not d.label_column or not Path(d.stored_path).exists():
        raise HTTPException(422, "Dataset has no detected label column or its file is missing")
    bad = [m for m in req.models if m not in SPECS]
    if bad:
        raise HTTPException(422, f"Unknown model(s) {bad}. Available: {sorted(SPECS)}")
    created = []
    for m in dict.fromkeys(req.models):
        run = RunConfig(model=m, params=req.params.get(m, {}), tuning=req.tuning, train_cap=req.train_cap, eval_cap=req.eval_cap,
                        no_caps=req.no_caps, fixed_fpr_targets=req.fixed_fpr_targets, n_jobs=request.app.state.settings.n_jobs)
        cfg = {"dataset_id": d.id, "preprocessing": req.preprocessing.model_dump(), "run": run.model_dump()}
        exp = em.create_experiment(db, name=req.name or f"{SPECS[m].display} on {d.name} v{d.version}", experiment_type="closed_set",
                                   dataset_id=d.id, model=m, seed=req.preprocessing.seed, config=cfg)
        _submit(request, exp, d.id, req.preprocessing, run)
        created.append(em.to_dict(exp, full=False))
    return created


@router.get("/{experiment_id}")
def get_experiment(experiment_id: str, db: Session = Depends(get_db)):
    e = db.get(Experiment, experiment_id)
    if not e:
        raise HTTPException(404, "Experiment not found")
    return em.to_dict(e)


@router.get("/{experiment_id}/logs")
def experiment_logs(experiment_id: str, after: int = 0, db: Session = Depends(get_db), settings: Settings = Depends(get_settings)):
    if not db.get(Experiment, experiment_id):
        raise HTTPException(404, "Experiment not found")
    return em.read_logs(settings, experiment_id, max(0, after))


@router.post("/{experiment_id}/cancel")
def cancel(experiment_id: str, request: Request, db: Session = Depends(get_db)):
    e = db.get(Experiment, experiment_id)
    if not e:
        raise HTTPException(404, "Experiment not found")
    if e.status not in em.ACTIVE:
        raise HTTPException(409, f"Experiment is {e.status}; only queued or running experiments can be cancelled")
    request.app.state.runner.cancel(experiment_id)
    em.update(request.app.state.session_factory, experiment_id, stage="cancelling (stops at the next safe point)")
    return {"status": "cancelling"}


@router.post("/{experiment_id}/reproduce", status_code=201)
def reproduce(experiment_id: str, request: Request, db: Session = Depends(get_db)):
    """Re-run an experiment with the identical stored configuration and seed (tuning cache bypassed = true re-run)."""
    e = db.get(Experiment, experiment_id)
    if not e:
        raise HTTPException(404, "Experiment not found")
    cfg = json.loads(e.config_json)
    pre = PreprocessingConfig(**cfg["preprocessing"])
    run = RunConfig(**cfg["run"])
    run.tuning.use_cache = False
    cfg["run"] = run.model_dump()
    new = em.create_experiment(db, name=f"{e.name} (reproduction)", experiment_type=e.experiment_type, dataset_id=cfg["dataset_id"],
                               model=e.model_name or run.model, seed=e.seed or pre.seed, config=cfg, parent_id=e.id)
    _submit(request, new, cfg["dataset_id"], pre, run)
    return em.to_dict(new, full=False)


@router.get("/{experiment_id}/export")
def export(experiment_id: str, db: Session = Depends(get_db)):
    e = db.get(Experiment, experiment_id)
    if not e:
        raise HTTPException(404, "Experiment not found")
    return JSONResponse(em.to_dict(e), headers={"Content-Disposition": f'attachment; filename="experiment_{experiment_id[:8]}.json"'})


@router.delete("/{experiment_id}", status_code=204)
def delete(experiment_id: str, db: Session = Depends(get_db), settings: Settings = Depends(get_settings)):
    e = db.get(Experiment, experiment_id)
    if not e:
        raise HTTPException(404, "Experiment not found")
    if e.status in em.ACTIVE:
        raise HTTPException(409, "Cancel the experiment before deleting it")
    for p in (e.artifact_path, em.log_path(settings, e.id)):
        if p:
            Path(p).unlink(missing_ok=True)
    db.delete(e)
    db.commit()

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
from app.models.deep_learning.config import DeepRunConfig
from app.models.deep_learning.registry import DEEP_SPECS, build_config
from app.models.traditional.registry import SPECS
from app.training.checkpoint_manager import checkpoint_dir
from app.training.hyperparameter_tuning import TuningConfig
from app.training.trainer import RunConfig, torch_info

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


def _submit(request: Request, exp: Experiment, dataset_id: int, pre: PreprocessingConfig, run, resume: bool = False) -> None:
    request.app.state.runner.submit(exp.id, lambda ctx: run_closed_set(ctx, dataset_id, pre, run, resume=resume))


def _parse_run(family: str | None, run_dict: dict):
    return DeepRunConfig(**run_dict) if family == "deep" else RunConfig(**run_dict)


def _resumable(e: Experiment, settings: Settings) -> bool:
    return e.family == "deep" and e.status in ("interrupted", "cancelled", "failed") and (checkpoint_dir(settings, e.id) / "last.pt").exists()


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
    bad = [m for m in req.models if m not in SPECS and m not in DEEP_SPECS]
    if bad:
        raise HTTPException(422, f"Unknown model(s) {bad}. Available: {sorted(SPECS) + sorted(DEEP_SPECS)}")
    deep_keys = [m for m in req.models if m in DEEP_SPECS]
    if deep_keys:
        if not torch_info()["deep_available"]:
            raise HTTPException(422, "Deep models need PyTorch, which is not installed on this server.")
        if req.tuning.method == "grid":
            raise HTTPException(422, "Grid search is not available for deep models; choose 'random' or 'none'.")
        for m in deep_keys:
            if DEEP_SPECS[m].unsupervised and req.preprocessing.task != "binary":
                raise HTTPException(422, f"{DEEP_SPECS[m].display} is a binary anomaly detector; set task to 'binary'.")
            try:
                build_config(m, req.params.get(m, {}))
            except Exception as ex:  # pydantic ValidationError: report the offending field(s), not a 500
                raise HTTPException(422, f"Invalid hyperparameters for {m}: {ex}") from ex
    created = []
    for m in dict.fromkeys(req.models):
        common = dict(params=req.params.get(m, {}), tuning=req.tuning, train_cap=req.train_cap, eval_cap=req.eval_cap, no_caps=req.no_caps,
                      fixed_fpr_targets=req.fixed_fpr_targets, n_jobs=request.app.state.settings.n_jobs)
        family, display = ("deep", DEEP_SPECS[m].display) if m in DEEP_SPECS else ("traditional", SPECS[m].display)
        run = DeepRunConfig(model=m, **common) if family == "deep" else RunConfig(model=m, **common)
        cfg = {"dataset_id": d.id, "preprocessing": req.preprocessing.model_dump(), "run": run.model_dump()}
        exp = em.create_experiment(db, name=req.name or f"{display} on {d.name} v{d.version}", experiment_type="closed_set",
                                   dataset_id=d.id, model=m, seed=req.preprocessing.seed, config=cfg, family=family)
        _submit(request, exp, d.id, req.preprocessing, run)
        created.append(em.to_dict(exp, full=False))
    return created


@router.get("/{experiment_id}")
def get_experiment(experiment_id: str, db: Session = Depends(get_db), settings: Settings = Depends(get_settings)):
    e = db.get(Experiment, experiment_id)
    if not e:
        raise HTTPException(404, "Experiment not found")
    return {**em.to_dict(e), "resumable": _resumable(e, settings)}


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
    run = _parse_run(e.family, cfg["run"])
    run.tuning.use_cache = False
    cfg["run"] = run.model_dump()
    new = em.create_experiment(db, name=f"{e.name} (reproduction)", experiment_type=e.experiment_type, dataset_id=cfg["dataset_id"],
                               model=e.model_name or run.model, seed=e.seed or pre.seed, config=cfg, family=e.family or "traditional", parent_id=e.id)
    _submit(request, new, cfg["dataset_id"], pre, run)
    return em.to_dict(new, full=False)


@router.post("/{experiment_id}/resume")
def resume(experiment_id: str, request: Request, db: Session = Depends(get_db), settings: Settings = Depends(get_settings)):
    """Continue an interrupted/cancelled/failed DEEP experiment from its last completed epoch (same experiment id)."""
    e = db.get(Experiment, experiment_id)
    if not e:
        raise HTTPException(404, "Experiment not found")
    if e.family != "deep":
        raise HTTPException(409, "Only deep-learning experiments keep training checkpoints. Use reproduce to re-run this one.")
    if not _resumable(e, settings):
        raise HTTPException(409, f"Experiment is {e.status} or has no checkpoint; nothing to resume.")
    cfg = json.loads(e.config_json)
    pre, run = PreprocessingConfig(**cfg["preprocessing"]), DeepRunConfig(**cfg["run"])
    em.update(request.app.state.session_factory, experiment_id, status="queued", stage="queued (resuming from checkpoint)", error=None)
    _submit(request, e, cfg["dataset_id"], pre, run, resume=True)
    return {"status": "queued", "id": experiment_id}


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
    import shutil
    shutil.rmtree(checkpoint_dir(settings, e.id), ignore_errors=True)
    db.delete(e)
    db.commit()

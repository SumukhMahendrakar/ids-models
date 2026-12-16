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

from app.api.deps import get_settings, get_store
from app.core.config import Settings
from app.core.store import Dataset, Experiment, Store
from app.data.preprocessing import PreprocessingConfig
from app.experiments import experiment_manager as em
from app.experiments.closed_set import run_closed_set
from app.experiments.common import ALL_MODELS, UNSUPERVISED, family_of_model, make_run, parse_run
from app.experiments.cross_dataset import run_cross
from app.experiments.loaco import run_loaco
from app.models.deep_learning.config import DeepRunConfig
from app.models.deep_learning.registry import DEEP_SPECS, build_config
from app.training.checkpoint_manager import checkpoint_dir
from app.training.hyperparameter_tuning import TuningConfig
from app.training.trainer import torch_info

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


def job_for(exp_type: str, cfg: dict, pre: PreprocessingConfig, run, resume: bool = False):
    """The worker function for a stored experiment configuration (used by create, reproduce and resume alike)."""
    ds = cfg["dataset_id"]
    if exp_type == "loaco":
        return lambda ctx: run_loaco(ctx, ds, pre, run, resume=resume)
    if exp_type == "cross_dataset":
        return lambda ctx: run_cross(ctx, ds, cfg["test_dataset_id"], pre, run, resume=resume)
    return lambda ctx: run_closed_set(ctx, ds, pre, run, resume=resume)


def submit(request: Request, exp: Experiment, cfg: dict, pre: PreprocessingConfig, run, resume: bool = False) -> None:
    request.app.state.runner.submit(exp.id, job_for(exp.experiment_type, cfg, pre, run, resume))


_parse_run = parse_run


def validate_models(req: "ExperimentRequest") -> None:
    """Shared request checks for every experiment type (raises HTTP 422 with a readable reason)."""
    bad = [m for m in req.models if m not in ALL_MODELS]
    if bad:
        raise HTTPException(422, f"Unknown model(s) {bad}. Available: {sorted(ALL_MODELS)}")
    unsup = [m for m in req.models if m in UNSUPERVISED]
    if unsup and req.preprocessing.task != "binary":
        raise HTTPException(422, f"{', '.join(ALL_MODELS[m][1] for m in unsup)}: benign-only anomaly detectors need task 'binary'.")
    deep_keys = [m for m in req.models if m in DEEP_SPECS]
    if deep_keys:
        if not torch_info()["deep_available"]:
            raise HTTPException(422, "Deep models need PyTorch, which is not installed on this server.")
        if req.tuning.method == "grid":
            raise HTTPException(422, "Grid search is not available for deep models; choose 'random' or 'none'.")
        for m in deep_keys:
            try:
                build_config(m, req.params.get(m, {}))
            except Exception as ex:  # pydantic ValidationError: report the offending field(s), not a 500
                raise HTTPException(422, f"Invalid hyperparameters for {m}: {ex}") from ex


def create_runs(req: "ExperimentRequest", request: Request, db: Store, *, exp_type: str, dataset: Dataset, pre: PreprocessingConfig,
                name: str, extra_cfg: dict | None = None) -> list[dict]:
    """One queued experiment per model, started in the background."""
    out = []
    for m in dict.fromkeys(req.models):
        run = make_run(m, params=req.params.get(m, {}), tuning=req.tuning, train_cap=req.train_cap, eval_cap=req.eval_cap,
                       no_caps=req.no_caps, fixed_fpr_targets=req.fixed_fpr_targets, n_jobs=request.app.state.settings.n_jobs)
        cfg = {"dataset_id": dataset.id, "preprocessing": pre.model_dump(), "run": run.model_dump(), **(extra_cfg or {})}
        exp = em.create_experiment(db, name=f"{ALL_MODELS[m][1]} · {name}", experiment_type=exp_type, dataset_id=dataset.id,
                                   model=m, seed=pre.seed, config=cfg, family=family_of_model(m))
        submit(request, exp, cfg, pre, run)
        out.append(em.to_dict(exp, full=False))
    return out


def get_dataset(db: Store, dataset_id: int) -> Dataset:
    d = db.dataset(dataset_id)
    if d is None:
        raise HTTPException(404, f"Dataset {dataset_id} not found")
    if not d.label_column or not Path(d.stored_path).exists():
        raise HTTPException(422, "Dataset has no detected label column or its file is missing")
    return d


def _resumable(e: Experiment, settings: Settings) -> bool:
    return e.family == "deep" and e.status in ("interrupted", "cancelled", "failed") and (checkpoint_dir(settings, e.id) / "last.pt").exists()


@router.get("")
def list_experiments(status: str | None = None, model: str | None = None, dataset_id: int | None = None, limit: int = 100,
                     db: Store = Depends(get_store)):
    rows = db.experiments(status=status, model=model, dataset_id=dataset_id, limit=max(1, min(limit, 500)))
    return [em.to_dict(e, full=False) for e in rows]


@router.get("/summary")
def dashboard_summary(db: Store = Depends(get_store)):
    done = db.experiments(status="completed")
    scored = [(e, e.metrics or {}) for e in done]
    num = lambda m, k: isinstance(m.get(k), (int, float))
    with_f1 = [(e, m) for e, m in scored if num(m, "f1")]
    # a detector that flags nothing has FPR 0 but is useless, so "best FPR" only counts models with real detection ability
    with_fpr = [(e, m) for e, m in scored if num(m, "fpr") and num(m, "recall") and m["recall"] >= MIN_RECALL_FOR_BEST_FPR]
    with_unseen = [m["unseen_detection_rate"] for _, m in scored if num(m, "unseen_detection_rate")]
    best = max(with_f1, key=lambda t: t[1]["f1"]) if with_f1 else None
    best_fpr = min(with_fpr, key=lambda t: t[1]["fpr"]) if with_fpr else None
    recent = db.experiments(order="updated", limit=8)
    return {
        "datasets_loaded": len(db.datasets()),
        "models_trained": len({e.model_name for e in done if e.model_name and e.experiment_type != "hybrid"}),
        "experiments_completed": len(done),
        "experiments_total": len(db.experiments()),
        "experiments_running": len(db.experiments(status=em.ACTIVE)),
        "best_model": {"name": best[0].model_name, "f1": best[1]["f1"], "experiment_id": best[0].id} if best else None,
        "best_fpr": best_fpr[1]["fpr"] if best_fpr else None,
        "best_fpr_model": best_fpr[0].model_name if best_fpr else None,
        "best_fpr_min_recall": MIN_RECALL_FOR_BEST_FPR,
        "unseen_detection_rate": max(with_unseen) if with_unseen else None,
        "recent": [em.to_dict(e, full=False) for e in recent],
    }


@router.get("/compare")
def compare(ids: str, db: Store = Depends(get_store)):
    return em.compare(db, [i for i in ids.split(",") if i])


@router.post("", status_code=201)
def create_experiments(req: ExperimentRequest, request: Request, db: Store = Depends(get_store)):
    """Create one queued closed-set experiment per requested model and start them in the background."""
    d = get_dataset(db, req.dataset_id)
    if req.preprocessing.withheld_categories:
        raise HTTPException(422, "Withheld categories belong to leave-one-attack-class-out runs: use /api/zeroday/loaco.")
    validate_models(req)
    return create_runs(req, request, db, exp_type="closed_set", dataset=d, pre=req.preprocessing,
                       name=req.name or f"{d.name} v{d.version}")


@router.get("/{experiment_id}")
def get_experiment(experiment_id: str, db: Store = Depends(get_store), settings: Settings = Depends(get_settings)):
    e = db.experiment(experiment_id)
    if not e:
        raise HTTPException(404, "Experiment not found")
    return {**em.to_dict(e), "resumable": _resumable(e, settings)}


@router.get("/{experiment_id}/logs")
def experiment_logs(experiment_id: str, after: int = 0, db: Store = Depends(get_store), settings: Settings = Depends(get_settings)):
    if not db.experiment(experiment_id):
        raise HTTPException(404, "Experiment not found")
    return em.read_logs(settings, experiment_id, max(0, after))


@router.post("/{experiment_id}/cancel")
def cancel(experiment_id: str, request: Request, db: Store = Depends(get_store)):
    e = db.experiment(experiment_id)
    if not e:
        raise HTTPException(404, "Experiment not found")
    if e.status not in em.ACTIVE:
        raise HTTPException(409, f"Experiment is {e.status}; only queued or running experiments can be cancelled")
    request.app.state.runner.cancel(experiment_id)
    em.update(db, experiment_id, stage="cancelling (stops at the next safe point)")
    return {"status": "cancelling"}


@router.post("/{experiment_id}/reproduce", status_code=201)
def reproduce(experiment_id: str, request: Request, db: Store = Depends(get_store)):
    """Re-run an experiment with the identical stored configuration and seed (tuning cache bypassed = true re-run)."""
    e = db.experiment(experiment_id)
    if not e:
        raise HTTPException(404, "Experiment not found")
    if e.experiment_type == "hybrid":
        raise HTTPException(409, "Hybrid evaluations reuse saved models. Use scripts/run_hybrid.py with the prepared splits.")
    cfg = json.loads(json.dumps(e.config))
    pre = PreprocessingConfig(**cfg["preprocessing"])
    run = _parse_run(e.family, cfg["run"])
    if e.family != "anomaly":
        run.tuning.use_cache = False
    cfg["run"] = run.model_dump()
    new = em.create_experiment(db, name=f"{e.name} (reproduction)", experiment_type=e.experiment_type, dataset_id=cfg["dataset_id"],
                               model=e.model_name or run.model, seed=e.seed or pre.seed, config=cfg, family=e.family or "traditional", parent_id=e.id)
    submit(request, new, cfg, pre, run)
    return em.to_dict(new, full=False)


@router.post("/{experiment_id}/resume")
def resume(experiment_id: str, request: Request, db: Store = Depends(get_store), settings: Settings = Depends(get_settings)):
    """Continue an interrupted/cancelled/failed DEEP experiment from its last completed epoch (same experiment id)."""
    e = db.experiment(experiment_id)
    if not e:
        raise HTTPException(404, "Experiment not found")
    if e.family != "deep":
        raise HTTPException(409, "Only deep-learning experiments keep training checkpoints. Use reproduce to re-run this one.")
    if not _resumable(e, settings):
        raise HTTPException(409, f"Experiment is {e.status} or has no checkpoint; nothing to resume.")
    cfg = json.loads(json.dumps(e.config))
    pre, run = PreprocessingConfig(**cfg["preprocessing"]), DeepRunConfig(**cfg["run"])
    em.update(db, experiment_id, status="queued", stage="queued (resuming from checkpoint)", error=None)
    submit(request, e, cfg, pre, run, resume=True)
    return {"status": "queued", "id": experiment_id}


@router.get("/{experiment_id}/export")
def export(experiment_id: str, db: Store = Depends(get_store)):
    e = db.experiment(experiment_id)
    if not e:
        raise HTTPException(404, "Experiment not found")
    return JSONResponse(em.to_dict(e), headers={"Content-Disposition": f'attachment; filename="experiment_{experiment_id[:8]}.json"'})


@router.delete("/{experiment_id}", status_code=204)
def delete(experiment_id: str, db: Store = Depends(get_store), settings: Settings = Depends(get_settings)):
    e = db.experiment(experiment_id)
    if not e:
        raise HTTPException(404, "Experiment not found")
    if e.status in em.ACTIVE:
        raise HTTPException(409, "Cancel the experiment before deleting it")
    for p in (e.artifact_path, em.log_path(settings, e.id)):
        if p:
            Path(p).unlink(missing_ok=True)
    import shutil
    shutil.rmtree(checkpoint_dir(settings, e.id), ignore_errors=True)
    db.delete_experiment(e.id)

"""Experiment listing + dashboard summary.

Every figure returned here is derived from persisted rows. With no completed experiments the
best-model / FPR / unseen-attack fields are null (never placeholders).
"""
from __future__ import annotations

import json

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.core.database import Dataset, Experiment

router = APIRouter(prefix="/api/experiments", tags=["experiments"])


def _row(e: Experiment) -> dict:
    return {"id": e.id, "name": e.name, "type": e.experiment_type, "status": e.status, "model": e.model_name,
            "dataset_id": e.dataset_id, "seed": e.seed, "metrics": json.loads(e.metrics_json or "{}"),
            "created_at": e.created_at.isoformat(), "updated_at": e.updated_at.isoformat()}


@router.get("")
def list_experiments(limit: int = 50, db: Session = Depends(get_db)):
    q = select(Experiment).order_by(Experiment.created_at.desc()).limit(max(1, min(limit, 500)))
    return [_row(e) for e in db.scalars(q)]


@router.get("/summary")
def dashboard_summary(db: Session = Depends(get_db)):
    done = list(db.scalars(select(Experiment).where(Experiment.status == "completed")))
    scored = [(e, json.loads(e.metrics_json or "{}")) for e in done]
    with_f1 = [(e, m) for e, m in scored if isinstance(m.get("f1"), (int, float))]
    with_fpr = [(e, m) for e, m in scored if isinstance(m.get("fpr"), (int, float))]
    with_unseen = [m["unseen_detection_rate"] for _, m in scored if isinstance(m.get("unseen_detection_rate"), (int, float))]
    best = max(with_f1, key=lambda t: t[1]["f1"]) if with_f1 else None
    recent = db.scalars(select(Experiment).order_by(Experiment.updated_at.desc()).limit(8))
    return {
        "datasets_loaded": db.scalar(select(func.count(Dataset.id))) or 0,
        "models_trained": len({e.model_name for e in done if e.model_name}),
        "experiments_completed": len(done),
        "experiments_total": db.scalar(select(func.count(Experiment.id))) or 0,
        "best_model": {"name": best[0].model_name, "f1": best[1]["f1"], "experiment_id": best[0].id} if best else None,
        "best_fpr": min(m["fpr"] for _, m in with_fpr) if with_fpr else None,
        "unseen_detection_rate": max(with_unseen) if with_unseen else None,
        "recent": [_row(e) for e in recent],
    }

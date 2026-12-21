"""Endpoints behind the presentation site: start-up status, the live demo and compact results.

Every number returned is read from the stored experiment records (results/experiments/*.json) or computed live by a
trained model. Nothing here is hard-coded.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app.api import zeroday
from app.api.deps import get_store
from app.core.store import Experiment, Store
from app.experiments import experiment_manager as em
from app.experiments.common import ALL_MODELS
from app.services.demo import baselines

router = APIRouter(prefix="/api/site", tags=["site"])


@router.get("/status")
def status(request: Request):
    return request.app.state.demo.status()


class DemoRequest(BaseModel):
    dataset_id: int
    index: int | None = Field(None, ge=0)        # a specific test row; omitted = random
    category: str | None = None                  # restrict the random pick to one true category
    seed: int | None = None


@router.post("/demo")
def demo(req: DemoRequest, request: Request):
    svc = request.app.state.demo
    try:
        return svc.run(req.dataset_id, req.index, req.category, req.seed)
    except RuntimeError as e:
        raise HTTPException(503, str(e)) from e
    except KeyError as e:
        raise HTTPException(404, str(e.args[0])) from e
    except (ValueError, IndexError) as e:
        raise HTTPException(422, str(e)) from e


@router.post("/reload")
def reload(request: Request):
    """Pick up newly finished baseline runs without restarting the server."""
    request.app.state.demo.reload()
    return {"state": "starting"}


def _row(e: Experiment) -> dict:
    m = e.metrics or {}
    fx = m.get("fixed_fpr") or {}
    one, tenth = fx.get("0.01") or {}, fx.get("0.001") or {}
    t, mi = m.get("timing") or {}, m.get("model_info") or {}
    return {"key": e.model_name, "display": ALL_MODELS.get(e.model_name, ("", e.model_name))[1], "family": e.family,
            "experiment_id": e.id, **{k: m.get(k) for k in ("accuracy", "precision", "recall", "f1", "fpr", "roc_auc", "pr_auc")},
            "tpr_at_1pct_fpr": one.get("test_tpr"), "fpr_at_1pct_target": one.get("test_fpr"), "reliable_1pct": one.get("reliable"),
            "tpr_at_0.1pct_fpr": tenth.get("test_tpr"), "fpr_at_0.1pct_target": tenth.get("test_fpr"), "reliable_0.1pct": tenth.get("reliable"),
            "train_s": t.get("train_s"), "tuning_s": t.get("tuning_s"), "latency_ms_single": t.get("latency_ms_single"),
            "throughput": t.get("throughput_samples_per_s"), "size_mb": mi.get("size_mb"), "n_parameters": mi.get("n_parameters"),
            "device": mi.get("device"), "train_rows": mi.get("train_rows_used"), "test_rows": (mi.get("eval_rows") or {}).get("test"),
            "tuning": ((((e.config or {}).get("run") or {}).get("tuning")) or {}).get("method", "none")}


def _best_group(db: Store, kind: str, dataset_id: int) -> dict | None:
    best = None
    for g in zeroday.groups(db):
        if g["type"] != kind or not g["completed"]:
            continue
        first = next(e for e, cfg in zeroday._rows(db, g["group_id"]))
        if kind == "loaco" and first.dataset_id != dataset_id:
            continue
        if best is None or g["completed"] > best["completed"]:
            best = g
    return zeroday.group(best["group_id"], db) | {"completed": best["completed"], "n": best["n"]} if best else None


from app.experiments.hybrid import summary as hybrid_summary  # noqa: E402


@router.get("/results")
def results(db: Store = Depends(get_store)):
    sets = []
    for ds_id, exps in baselines(db).items():
        d = db.dataset(ds_id)
        if d is None:
            continue
        pre = exps[0].config["preprocessing"]
        rep = (exps[0].meta or {}).get("preprocessing_report") or (exps[0].meta or {}).get("preprocessing") or {}
        sets.append({"dataset_id": ds_id, "name": d.name, "n_rows": d.n_rows, "row_budget": pre.get("max_rows"), "seed": pre.get("seed"),
                     "split_sizes": rep.get("split_sizes"), "models": [_row(e) for e in sorted(exps, key=lambda e: list(ALL_MODELS).index(e.model_name))],
                     "loaco": _best_group(db, "loaco", ds_id), "hybrid": hybrid_summary(db, ds_id)})
    cross = None
    for g in zeroday.groups(db):
        if g["type"] == "cross_dataset" and g["completed"] and (cross is None or g["completed"] > cross["completed"]):
            cross = g
    done = db.experiments(status="completed", types=("closed_set", "loaco", "cross_dataset", "ablation"))   # trained runs only
    return {"datasets": sets, "cross": zeroday.group(cross["group_id"], db) | {"completed": cross["completed"], "n": cross["n"]} if cross else None,
            "counts": {"experiments_completed": len(done), "experiments_active": len(db.experiments(status=em.ACTIVE)),
                       "models": len({e.model_name for e in done}), "datasets": len(db.datasets())}}

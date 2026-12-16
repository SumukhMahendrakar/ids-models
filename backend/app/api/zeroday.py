"""Zero-Day Evaluation Lab API: leave-one-attack-class-out and cross-dataset batches, and their summaries.

A batch ("group") is one launch: models x withheld categories (LOACO) or models x directions (cross-dataset). Every run is
an ordinary experiment record (status, logs, reproduce, delete work as usual); the group id ties them together.
"""
from __future__ import annotations

import json
import uuid
from collections import defaultdict

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app.api.deps import get_store
from app.api.experiments import ExperimentRequest, create_runs, get_dataset, validate_models
from app.core.store import Dataset, Experiment, Store
from app.data.common_features import compatibility
from app.data.dataset_mapping import BENIGN, detect_family, get_adapter
from app.evaluation.metrics import MIN_RELIABLE_UNSEEN
from app.experiments import experiment_manager as em

router = APIRouter(prefix="/api/zeroday", tags=["zero-day lab"])
TYPES = ("loaco", "cross_dataset")


def _adapter(d: Dataset):
    p = d.profile()
    return get_adapter(p["family_override"]) if p.get("family_override") else detect_family([c["name"] for c in p["columns"]])


def attack_categories(d: Dataset) -> dict[str, int]:
    """Standard attack categories and their row counts in the uploaded file (before cleaning/deduplication)."""
    ad = _adapter(d)
    rows, _ = ad.describe_raw_counts(d.profile().get("class_distribution", {}))
    out: dict[str, int] = defaultdict(int)
    for r in rows:
        if r["standard"] not in ("UNMAPPED", BENIGN) and not r["standard"].startswith(BENIGN):
            out[r["standard"]] += r["count"]
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


@router.get("/categories")
def categories(dataset_id: int, db: Store = Depends(get_store)):
    d = get_dataset(db, dataset_id)
    cats = attack_categories(d)
    return {"dataset_id": d.id, "family": _adapter(d).family,
            "categories": [{"name": k, "rows": v, "rare": v < MIN_RELIABLE_UNSEEN} for k, v in cats.items()],
            "note": f"Row counts are from the uploaded file, before duplicate removal. Categories under {MIN_RELIABLE_UNSEEN} rows give high-variance results."}


class LoacoRequest(ExperimentRequest):
    folds: list[list[str]] | None = None       # each fold = categories withheld together; default: every attack category alone


@router.post("/loaco", status_code=201)
def launch_loaco(req: LoacoRequest, request: Request, db: Store = Depends(get_store)):
    d = get_dataset(db, req.dataset_id)
    validate_models(req)
    known = attack_categories(d)
    folds = req.folds or [[c] for c in known]
    if not folds:
        raise HTTPException(422, "The dataset has no attack categories to withhold")
    bad = sorted({c for f in folds for c in f if c not in known})
    if bad or any(not f for f in folds):
        raise HTTPException(422, f"Unknown or empty withheld categories {bad}. Available: {list(known)}")
    gid, out = uuid.uuid4().hex[:12], []
    for f in folds:
        pre = req.preprocessing.model_copy(update={"withheld_categories": sorted(f)})
        pre = type(pre)(**pre.model_dump())                      # re-validate (sorting, benign guard)
        out += create_runs(req, request, db, exp_type="loaco", dataset=d, pre=pre, name=f"withheld {'+'.join(pre.withheld_categories)}",
                           extra_cfg={"group_id": gid, "group_label": req.name or f"LOACO on {d.name}"})
    return {"group_id": gid, "experiments": out}


class CrossRequest(ExperimentRequest):
    dataset_id: int = Field(alias="train_dataset_id")
    test_dataset_id: int
    both_directions: bool = True
    model_config = {"populate_by_name": True}


@router.post("/cross", status_code=201)
def launch_cross(req: CrossRequest, request: Request, db: Store = Depends(get_store)):
    a, b = get_dataset(db, req.dataset_id), get_dataset(db, req.test_dataset_id)
    if a.id == b.id:
        raise HTTPException(422, "Choose two different datasets")
    fa, fb = _adapter(a).family, _adapter(b).family
    if {fa, fb} - {"cic_ids2017", "unsw_nb15"}:
        raise HTTPException(422, f"Cross-dataset evaluation is defined for CIC-IDS2017 and UNSW-NB15 (got {fa}, {fb}).")
    comp = compatibility([c["name"] for c in a.profile()["columns"]], fa, [c["name"] for c in b.profile()["columns"]], fb)
    feats = [f for f in (req.preprocessing.common_feature_subset or comp["common_features"]) if f in comp["common_features"]]
    if len(feats) < 3:
        raise HTTPException(422, f"Only {len(feats)} common features can be built from both datasets: {feats}")
    pre = type(req.preprocessing)(**{**req.preprocessing.model_dump(), "task": "binary", "feature_space": "common",
                                     "common_feature_subset": feats, "withheld_categories": []})
    req.preprocessing = pre
    validate_models(req)
    gid, out = uuid.uuid4().hex[:12], []
    pairs = [(a, b)] + ([(b, a)] if req.both_directions else [])
    for tr, te in pairs:
        out += create_runs(req, request, db, exp_type="cross_dataset", dataset=tr, pre=pre, name=f"{tr.name} → {te.name}",
                           extra_cfg={"test_dataset_id": te.id, "group_id": gid, "group_label": req.name or f"{a.name} ↔ {b.name}"})
    return {"group_id": gid, "common_features": feats, "experiments": out}


# ------------------------------------------------------------------ summaries
def _rows(db: Store, gid: str | None = None) -> list[tuple[Experiment, dict]]:
    out = []
    for e in sorted(db.experiments(types=TYPES), key=lambda e: e.created_at):
        cfg = (e.config or {})
        if cfg.get("group_id") and (gid is None or cfg["group_id"] == gid):
            out.append((e, cfg))
    return out


@router.get("/groups")
def groups(db: Store = Depends(get_store)):
    g: dict[str, dict] = {}
    for e, cfg in _rows(db):
        x = g.setdefault(cfg["group_id"], {"group_id": cfg["group_id"], "type": e.experiment_type, "label": cfg.get("group_label"),
                                           "created_at": e.created_at.isoformat(), "n": 0, "completed": 0, "active": 0, "models": []})
        x["n"] += 1
        x["completed"] += e.status == "completed"
        x["active"] += e.status in em.ACTIVE
        if e.model_name not in x["models"]:
            x["models"].append(e.model_name)
    return sorted(g.values(), key=lambda x: x["created_at"], reverse=True)


def _cell(e: Experiment) -> dict:
    m = (e.metrics or {})
    base = {"experiment_id": e.id, "status": e.status, "progress": e.progress, "error": e.error}
    if e.experiment_type == "loaco":
        u = m.get("unseen") or {}
        dt, fx = u.get("default_threshold") or {}, (u.get("at_fixed_fpr") or {}).get("0.01") or {}
        return base | {"unseen_detection_rate": dt.get("unseen_detection_rate"), "unseen_at_1pct_fpr": fx.get("unseen_detection_rate"),
                       "known_attack_recall": dt.get("known_attack_recall"), "benign_fpr": dt.get("benign_fpr"),
                       "n_unseen": u.get("n_unseen"), "high_variance": u.get("high_variance")}
    c = m.get("cross") or {}
    return base | {"in_dataset": c.get("in_dataset"), "cross_dataset": {k: (c.get("cross_dataset") or {}).get(k) for k in ("f1", "recall", "precision", "fpr", "roc_auc", "pr_auc")},
                   "drop": c.get("drop"), "per_family": c.get("per_family"), "test_rows": c.get("test_rows")}


@router.get("/groups/{group_id}")
def group(group_id: str, db: Store = Depends(get_store)):
    rows = _rows(db, group_id)
    if not rows:
        raise HTTPException(404, "Group not found")
    kind = rows[0][0].experiment_type
    models = list(dict.fromkeys(e.model_name for e, _ in rows))
    if kind == "loaco":
        cols = list(dict.fromkeys("+".join(cfg["preprocessing"]["withheld_categories"]) for _, cfg in rows))
        cells = {m: {} for m in models}
        for e, cfg in rows:
            cells[e.model_name]["+".join(cfg["preprocessing"]["withheld_categories"])] = _cell(e)
        mean = {}
        for m in models:                     # unweighted mean over folds, only when every fold of the model is finished
            vals = [c.get("unseen_detection_rate") for c in cells[m].values()]
            mean[m] = sum(vals) / len(vals) if vals and all(v is not None for v in vals) and len(vals) == len(cols) else None
        return {"group_id": group_id, "type": kind, "label": rows[0][1].get("group_label"), "models": models, "columns": cols,
                "cells": cells, "mean_unseen_detection_rate": mean,
                "families": {e.model_name: e.family for e, _ in rows}}
    dirs, cells = [], {m: {} for m in models}
    names = {}
    for e, cfg in rows:
        key = f"{cfg['dataset_id']}->{cfg['test_dataset_id']}"
        if key not in dirs:
            dirs.append(key)
        names[key] = e.name.split(" · ", 1)[-1]
        cells[e.model_name][key] = _cell(e)
    return {"group_id": group_id, "type": kind, "label": rows[0][1].get("group_label"), "models": models, "columns": dirs,
            "column_labels": names, "cells": cells, "families": {e.model_name: e.family for e, _ in rows}}

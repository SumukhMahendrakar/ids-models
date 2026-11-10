"""Phase 2 endpoints: label mapping, family override, exploratory feature analysis, preprocessing runs,
cross-dataset compatibility."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_settings
from app.core.config import Settings
from app.core.database import Dataset
from app.data.common_features import compatibility
from app.data.dataset_mapping import (ADAPTERS, GENERIC_BENIGN_NAMES, UnmappedLabelError, attach_labels, cross_dataset_summary,
                                      detect_family, get_adapter)
from app.data.feature_engineering import analyze_features
from app.data.ingestion import load_frame
from app.data.preprocessing import PreprocessingConfig, feature_columns, prepare_experiment

router = APIRouter(prefix="/api/datasets", tags=["preprocessing"])
log = logging.getLogger(__name__)
RARE_KEEP = 5000


def _ds(db: Session, dataset_id: int) -> Dataset:
    d = db.get(Dataset, dataset_id)
    if not d:
        raise HTTPException(404, f"Dataset {dataset_id} not found")
    if not Path(d.stored_path).exists():
        raise HTTPException(410, "Stored dataset file is missing on disk")
    return d


def family_for(d: Dataset):
    p = d.profile()
    fam = p.get("family_override")
    return get_adapter(fam) if fam else detect_family([c["name"] for c in p.get("columns", [])])


def _rare(p: dict) -> set[str]:
    return {k for k, v in p.get("class_distribution", {}).items() if v < RARE_KEEP}


def _load(d: Dataset, settings: Settings, max_rows: int | None, seed: int):
    p = d.profile()
    return load_frame(Path(d.stored_path), d.n_rows, max_rows, seed, _rare(p), d.label_column,
                      chunk_rows=settings.profile_chunk_rows)


@router.get("/compatibility")
def dataset_compatibility(a: int, b: int, db: Session = Depends(get_db)):
    da, dbb = _ds(db, a), _ds(db, b)
    fa, fb = family_for(da), family_for(dbb)
    for d, f in ((da, fa), (dbb, fb)):
        if f.family not in ("cic_ids2017", "unsw_nb15"):
            raise HTTPException(422, f"Dataset '{d.name}' has family '{f.family}'. Common feature space is defined only for "
                                     "cic_ids2017 and unsw_nb15; set the family explicitly if detection is wrong.")
    cols = lambda d: [c["name"] for c in d.profile()["columns"]]
    return {**compatibility(cols(da), fa.family, cols(dbb), fb.family), "label_mapping": cross_dataset_summary(),
            "dataset_a": da.name, "dataset_b": dbb.name}


@router.get("/{dataset_id}/mapping")
def label_mapping(dataset_id: int, db: Session = Depends(get_db)):
    d = _ds(db, dataset_id)
    p, ad = d.profile(), family_for(d)
    dist = p.get("class_distribution", {})
    if ad.family == "generic":
        table = [{"raw": k, "standard": "Benign" if k.lower() in GENERIC_BENIGN_NAMES else k, "count": v} for k, v in dist.items()]
        unmapped = {}
    else:
        table, unmapped = ad.describe_raw_counts(dist)
    return {"family": ad.family, "display": ad.display, "notes": ad.notes, "label_column": d.label_column,
            "binary_column": p.get("binary_column"), "table": table, "unmapped": unmapped,
            "known_families": sorted(ADAPTERS), "cross_dataset": cross_dataset_summary()}


class FamilyBody(BaseModel):
    family: str


@router.put("/{dataset_id}/family")
def set_family(dataset_id: int, body: FamilyBody, db: Session = Depends(get_db)):
    d = _ds(db, dataset_id)
    try:
        get_adapter(body.family)
    except KeyError as e:
        raise HTTPException(422, str(e)) from e
    p = d.profile()
    p["family_override"] = body.family
    d.profile_json = json.dumps(p)
    db.commit()
    return {"family": body.family}


@router.get("/{dataset_id}/analysis")
def feature_analysis(dataset_id: int, sample_rows: int = 20000, seed: int = 42, db: Session = Depends(get_db),
                     settings: Settings = Depends(get_settings)):
    d = _ds(db, dataset_id)
    sample_rows = max(2000, min(sample_rows, 200_000))
    cache = settings.artifacts_dir / "analysis" / f"{d.id}_{d.sha256[:8]}_{sample_rows}_{seed}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    ad = family_for(d)
    if not d.label_column:
        raise HTTPException(422, "No label column detected; cannot compute label-dependent analysis")
    df = _load(d, settings, sample_rows, seed)
    try:
        df, _ = attach_labels(df, ad, d.label_column, d.profile().get("binary_column"), on_unmapped="drop")
    except UnmappedLabelError as e:
        raise HTTPException(422, str(e)) from e
    feats = feature_columns(df, PreprocessingConfig(), d.label_column, d.profile().get("binary_column"))
    from app.data.dataset_mapping import BIN_COL
    res = analyze_features(df[feats], df[BIN_COL].to_numpy(), seed)
    res["sample_note"] = ("Class-aware sample: classes with <5,000 rows are kept whole, others sampled uniformly, so the "
                          "malicious share here differs from the full dataset.")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(res))
    return res


@router.post("/{dataset_id}/preprocess")
def run_preprocessing(dataset_id: int, cfg: PreprocessingConfig, db: Session = Depends(get_db),
                      settings: Settings = Depends(get_settings)):
    """Run the full leakage-safe pipeline on this dataset and persist the report + fitted pipeline."""
    d = _ds(db, dataset_id)
    ad = family_for(d)
    if cfg.feature_space == "common" and ad.family not in ("cic_ids2017", "unsw_nb15"):
        raise HTTPException(422, f"Common feature space requires cic_ids2017 or unsw_nb15 (this dataset: {ad.family})")
    try:
        df = _load(d, settings, cfg.max_rows, cfg.seed)
        prep = prepare_experiment(df, ad, cfg, d.label_column, d.profile().get("binary_column"))
    except (ValueError, KeyError) as e:  # includes UnmappedLabelError and pydantic-free validation problems
        raise HTTPException(422, str(e)) from e
    art = settings.artifacts_dir / "preprocessing" / f"ds{d.id}_{cfg.config_hash()}.joblib"
    art.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": prep.pipeline, "config": cfg.model_dump(), "classes": prep.classes}, art)
    p = d.profile()
    p["preprocessing"] = {"config": cfg.model_dump(), "config_hash": cfg.config_hash(), "report": prep.report,
                          "artifact": str(art), "ran_at": datetime.now(timezone.utc).isoformat()}
    d.profile_json = json.dumps(p)
    db.commit()
    log.info("preprocessing run", extra={"ctx": {"dataset_id": d.id, "hash": cfg.config_hash(), "rows": prep.report["split_sizes"]}})
    return p["preprocessing"]


@router.get("/{dataset_id}/preprocess")
def last_preprocessing(dataset_id: int, db: Session = Depends(get_db)):
    d = db.get(Dataset, dataset_id)
    if not d:
        raise HTTPException(404, f"Dataset {dataset_id} not found")
    return d.profile().get("preprocessing")

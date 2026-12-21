"""Dataset upload / metadata / preview endpoints."""
from __future__ import annotations

import json
import logging
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from app.api.deps import get_settings, get_store
from app.core.config import Settings
from app.core.store import Dataset, Store
from app.data.dataset_mapping import detect_family
from app.data.ingestion import IngestionError, save_stream
from app.data.validation import DatasetValidationError, preview_csv, profile_csv

router = APIRouter(prefix="/api/datasets", tags=["datasets"])
log = logging.getLogger(__name__)


def _summary(d: Dataset) -> dict:
    p = d.profile()
    return {
        "id": d.id, "name": d.name, "version": d.version, "source": d.source, "description": d.description,
        "file_available": Path(d.stored_path).is_file(),
        "original_filename": d.original_filename, "sha256": d.sha256, "size_bytes": d.size_bytes,
        "n_rows": d.n_rows, "n_cols": d.n_cols, "label_column": d.label_column,
        "binary_column": p.get("binary_column"), "status": d.status,
        "family": (p.get("family_override") or detect_family([c["name"] for c in p.get("columns", [])]).family),
        "preprocessing": ({"config_hash": p["preprocessing"]["config_hash"], "ran_at": p["preprocessing"]["ran_at"]}
                          if p.get("preprocessing") else None),
        "duplicates": p.get("duplicates", 0), "missing_total": p.get("missing_total", 0),
        "inf_total": p.get("inf_total", 0), "n_classes": len(p.get("class_distribution", {})),
        "created_at": d.created_at.isoformat(),
    }


def _get(db: Store, dataset_id: int) -> Dataset:
    d = db.dataset(dataset_id)
    if not d:
        raise HTTPException(404, f"Dataset {dataset_id} not found")
    return d


@router.post("", status_code=201)
def upload_dataset(
    file: UploadFile = File(...),
    name: str = Form(""),
    source: str = Form(""),
    description: str = Form(""),
    db: Store = Depends(get_store),
    settings: Settings = Depends(get_settings),
):
    # A clone includes dataset metadata but omits data/. Check before save_stream restores the same path.
    missing = {d.id for d in db.datasets() if not Path(d.stored_path).is_file()}
    try:
        path, digest, size = save_stream(file.file, file.filename or "upload.csv", settings.datasets_dir,
                                         settings.max_upload_mb * 1024 * 1024)
    except IngestionError as e:
        raise HTTPException(422, str(e)) from e

    existing = db.dataset_by_sha(digest)
    if existing and existing.id in missing:
        if Path(existing.stored_path) != path:
            existing.stored_path = str(path)
            db.save_dataset(existing)
        return {**_summary(existing), "warnings": existing.profile().get("warnings", [])}
    if existing:
        raise HTTPException(409, f"This exact file is already registered as '{existing.name}' v{existing.version} (id {existing.id})")

    try:
        profile = profile_csv(path, settings.profile_chunk_rows)
    except DatasetValidationError as e:
        path.unlink(missing_ok=True)  # do not keep files that failed validation
        raise HTTPException(422, str(e)) from e

    ds_name = name.strip() or Path(file.filename or "dataset").stem.replace(".csv", "")
    ds = db.add_dataset(Dataset(
        name=ds_name, version=db.max_version(ds_name) + 1, source=source.strip(), description=description.strip(),
        original_filename=file.filename or path.name, stored_path=str(path), sha256=digest, size_bytes=size,
        n_rows=profile["n_rows"], n_cols=profile["n_cols"], label_column=profile["label_column"],
        status="profiled", profile_data=profile,
    ))
    log.info("dataset registered", extra={"ctx": {"dataset_id": ds.id, "rows": ds.n_rows, "sha256": digest[:12]}})
    return {**_summary(ds), "warnings": profile["warnings"]}


@router.get("")
def list_datasets(db: Store = Depends(get_store)):
    return [_summary(d) for d in db.datasets()]


@router.get("/{dataset_id}")
def dataset_detail(dataset_id: int, db: Store = Depends(get_store)):
    d = _get(db, dataset_id)
    return {**_summary(d), "profile": d.profile()}


@router.get("/{dataset_id}/preview")
def dataset_preview(dataset_id: int, rows: int = 20, db: Store = Depends(get_store),
                    settings: Settings = Depends(get_settings)):
    d = _get(db, dataset_id)
    if not Path(d.stored_path).exists():
        raise HTTPException(410, "Stored dataset file is missing on disk")
    return preview_csv(Path(d.stored_path), max(1, min(rows, settings.preview_max_rows)))


@router.delete("/{dataset_id}", status_code=204)
def delete_dataset(dataset_id: int, db: Store = Depends(get_store), settings: Settings = Depends(get_settings)):
    """Remove the dataset, its file and every cache derived from it (Parquet copy, prepared matrices, fitted pipelines,
    analysis). These can be GBs for a ~2M-row dataset. Experiment records and trained models are kept as results."""
    import shutil
    d = _get(db, dataset_id)
    path = Path(d.stored_path)
    db.delete_dataset(d.id)
    path.unlink(missing_ok=True)
    for folder in [settings.artifacts_dir / sub for sub in ("cache", "prepared", "analysis")]:
        for p in folder.glob(f"ds{d.id}_*"):
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)

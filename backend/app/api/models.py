"""Catalog of available algorithms and budget presets (drives the Model Laboratory UI)."""
from __future__ import annotations

import psutil
from fastapi import APIRouter, Depends, HTTPException

from app.api.deps import get_store
from app.core.store import Dataset, Store

from app.models.anomaly_detection.registry import ANOMALY_SPECS
from app.models.traditional.registry import SPECS, describe_space
from app.models.deep_learning.registry import DEEP_SPECS, describe_space as deep_space
from app.models.deep_learning.registry import build_config
from app.training.trainer import hardware_info, torch_info

router = APIRouter(prefix="/api/models", tags=["models"])

DATA_BUDGETS = [
    {"key": "quick", "label": "Quick (200k rows)", "max_rows": 200_000,
     "note": "Class-aware sample for fast iteration. Natural benign:attack ratio kept; rare attack classes kept whole."},
    {"key": "standard", "label": "Standard (1M rows)", "max_rows": 1_000_000, "note": "Good for most comparisons on a 16 GB machine."},
    {"key": "full", "label": "Full dataset", "max_rows": None, "note": "All rows. Needs ~6-8 GB RAM for CIC-IDS2017; use for final reported numbers."},
]


_COMMON = ["optimizer", "lr", "weight_decay", "batch_size", "epochs", "rows_per_epoch", "patience", "scheduler", "dropout", "device"]
_DEEP_UI_KEYS = {
    "mlp": ["hidden_dims", *_COMMON], "cnn1d": ["conv_channels", "kernel_size", "pool_size", "head_dims", "feature_order", *_COMMON],
    "lstm": ["rnn_hidden", "rnn_layers", "bidirectional", "seq_chunk", "head_dims", "feature_order", *_COMMON],
    "gru": ["rnn_hidden", "rnn_layers", "bidirectional", "seq_chunk", "head_dims", "feature_order", *_COMMON],
    "cnn_lstm": ["conv_channels", "kernel_size", "pool_size", "rnn_hidden", "rnn_layers", "head_dims", "feature_order", *_COMMON],
    "autoencoder": ["ae_hidden", "latent_dim", "threshold_percentile", "optimizer", "lr", "weight_decay", "batch_size", "epochs", "rows_per_epoch", "patience", "scheduler", "device"],
}


@router.get("/catalog")
def catalog():
    algos = [{
        "key": s.key, "display": s.display, "defaults": s.defaults, "random_space": describe_space(s.random_space),
        "grid_space": s.grid_space, "weight_mode": s.weight_mode, "probabilities": s.proba, "train_cap": s.train_cap,
        "tune_cap": s.tune_cap, "eval_cap": s.eval_cap, "notes": s.notes, "tags": list(s.tags),
    } for s in SPECS.values()]
    deep = [{
        "key": s.key, "display": s.display, "defaults": {k: v for k, v in build_config(s.key).model_dump().items() if k in _DEEP_UI_KEYS[s.key]},
        "random_space": deep_space(s.key), "grid_space": {}, "weight_mode": "class-weighted loss", "probabilities": s.proba, "train_cap": s.train_cap,
        "tune_cap": 0, "eval_cap": s.eval_cap, "notes": s.notes, "tags": list(s.tags), "unsupervised": s.unsupervised,
    } for s in DEEP_SPECS.values()]
    anomaly = [{
        "key": s.key, "display": s.display, "defaults": s.defaults, "random_space": {}, "grid_space": {}, "weight_mode": "none (benign-only)",
        "probabilities": False, "train_cap": s.train_cap, "tune_cap": 0, "eval_cap": s.eval_cap, "notes": s.notes, "tags": list(s.tags),
        "unsupervised": True,
    } for s in ANOMALY_SPECS.values()]
    ti = torch_info()
    return {"algorithms": algos, "deep": deep, "anomaly": anomaly, "deep_available": ti["deep_available"], "deep_note": ti["deep_note"], "devices": ti["devices"],
            "data_budgets": DATA_BUDGETS,
            "tuning": {"methods": ["none", "random", "grid"], "scoring_binary": ["f1", "average_precision", "roc_auc"],
                       "scoring_multiclass": ["f1_macro", "f1_weighted"]}}


@router.get("/hardware")
def hardware():
    return hardware_info()


# Calibrated on CIC-shaped data with 67 numeric features: peak RAM ~ 350 MB baseline + ~3.4 KB per row (preprocessing stage
# dominates; measured at 100k/300k/600k rows with scripts/scale_probe.py). Scaled by column count. An estimate, not a promise.
BASELINE_GB, KB_PER_ROW_AT_70_COLS = 0.35, 3.4


@router.get("/estimate")
def estimate(dataset_id: int, max_rows: int | None = None, db: Store = Depends(get_store)):
    d = db.dataset(dataset_id)
    if not d:
        raise HTTPException(404, "Dataset not found")
    rows = min(d.n_rows, max_rows) if max_rows else d.n_rows
    # the one-off CSV->Parquet conversion and the initial load hold the full file's frame in RAM before sampling
    load_rows = d.n_rows
    kb = KB_PER_ROW_AT_70_COLS * max(d.n_cols, 10) / 70
    prep_gb = BASELINE_GB + kb * rows / 1e6
    load_gb = BASELINE_GB + 0.6 * kb * load_rows / 1e6
    est = max(prep_gb, load_gb)
    avail = psutil.virtual_memory().available / 1e9
    return {"rows_used": rows, "rows_total": d.n_rows, "estimated_peak_ram_gb": round(est, 1), "available_ram_gb": round(avail, 1),
            "total_ram_gb": round(psutil.virtual_memory().total / 1e9, 1), "fits": est < 0.85 * avail,
            "note": "Estimate from measured scaling (about 3.4 KB per row at ~70 columns). Run scripts/scale_probe.py for your own file."}

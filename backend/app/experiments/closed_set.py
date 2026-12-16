"""Closed-set evaluation: train on known categories, test on the same categories (spec section 8 'ordinary' testing).

This is deliberately NOT called zero-day evaluation. Leave-one-attack-class-out and cross-dataset experiments (Phase 5)
live in their own modules.
"""
from __future__ import annotations

from app.core.config import Settings
from app.core.database import Dataset
from app.data.dataset_mapping import detect_family, get_adapter
from app.data.preprocessing import PreprocessingConfig
from app.data.prepared_store import get_or_prepare, store_key
from app.services.job_runner import RunContext
from app.models.deep_learning.config import DeepRunConfig
from app.training.trainer import RunConfig, hardware_info, train_and_evaluate


def _scaled(ctx: RunContext, lo: float, hi: float):
    return lambda stage, frac: ctx.progress(stage, lo + (hi - lo) * (frac if frac is not None else 0.0))


def run_closed_set(ctx: RunContext, dataset_id: int, pre_cfg: PreprocessingConfig, run: RunConfig | DeepRunConfig, resume: bool = False) -> dict:
    """Executed in the worker thread. Returns the fields to persist on the experiment record."""
    settings: Settings = ctx.settings
    with ctx.factory() as db:
        d = db.get(Dataset, dataset_id)
        if d is None:
            raise ValueError(f"Dataset {dataset_id} no longer exists")
        profile = d.profile()
        db.expunge(d)
    adapter = get_adapter(profile["family_override"]) if profile.get("family_override") else detect_family([c["name"] for c in profile["columns"]])
    ctx.log("info", f"dataset '{d.name}' v{d.version}: {d.n_rows:,} rows, family {adapter.family}; task={pre_cfg.task}, max_rows={pre_cfg.max_rows or 'all'}")

    prep, cached = get_or_prepare(d, adapter, pre_cfg, settings, profile.get("binary_column"),
                                  progress=_scaled(ctx, 0.0, 0.40))
    ctx.log("info", "prepared data " + ("loaded from cache" if cached else "built and cached") +
            f": train {prep.report['split_sizes']['train_after_resampling']:,}, val {prep.report['split_sizes']['val']:,}, test {prep.report['split_sizes']['test']:,}")
    if ctx.cancelled():
        from app.training.hyperparameter_tuning import Cancelled
        raise Cancelled()

    key = store_key(d, pre_cfg)
    art_pre = str(settings.artifacts_dir / "preprocessing" / f"ds{d.id}_{pre_cfg.config_hash()}.joblib")
    if isinstance(run, DeepRunConfig):
        from app.training.deep_trainer import train_and_evaluate_deep   # lazy: torch is only needed for deep models
        res = train_and_evaluate_deep(run, prep, pre_cfg.seed, ctx.exp_id, settings, key, art_pre,
                                      progress=ctx.progress, cancel=ctx.cancelled, log=ctx.log, resume=resume)
    else:
        res = train_and_evaluate(run, prep, pre_cfg.seed, ctx.exp_id, settings, key, art_pre,
                                 progress=ctx.progress, cancel=ctx.cancelled, log=ctx.log)
    h = res["headline"]
    ctx.log("info", f"test: F1={h['f1']:.4f} FPR={h['fpr']:.4%} TPR={h['recall']:.4f}")
    metrics = {**h, "val": res["val"], "fixed_fpr": res["fixed_fpr"], "per_category": res["per_category"], "multiclass": res["multiclass"],
               "curves": res["curves"], "timing": res["timing"], "model_info": res["model_info"], "tuning": res["tuning"]}
    for k in ("history", "convergence"):                      # deep models only
        if k in res:
            metrics[k] = res[k]
    meta = {"hardware": hardware_info(), "prepared_data_key": key, "prepared_from_cache": cached,
            "preprocessing_report": {k: prep.report[k] for k in ("config_hash", "split_sizes", "category_counts", "cleaning", "features_in", "imbalance", "warnings", "leakage_audit")} |
                                    {"pipeline": {k: v for k, v in prep.report["pipeline"].items() if k != "selected_features"}},
            "dataset": {"id": d.id, "name": d.name, "version": d.version, "sha256": d.sha256, "n_rows": d.n_rows}}
    return {"metrics_json": metrics, "meta_json": meta, "artifact_path": res["artifact_path"]}

"""Closed-set evaluation: train on known categories, test on the same categories (spec section 8 'ordinary' testing).

This is deliberately NOT called zero-day evaluation. Leave-one-attack-class-out and cross-dataset experiments live in
`loaco.py` and `cross_dataset.py`.
"""
from __future__ import annotations

from app.data.preprocessing import PreprocessingConfig
from app.data.prepared_store import get_or_prepare, store_key
from app.experiments.common import Run, base_meta, base_metrics, check_cancel, fit_evaluate, load_dataset, scaled
from app.services.job_runner import RunContext


def prepare(ctx: RunContext, dataset_id: int, pre_cfg: PreprocessingConfig):
    """Load the dataset and its prepared (cached) matrices. Shared by every experiment type."""
    settings = ctx.settings
    d, profile, adapter = load_dataset(ctx, dataset_id)
    ctx.log("info", f"dataset '{d.name}' v{d.version}: {d.n_rows:,} rows, family {adapter.family}; task={pre_cfg.task}, max_rows={pre_cfg.max_rows or 'all'}"
            + (f", withheld={pre_cfg.withheld_categories}" if pre_cfg.withheld_categories else ""))
    prep, cached = get_or_prepare(d, adapter, pre_cfg, settings, profile.get("binary_column"), progress=scaled(ctx, 0.0, 0.40))
    s = prep.report["split_sizes"]
    ctx.log("info", "prepared data " + ("loaded from cache" if cached else "built and cached") +
            f": train {s['train_after_resampling']:,}, val {s['val']:,}, test {s['test']:,}")
    check_cancel(ctx)
    key = store_key(d, pre_cfg)
    art_pre = str(settings.pipelines_dir / f"ds{d.id}_{pre_cfg.config_hash()}.joblib")
    return d, profile, adapter, prep, cached, key, art_pre


def run_closed_set(ctx: RunContext, dataset_id: int, pre_cfg: PreprocessingConfig, run: Run, resume: bool = False) -> dict:
    """Executed in the worker thread. Returns the fields to persist on the experiment record."""
    d, _, _, prep, cached, key, art_pre = prepare(ctx, dataset_id, pre_cfg)
    res = fit_evaluate(ctx, run, prep, pre_cfg.seed, ctx.settings, key, art_pre, resume)
    h = res["headline"]
    ctx.log("info", f"test: F1={h['f1']:.4f} FPR={h['fpr']:.4%} TPR={h['recall']:.4f}")
    return {"metrics": base_metrics(res, pre_cfg.task), "meta": base_meta(prep, key, cached, d), "artifact_path": res["artifact_path"]}

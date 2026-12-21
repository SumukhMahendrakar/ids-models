"""Shared plumbing for every experiment type: which family a model belongs to, how its run config is parsed, how it is
trained/evaluated, and how the stored metrics record is built. Closed-set, LOACO and cross-dataset experiments all go
through here, so every model is trained and scored by the same code whatever the protocol.
"""
from __future__ import annotations

from app.core.config import Settings
from app.core.store import Dataset
from app.data.dataset_mapping import DatasetAdapter, detect_family, get_adapter
from app.evaluation.metrics import score_distribution
from app.models.anomaly_detection.registry import ANOMALY_SPECS, AnomalyRunConfig
from app.models.deep_learning.config import DeepRunConfig
from app.models.deep_learning.registry import DEEP_SPECS
from app.models.traditional.registry import SPECS
from app.services.job_runner import RunContext
from app.training.hyperparameter_tuning import Cancelled
from app.training.trainer import RunConfig, hardware_info, train_and_evaluate

Run = RunConfig | DeepRunConfig | AnomalyRunConfig
ALL_MODELS = {**{k: ("traditional", s.display) for k, s in SPECS.items()},
              **{k: ("deep", s.display) for k, s in DEEP_SPECS.items()},
              **{k: ("anomaly", s.display) for k, s in ANOMALY_SPECS.items()}}
UNSUPERVISED = {"autoencoder", *ANOMALY_SPECS}


def family_of_model(key: str) -> str:
    return ALL_MODELS[key][0]


def parse_run(family: str | None, run_dict: dict) -> Run:
    return {"deep": DeepRunConfig, "anomaly": AnomalyRunConfig}.get(family or "", RunConfig)(**run_dict)


def make_run(model: str, **common) -> Run:
    fam = family_of_model(model)
    if fam == "anomaly":
        common = {k: v for k, v in common.items() if k != "tuning"}
    return parse_run(fam, {"model": model, **common})


def adapter_for(d: Dataset) -> DatasetAdapter:
    p = d.profile()
    return get_adapter(p["family_override"]) if p.get("family_override") else detect_family([c["name"] for c in p["columns"]])


def load_dataset(ctx: RunContext, dataset_id: int) -> tuple[Dataset, dict, DatasetAdapter]:
    d = ctx.store.dataset(dataset_id)
    if d is None:
        raise ValueError(f"Dataset {dataset_id} no longer exists")
    return d, d.profile(), adapter_for(d)


def scaled(ctx: RunContext, lo: float, hi: float):
    return lambda stage, frac: ctx.progress(stage, lo + (hi - lo) * (frac if frac is not None else 0.0))


def check_cancel(ctx: RunContext) -> None:
    if ctx.cancelled():
        raise Cancelled()


def portable_path(p: str | None, settings: Settings) -> str | None:
    """A path inside the project folder, stored relative to it (forward slashes) so saved files carry no machine paths."""
    if not p:
        return p
    from pathlib import Path
    try:
        return Path(p).resolve().relative_to(Path(settings.data_dir).resolve()).as_posix()
    except ValueError:
        return Path(p).name


def fit_evaluate(ctx: RunContext, run: Run, prep, seed: int, settings: Settings, key: str, art_pre: str, resume: bool = False) -> dict:
    art_pre = portable_path(art_pre, settings)
    if isinstance(run, DeepRunConfig):
        from app.training.deep_trainer import train_and_evaluate_deep   # lazy: torch is only needed for deep models
        return train_and_evaluate_deep(run, prep, seed, ctx.exp_id, settings, key, art_pre,
                                       progress=ctx.progress, cancel=ctx.cancelled, log=ctx.log, resume=resume)
    if isinstance(run, AnomalyRunConfig):
        from app.training.anomaly_trainer import train_and_evaluate_anomaly
        return train_and_evaluate_anomaly(run, prep, seed, ctx.exp_id, settings, key, art_pre,
                                          progress=ctx.progress, cancel=ctx.cancelled, log=ctx.log)
    return train_and_evaluate(run, prep, seed, ctx.exp_id, settings, key, art_pre,
                              progress=ctx.progress, cancel=ctx.cancelled, log=ctx.log)


def default_threshold(res: dict, task: str) -> float | None:
    """Score above which a row is flagged by the model's own decision rule (None for multiclass argmax decisions)."""
    if task != "binary":
        return None
    return 0.5 if res["_runtime"]["spec"].proba else 0.0


def base_metrics(res: dict, task: str) -> dict:
    h = res["headline"]
    m = {**h, "val": res["val"], "fixed_fpr": res["fixed_fpr"], "per_category": res["per_category"], "multiclass": res["multiclass"],
         "curves": res["curves"], "timing": res["timing"], "model_info": res["model_info"], "tuning": res["tuning"]}
    for k in ("history", "convergence"):                      # deep models only
        if k in res:
            m[k] = res[k]
    sc = res["_runtime"]["scores"]
    thr = {"default": default_threshold(res, task), **{f"fpr_{t}": op.get("threshold") for t, op in res["fixed_fpr"].items()}}
    m["score_distribution"] = score_distribution(sc["test"], sc["test_cat"], thr)
    return m


def base_meta(prep, key: str, cached: bool, d: Dataset) -> dict:
    keys = ("config_hash", "split_sizes", "category_counts", "cleaning", "features_in", "imbalance", "warnings", "leakage_audit", "loaco")
    return {"hardware": hardware_info(), "prepared_data_key": key, "prepared_from_cache": cached,
            "preprocessing_report": {k: prep.report.get(k) for k in keys} |
                                    {"pipeline": {k: v for k, v in prep.report["pipeline"].items() if k != "selected_features"}},
            "dataset": {"id": d.id, "name": d.name, "version": d.version, "sha256": d.sha256, "n_rows": d.n_rows}}

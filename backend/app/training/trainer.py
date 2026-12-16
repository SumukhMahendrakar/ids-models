"""Train + evaluate ONE traditional model on already-prepared (leakage-safe) matrices.

Pipeline: cap -> (tune on train subsample) -> fit on train -> score val & test -> metrics, fixed-FPR operating points
(thresholds from VALIDATION only), timings, peak memory, model artifact. Every cap that was applied is recorded.
"""
from __future__ import annotations

import hashlib
import json
import platform
import threading
import time
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd
import psutil
from pydantic import BaseModel, Field

from app.core.config import Settings
from app.data.preprocessing import PreparedData, class_aware_sample
from app.evaluation.metrics import FIXED_FPR_TARGETS, binary_metrics, curves, detection_at_fpr, multiclass_metrics
from app.models.traditional.registry import AlgoSpec, get_spec, sample_weights
from app.training.hyperparameter_tuning import Cancelled, TuningConfig, run_search


class RunConfig(BaseModel):
    model: str
    params: dict = Field(default_factory=dict)         # fixed hyperparameter overrides
    tuning: TuningConfig = Field(default_factory=TuningConfig)
    train_cap: int | None = Field(None, ge=1000)       # None -> algorithm default (None = full split for most)
    eval_cap: int | None = Field(None, ge=1000)
    no_caps: bool = False                              # ignore all default caps (e.g. SVM on the full split: very slow)
    fixed_fpr_targets: list[float] = Field(default_factory=lambda: list(FIXED_FPR_TARGETS))
    n_jobs: int = -1


class PeakMemory:
    """Samples process RSS in a background thread. Process-wide (includes the resident data), so read it as
    'peak RAM of the training process', not as the model's own footprint."""
    def __enter__(self):
        self._p, self._stop = psutil.Process(), threading.Event()
        self.start_mb = self.peak_mb = self._p.memory_info().rss / 1e6
        def watch():
            while not self._stop.wait(0.2):
                self.peak_mb = max(self.peak_mb, self._p.memory_info().rss / 1e6)
        self._t = threading.Thread(target=watch, daemon=True)
        self._t.start()
        return self
    def __exit__(self, *exc):
        self._stop.set(); self._t.join()
        self.peak_mb = max(self.peak_mb, self._p.memory_info().rss / 1e6)


def torch_info() -> dict:
    """Deep-learning runtime, or a note when PyTorch is not installed (deep models are then unavailable, nothing else is affected)."""
    try:
        import torch
    except ImportError:
        return {"torch": None, "deep_available": False, "devices": ["cpu"], "deep_note": "PyTorch is not installed; deep-learning models are disabled."}
    devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else []) + (["mps"] if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else [])
    out = {"torch": torch.__version__, "deep_available": True, "devices": devs, "deep_note": None}
    if torch.cuda.is_available():
        out["gpu"] = f"{torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB)"
    return out


def hardware_info() -> dict:
    import lightgbm, sklearn, xgboost
    vm = psutil.virtual_memory()
    return {"platform": platform.platform(), "python": platform.python_version(), "cpu_logical": psutil.cpu_count(),
            "cpu_physical": psutil.cpu_count(logical=False), "ram_gb": round(vm.total / 1e9, 1), "gpu": "not used by traditional ML (CPU)",
            "libs": {"numpy": np.__version__, "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__, "lightgbm": lightgbm.__version__},
            **torch_info()}


def _subsample(X, y, cap: int | None, seed: int):
    if not cap or cap >= len(y):
        return X, y, np.arange(len(y))
    idx = class_aware_sample(pd.DataFrame({"c": y}), "c", cap, seed).index.to_numpy()
    return X[idx], y[idx], idx


def _raw_scores(model, X, spec: AlgoSpec) -> np.ndarray:
    return model.predict_proba(X) if spec.proba else model.decision_function(X)


def score_rows(model, X: np.ndarray, present: np.ndarray, n_classes: int, spec: AlgoSpec, task: str, benign_idx: int,
               batch: int = 50_000) -> tuple[np.ndarray, np.ndarray]:
    """Return (predicted label per row in ORIGINAL label space, malicious-ness score per row)."""
    preds, scores = [], []
    for i in range(0, len(X), batch):
        raw = np.asarray(_raw_scores(model, X[i:i + batch], spec))
        if task == "binary":
            s = raw[:, 1] if spec.proba else raw
            preds.append((s >= (0.5 if spec.proba else 0.0)).astype(int))
            scores.append(s)
        else:
            full = np.full((len(raw), n_classes), 0.0 if spec.proba else raw.min() - 1.0)
            full[:, present] = raw
            preds.append(full.argmax(1))
            if spec.proba:
                scores.append(1.0 - full[:, benign_idx])
            else:
                others = np.delete(full, benign_idx, axis=1)
                scores.append(others.max(1) - full[:, benign_idx])
    return np.concatenate(preds), np.concatenate(scores)


def _single_latency_ms(model, X, spec: AlgoSpec, n: int = 100) -> float:
    n = min(n, len(X))
    saved = model.get_params().get("n_jobs") if hasattr(model, "get_params") else None
    if saved is not None:
        model.set_params(n_jobs=1)  # one-row calls should not pay thread start-up for parallelism
    try:
        t = time.perf_counter()
        for i in range(n):
            _raw_scores(model, X[i:i + 1], spec)
        return (time.perf_counter() - t) / n * 1000
    finally:
        if saved is not None:
            model.set_params(n_jobs=saved)


def evaluate_fitted(model, spec, prep: PreparedData, present: np.ndarray, seed: int, eval_cap: int | None,
                    fixed_targets: list[float], tick: Callable[[str, float], None], check: Callable[[], None]) -> dict:
    """Score validation (for thresholds) and test (for the reported result) and compute all metrics.
    `spec` only needs `.proba` (True: predict_proba; False: decision_function). Used by traditional AND deep models."""
    classes, task = prep.classes, prep.report["task"]
    n_classes, benign_idx = len(classes), classes.index("Benign")
    check()
    tick("scoring validation and test splits", 0.86)
    Xv, yv, vi = _subsample(prep.X_val, prep.y_val, eval_cap, seed)
    Xte, yte, ti = _subsample(prep.X_test, prep.y_test, eval_cap, seed)
    catt = prep.cat_test[ti]
    pv, sv = score_rows(model, Xv, present, n_classes, spec, task, benign_idx)
    t0 = time.perf_counter()
    pt, st = score_rows(model, Xte, present, n_classes, spec, task, benign_idx)
    predict_s = time.perf_counter() - t0
    lat_single = _single_latency_ms(model, Xte, spec)
    if task == "binary":
        bv_true, bv_pred, bt_true, bt_pred = yv, pv, yte, pt
    else:
        bv_true, bv_pred = (yv != benign_idx).astype(int), (pv != benign_idx).astype(int)
        bt_true, bt_pred = (yte != benign_idx).astype(int), (pt != benign_idx).astype(int)
    per_cat = {}
    for c in np.unique(catt):
        m = catt == c
        per_cat[str(c)] = {"n": int(m.sum()), "flagged_rate": float(bt_pred[m].mean())}   # recall for attacks, FPR for Benign
    return {"headline": binary_metrics(bt_true, bt_pred, st), "val": binary_metrics(bv_true, bv_pred, sv),
            "fixed_fpr": {f"{t:g}": detection_at_fpr(bv_true, sv, bt_true, st, t) for t in fixed_targets}, "per_category": per_cat,
            "multiclass": multiclass_metrics(yte, pt, classes) if task == "multiclass" else None, "curves": curves(bt_true, st),
            "predict_s": predict_s, "latency_single": lat_single,
            "eval_rows": {"val": int(len(yv)), "test": int(len(yte)), "val_total": int(len(prep.y_val)), "test_total": int(len(prep.y_test))},
            # raw per-row outputs (NOT persisted): used by the unseen-attack and cross-dataset analyses and score distributions
            "scores": {"val": sv, "val_y": bv_true, "test": st, "test_y": bt_true, "test_pred": bt_pred, "test_cat": catt}}


def tuning_cache_path(settings: Settings, key: str) -> Path:
    return settings.artifacts_dir / "tuning" / f"{key}.json"


def train_and_evaluate(run: RunConfig, prep: PreparedData, seed: int, exp_id: str, settings: Settings,
                       data_key: str, preprocessing_artifact: str | None = None,
                       progress: Callable[[str, float], None] | None = None,
                       cancel: Callable[[], bool] | None = None, log: Callable[..., None] | None = None) -> dict:
    say = log or (lambda *a, **k: None)
    tick = progress or (lambda *_: None)
    def check():
        if cancel and cancel():
            raise Cancelled()

    spec = get_spec(run.model)
    classes, task = prep.classes, prep.report["task"]
    n_classes = len(classes)
    benign_idx = classes.index("Benign")
    cw = prep.class_weight if spec.weight_mode != "none" else None

    # ---- caps (recorded, never silent)
    tr_cap = None if run.no_caps else (run.train_cap or spec.train_cap)
    ev_cap = None if run.no_caps else (run.eval_cap or spec.eval_cap)
    Xtr, ytr, _ = _subsample(prep.X_train, prep.y_train, tr_cap, seed)
    if tr_cap and len(ytr) < len(prep.y_train):
        say("info", f"{spec.display}: training on a class-aware subsample of {len(ytr):,} / {len(prep.y_train):,} rows (cap {tr_cap:,})")
    present = np.unique(ytr)
    if task == "binary" and len(present) < 2:
        raise ValueError("Training split contains a single class")
    y_fit = np.searchsorted(present, ytr)                      # contiguous labels for boosting libraries
    remap_cw = {int(np.searchsorted(present, k)): v for k, v in (cw or {}).items() if k in set(present.tolist())} or None

    def factory(over: dict):
        return spec.build({**spec.defaults, **run.params, **over}, remap_cw if spec.weight_mode == "native" else None, seed, run.n_jobs)

    # ---- tuning (train subsample only), cached by content key so interrupted runs do not repeat it
    tuning, params = None, {**spec.defaults, **run.params}
    t_tune = 0.0
    if run.tuning.method != "none":
        check()
        tkey = hashlib.sha256(json.dumps([data_key, run.model, run.tuning.model_dump(), run.params, tr_cap, seed], sort_keys=True, default=str).encode()).hexdigest()[:16]
        cache = tuning_cache_path(settings, tkey)
        if run.tuning.use_cache and cache.exists():
            tuning = json.loads(cache.read_text())
            tuning["from_cache"] = True
            say("info", f"{spec.display}: tuning loaded from cache ({tkey})")
            tick("tuning (cached)", 0.70)
        else:
            t0 = time.perf_counter()
            tuning = run_search(spec, factory, Xtr, y_fit, remap_cw, run.tuning, seed, task,
                                progress=lambda f, m: tick(m, 0.40 + 0.30 * f), cancel=cancel)
            t_tune = time.perf_counter() - t0
            tuning["from_cache"] = False
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(tuning))
        params = {**params, **tuning["best_params"]}
        say("info", f"{spec.display}: best params {tuning['best_params']} (cv {tuning['scoring']}={tuning['best_cv_score']:.4f})")

    # ---- final fit
    check()
    tick(f"fitting {spec.display} on {len(ytr):,} rows", 0.72)
    model = spec.build(params, remap_cw if spec.weight_mode == "native" else None, seed, run.n_jobs)
    fit_kw = {}
    if spec.weight_mode == "sample_weight":
        w = sample_weights(y_fit, remap_cw)
        if w is not None:
            fit_kw["sample_weight"] = w
    with PeakMemory() as mem:
        t0 = time.perf_counter()
        model.fit(Xtr, y_fit, **fit_kw)
        train_s = time.perf_counter() - t0
    say("info", f"{spec.display}: fit in {train_s:.1f}s, peak RSS {mem.peak_mb:.0f} MB")

    # ---- scoring + metrics (shared with the deep-learning trainer so every model family is evaluated identically)
    ev = evaluate_fitted(model, spec, prep, present, seed, ev_cap, run.fixed_fpr_targets, tick, check)
    result = {
        "headline": ev["headline"], "val": ev["val"], "fixed_fpr": ev["fixed_fpr"], "per_category": ev["per_category"],
        "multiclass": ev["multiclass"], "curves": ev["curves"],
        "timing": {"tuning_s": round(t_tune, 2), "train_s": round(train_s, 2), "predict_s_test": round(ev["predict_s"], 3),
                   "latency_ms_batch": round(ev["predict_s"] / max(ev["eval_rows"]["test"], 1) * 1000, 5), "latency_ms_single": round(ev["latency_single"], 4),
                   "throughput_samples_per_s": round(ev["eval_rows"]["test"] / max(ev["predict_s"], 1e-9), 1),
                   "peak_rss_mb": round(mem.peak_mb, 1), "rss_before_fit_mb": round(mem.start_mb, 1)},
        "tuning": tuning,
        "model_info": {"algorithm": spec.display, "params": {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()},
                       "train_rows_used": int(len(ytr)), "train_rows_total": int(len(prep.y_train)), "train_cap": tr_cap,
                       "eval_rows": {**ev["eval_rows"], "eval_cap": ev_cap},
                       "weight_mode": spec.weight_mode, "scale_notes": spec.notes, "present_classes": present.tolist()},
    }

    # ---- persist model
    tick("saving model artifact", 0.95)
    art = settings.models_dir / f"{exp_id}.joblib"
    art.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "present_classes": present, "classes": classes, "task": task, "algorithm": run.model,
                 "run_config": run.model_dump(), "preprocessing_artifact": preprocessing_artifact, "seed": seed}, art, compress=3)
    result["model_info"]["size_mb"] = round(art.stat().st_size / 1e6, 3)
    result["artifact_path"] = str(art)
    result["_runtime"] = {"model": model, "spec": spec, "present": present, "scores": ev["scores"]}   # in-memory only
    return result


def load_model(path: str | Path) -> dict:
    return joblib.load(path)

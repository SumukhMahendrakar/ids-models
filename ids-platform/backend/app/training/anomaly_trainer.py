"""Train + evaluate ONE benign-only anomaly detector (Isolation Forest / One-Class SVM) on the shared prepared matrices.

Protocol (identical to the Phase 4 autoencoder):
  fit on BENIGN training rows only -> threshold = percentile of BENIGN validation scores -> shared evaluation code
  (`trainer.evaluate_fitted`), so metrics, fixed-FPR operating points and per-category rates are computed exactly as for
  every supervised model.
"""
from __future__ import annotations

import time
from typing import Callable

import joblib
import numpy as np

from app.core.config import Settings
from app.data.preprocessing import PreparedData
from app.models.anomaly_detection.registry import AnomalyModel, AnomalyRunConfig, get_anomaly_spec
from app.training.hyperparameter_tuning import Cancelled
from app.training.trainer import PeakMemory, evaluate_fitted


def train_and_evaluate_anomaly(run: AnomalyRunConfig, prep: PreparedData, seed: int, exp_id: str, settings: Settings,
                               data_key: str, preprocessing_artifact: str | None = None,
                               progress: Callable[[str, float], None] | None = None,
                               cancel: Callable[[], bool] | None = None, log: Callable[..., None] | None = None) -> dict:
    say = log or (lambda *a, **k: None)
    tick = progress or (lambda *_: None)

    def check():
        if cancel and cancel():
            raise Cancelled()

    spec = get_anomaly_spec(run.model)
    classes, task = prep.classes, prep.report["task"]
    if task != "binary":
        raise ValueError(f"{spec.display} is a binary anomaly detector (Benign vs anomalous). Use task='binary'.")
    benign = classes.index("Benign")

    # ---- benign-only training rows (attack rows of the training split are never used)
    idx = np.flatnonzero(prep.y_train == benign)
    if len(idx) == 0:
        raise ValueError("The training split has no benign rows")
    tr_cap = None if run.no_caps else (run.train_cap or spec.train_cap)
    if tr_cap and len(idx) > tr_cap:
        idx = np.sort(np.random.default_rng(seed).choice(idx, tr_cap, replace=False))
        say("info", f"{spec.display}: fitting on a random sample of {tr_cap:,} benign training rows (cap)")
    Xb = prep.X_train[idx]
    params = {**spec.defaults, **run.params}
    check()
    tick(f"fitting {spec.display} on {len(Xb):,} benign rows", 0.50)
    est = spec.build(params, seed, run.n_jobs)
    with PeakMemory() as mem:
        t0 = time.perf_counter()
        est.fit(Xb)
        train_s = time.perf_counter() - t0
    say("info", f"{spec.display}: fit on {len(Xb):,} BENIGN rows in {train_s:.1f}s (attack rows ignored)")

    # ---- threshold from BENIGN validation scores only
    check()
    model = AnomalyModel(run.model, est)
    vb = prep.X_val[prep.y_val == benign]
    if len(vb) == 0:
        raise ValueError("Validation split has no benign rows to calibrate the threshold")
    model.threshold = float(np.percentile(model.anomaly_score(vb), run.threshold_percentile))
    say("info", f"threshold = {run.threshold_percentile}th percentile of benign validation score = {model.threshold:.5f}")

    ev_cap = None if run.no_caps else (run.eval_cap or spec.eval_cap)
    ev = evaluate_fitted(model, spec, prep, np.arange(2), seed, ev_cap, run.fixed_fpr_targets, tick, check)
    n_test = max(ev["eval_rows"]["test"], 1)
    result = {
        "headline": ev["headline"], "val": ev["val"], "fixed_fpr": ev["fixed_fpr"], "per_category": ev["per_category"],
        "multiclass": None, "curves": ev["curves"],
        "timing": {"tuning_s": 0.0, "train_s": round(train_s, 2), "predict_s_test": round(ev["predict_s"], 3),
                   "latency_ms_batch": round(ev["predict_s"] / n_test * 1000, 5), "latency_ms_single": round(ev["latency_single"], 4),
                   "throughput_samples_per_s": round(n_test / max(ev["predict_s"], 1e-9), 1),
                   "peak_rss_mb": round(mem.peak_mb, 1), "rss_before_fit_mb": round(mem.start_mb, 1)},
        "tuning": None,
        "model_info": {"algorithm": spec.display, "params": {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()},
                       "unsupervised": True, "threshold": model.threshold,
                       "threshold_rule": f"{run.threshold_percentile}th percentile of benign validation anomaly score",
                       "train_rows_used": int(len(Xb)), "train_rows_total": int(len(prep.y_train)), "train_cap": tr_cap,
                       "eval_rows": {**ev["eval_rows"], "eval_cap": ev_cap}, "weight_mode": "none (benign-only)",
                       "scale_notes": spec.notes, "present_classes": None,
                       "tuning_note": "No label-driven tuning for benign-only detectors; fixed documented defaults are used."},
    }
    tick("saving model artifact", 0.95)
    art = settings.models_dir / f"{exp_id}.joblib"
    art.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "classes": classes, "task": task, "algorithm": run.model, "run_config": run.model_dump(),
                 "preprocessing_artifact": preprocessing_artifact, "seed": seed}, art, compress=3)
    result["model_info"]["size_mb"] = round(art.stat().st_size / 1e6, 3)
    result["artifact_path"] = str(art)
    result["_runtime"] = {"model": model, "spec": spec, "present": np.arange(2), "scores": ev["scores"]}
    return result

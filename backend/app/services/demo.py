"""Live demo: every trained baseline model judges the same network flow, side by side.

Loaded once, in a background thread at start-up (status: starting -> ready | error):
  * per dataset, the closed-set binary baseline = the preprocessing configuration with the most completed models;
  * that configuration's cached TEST split (rows no model was trained, tuned or calibrated on) and fitted pipeline;
  * the newest completed model of each algorithm for that configuration, and its stored thresholds.
A demo request picks a test row and scores it with every model at two operating points:
  * default: the model's own decision rule (probability >= 0.5, or the calibrated anomaly threshold);
  * 1% FPR: the threshold chosen on the validation split to give a 1% false-positive rate (stored with the run).
Human-readable feature values are recovered by inverting the fitted scaler (and log transform) of the pipeline.
"""
from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
import time
from dataclasses import dataclass, field

import joblib
import numpy as np

from app.core.config import Settings
from app.core.store import Experiment, Store
from app.data.preprocessing import PreprocessingConfig
from app.experiments.common import ALL_MODELS, UNSUPERVISED, family_of_model

log = logging.getLogger(__name__)
ORDER = list(ALL_MODELS)            # catalogue order: traditional, deep, anomaly


@dataclass
class DemoModel:
    key: str
    display: str
    family: str
    experiment_id: str
    model: object
    proba: bool
    present: np.ndarray
    thresholds: dict            # {"default": float, "fpr1": float | None}
    fpr1_note: str | None
    test_metrics: dict


@dataclass
class DemoSet:
    dataset_id: int
    dataset_name: str
    family: str
    config_hash: str
    X: np.ndarray
    cat: np.ndarray
    y: np.ndarray
    readable: np.ndarray | None
    readable_names: list[str]
    models: list[DemoModel] = field(default_factory=list)
    sampled: bool = False            # True: rows come from the committed results/demo sample, not the full test split


def baselines(store: Store) -> dict[int, list[Experiment]]:
    """Per dataset: the completed closed-set binary runs of the preprocessing config with the most distinct models
    (the newest run of each model). Shared by the demo and the results page so both always show the same models."""
    groups: dict[tuple[int, str], dict[str, Experiment]] = {}
    for e in sorted(store.experiments(status="completed", types=("closed_set",)), key=lambda e: e.created_at):
        pre = (e.config or {}).get("preprocessing") or {}
        if pre.get("task") != "binary" or not e.artifact_path or not e.dataset_id:
            continue
        h = PreprocessingConfig(**pre).config_hash()
        groups.setdefault((e.dataset_id, h), {})[e.model_name] = e
    best: dict[int, list[Experiment]] = {}
    for (ds, _), by_model in groups.items():
        if len(by_model) > len(best.get(ds, [])):
            best[ds] = list(by_model.values())
    return best


class DemoService:
    def __init__(self, store: Store, settings: Settings):
        self.store, self.settings = store, settings
        self.state, self.message = "starting", "Loading trained models and test data…"
        self.sets: dict[int, DemoSet] = {}
        self._seen: set[str] = set()          # baseline runs considered at the last load (loaded or not)
        self._lock = threading.Lock()

    def start(self) -> None:
        threading.Thread(target=self._load_all, name="demo-loader", daemon=True).start()

    # ------------------------------------------------------------------ loading
    def _load_all(self) -> None:
        t0 = time.perf_counter()
        try:
            sets = {}
            base = baselines(self.store)
            self._seen = {e.id for exps in base.values() for e in exps}
            for ds_id, exps in base.items():
                s = self._load_set(ds_id, exps)
                if s is not None and s.models:
                    sets[ds_id] = s
            with self._lock:
                self.sets = sets
                self.state = "ready"
                self.message = (f"{sum(len(s.models) for s in sets.values())} models on {len(sets)} dataset(s) "
                                f"loaded in {time.perf_counter() - t0:.1f}s" if sets else
                                "No completed baseline experiments yet: train models in the Lab first.")
            log.info("demo ready", extra={"ctx": {"datasets": len(sets), "s": round(time.perf_counter() - t0, 1)}})
        except Exception as e:  # never take the server down: the site shows the error
            log.exception("demo loading failed")
            self.state, self.message = "error", f"Could not load the demo models: {e}"

    def reload(self) -> None:
        self.state, self.message = "starting", "Reloading trained models…"
        self.start()

    def _load_set(self, ds_id: int, exps: list[Experiment]) -> DemoSet | None:
        d = self.store.dataset(ds_id)
        if d is None:
            return None
        cfg = PreprocessingConfig(**exps[0].config["preprocessing"])
        from app.data.prepared_store import store_key
        folder = self.settings.artifacts_dir / "prepared" / store_key(d, cfg)
        pipe_path = self.settings.pipelines_dir / f"ds{d.id}_{cfg.config_hash()}.joblib"
        sample_path = self.settings.results_dir / "demo" / f"ds{d.id}_{cfg.config_hash()}.npz"
        if not pipe_path.exists():
            log.warning("demo: fitted pipeline missing", extra={"ctx": {"dataset": ds_id}})
            return None
        if (folder / "COMPLETE").exists():                               # full test split (the machine that trained)
            z = np.load(folder / "arrays.npz", allow_pickle=True)      # lazy: only the test arrays are read
            X, y, cat = z["X_test"], z["y_test"], z["cat_test"].astype(str)
            if not self.settings.read_only:
                _write_sample(sample_path, X, y, cat, seed=cfg.seed)
            sampled = False
        elif sample_path.exists():                                       # a fresh clone: the committed sample
            z = np.load(sample_path, allow_pickle=False)
            X, y, cat = z["X"], z["y"], z["cat"].astype(str)
            sampled = True
        else:
            log.warning("demo: no test rows available", extra={"ctx": {"dataset": ds_id}})
            return None
        pipe = joblib.load(pipe_path)["pipeline"]
        readable, names = _readable(pipe, X)
        from app.data.dataset_mapping import detect_family, get_adapter
        p = d.profile()
        fam = (get_adapter(p["family_override"]) if p.get("family_override") else detect_family([c["name"] for c in p["columns"]])).family
        s = DemoSet(ds_id, d.name, fam, cfg.config_hash(), X, cat, y, readable, names)
        s.sampled = sampled
        for e in sorted(exps, key=lambda e: ORDER.index(e.model_name) if e.model_name in ORDER else 99):
            try:
                s.models.append(self._load_model(e))
            except Exception as ex:  # one unreadable artifact must not hide the others
                log.warning("demo: model not loaded", extra={"ctx": {"experiment": e.id, "error": str(ex)}})
        return s

    def _load_model(self, e: Experiment) -> DemoModel:
        fam = e.family or family_of_model(e.model_name)
        m = e.metrics or {}
        op = (m.get("fixed_fpr") or {}).get("0.01") or {}
        fx = op.get("threshold")
        if fam == "deep":
            from app.training.deep_trainer import load_deep_model
            model = load_deep_model(e.artifact_path, device="cpu")
            proba = e.model_name != "autoencoder"
            present = model.present if model.present is not None else np.arange(2)
        else:
            art = joblib.load(e.artifact_path)
            model = art["model"]
            if fam == "anomaly":
                proba, present = False, np.arange(2)
            else:
                from app.models.traditional.registry import get_spec
                proba, present = get_spec(e.model_name).proba, np.asarray(art["present_classes"])
        h = {k: m.get(k) for k in ("f1", "precision", "recall", "fpr", "roc_auc")}
        return DemoModel(e.model_name, ALL_MODELS.get(e.model_name, (fam, e.model_name))[1], fam, e.id, model, proba, present,
                         {"default": 0.5 if proba else 0.0, "fpr1": fx}, None if fx is not None else op.get("reason"), h)

    # ------------------------------------------------------------------ requests
    def status(self) -> dict:
        # new baseline runs finished since loading (e.g. training continues in the background): load them
        if self.state == "ready" and {e.id for exps in baselines(self.store).values() for e in exps} != self._seen:
            self.reload()
        with self._lock:
            sets = list(self.sets.values())
        return {"state": self.state, "message": self.message,
                "datasets": [{"dataset_id": s.dataset_id, "name": s.dataset_name, "family": s.family, "test_rows": int(len(s.y)),
                              "sampled": s.sampled, "categories": _counts(s.cat), "models": [{"key": m.key, "display": m.display, "family": m.family}
                                                                       for m in s.models]} for s in sets]}

    def run(self, dataset_id: int, index: int | None, category: str | None, seed: int | None) -> dict:
        if self.state != "ready":
            raise RuntimeError(self.message)
        s = self.sets.get(dataset_id)
        if s is None:
            raise KeyError(f"No trained baseline for dataset {dataset_id}")
        rng = np.random.default_rng(seed)
        if index is None:
            pool = np.flatnonzero(s.cat == category) if category else np.arange(len(s.y))
            if len(pool) == 0:
                raise ValueError(f"No test rows of category '{category}'")
            index = int(rng.choice(pool))
        if not 0 <= index < len(s.y):
            raise IndexError(f"Row {index} is outside the test split (0 to {len(s.y) - 1})")
        x = s.X[index:index + 1]
        out = []
        for m in s.models:
            t0 = time.perf_counter()
            raw = np.asarray(m.model.predict_proba(x) if m.proba else m.model.decision_function(x))
            score = float(raw[0, 1] if m.proba else raw[0])
            ms = (time.perf_counter() - t0) * 1000
            verdicts = {k: (None if t is None else bool(score >= t)) for k, t in m.thresholds.items()}
            out.append({"key": m.key, "display": m.display, "family": m.family, "experiment_id": m.experiment_id,
                        "score": score, "score_kind": "probability of attack" if m.proba else ("anomaly score minus threshold" if m.family == "anomaly" or m.key == "autoencoder" else "decision score (distance from the boundary)"),
                        "thresholds": m.thresholds, "fpr1_note": m.fpr1_note, "verdict": verdicts, "ms": round(ms, 3), "test_metrics": m.test_metrics})
        feats = ([{"name": n, "value": _jsonable(v)} for n, v in zip(s.readable_names, s.readable[index])] if s.readable is not None else [])
        truth = s.cat[index]
        return {"dataset_id": s.dataset_id, "dataset_name": s.dataset_name, "index": index, "test_rows": int(len(s.y)), "sampled": s.sampled,
                "true_category": truth, "true_is_attack": bool(s.y[index] == 1), "features": feats, "predictions": out,
                "source": "held-out test split (never used for training, tuning or threshold calibration)"}


def _counts(cat: np.ndarray) -> dict[str, int]:
    v, c = np.unique(cat, return_counts=True)
    return {str(a): int(b) for a, b in sorted(zip(v, c), key=lambda t: -t[1])}


def _jsonable(v):
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return None if not np.isfinite(f) else (int(round(f)) if f == round(f) else f)
    return v.item() if hasattr(v, "item") else v


def _sig(v: np.ndarray, digits: int) -> np.ndarray:
    mag = np.floor(np.log10(np.where(v == 0, 1, np.abs(v))))
    f = 10.0 ** (digits - 1 - mag)
    return np.round(v * f) / f


def _readable(pipe, X: np.ndarray) -> tuple[np.ndarray | None, list[str]]:
    """Undo scaling/log on numeric columns and one-hot on categorical ones (only when no PCA/selection reshaped them)."""
    try:
        if pipe.pca_ is not None or len(pipe.keep_idx_) != len(pipe.encoded_names_):
            return None, []
        n = len(pipe.num_cols_)
        cols: list[np.ndarray] = []
        names: list[str] = []
        if n:
            Z = X[:, :n].astype("float64")
            if pipe.scaler_ is not None:
                Z = pipe.scaler_.inverse_transform(Z)
            if pipe.cfg.log_transform:
                Z = np.sign(Z) * np.expm1(np.abs(Z))
            # float32 storage leaves tiny noise (113.9993 for 114): a column that is whole-numbered on >= 99% of the
            # test rows (counts, bytes, ports) is a count column, so it is rounded; other columns keep 4 significant digits
            near = np.abs(Z - np.round(Z)) < np.maximum(0.01, 1e-4 * np.abs(Z))     # float error grows with magnitude
            for i in range(n):
                Z[:, i] = np.round(Z[:, i]) if near[:, i].mean() >= 0.99 else _sig(Z[:, i], 4)
            cols += [Z[:, i] for i in range(n)]
            names += list(pipe.num_cols_)
        if pipe.cat_cols_:
            out_names = list(pipe.ohe_.get_feature_names_out(pipe.cat_cols_))   # grouped per column, in column order
            pos = 0
            for col in pipe.cat_cols_:
                labels = []
                while pos + len(labels) < len(out_names) and out_names[pos + len(labels)].startswith(f"{col}_"):
                    labels.append(out_names[pos + len(labels)][len(col) + 1:])
                block = X[:, n + pos:n + pos + len(labels)]
                cols.append(np.array([labels[i] for i in block.argmax(1)], dtype=object))
                names.append(col)
                pos += len(labels)
        out = np.empty((len(X), len(cols)), dtype=object)
        for j, c in enumerate(cols):
            out[:, j] = c
        cat_first = [i for i, nm in enumerate(names) if nm in pipe.cat_cols_] + [i for i, nm in enumerate(names) if nm not in pipe.cat_cols_]
        return out[:, cat_first], [names[i] for i in cat_first]
    except Exception:  # readable values are a convenience; the demo still works without them
        log.warning("demo: could not invert the pipeline for display", exc_info=True)
        return None, []


SAMPLE_PER_CATEGORY = 400


def _write_sample(path: Path, X: np.ndarray, y: np.ndarray, cat: np.ndarray, seed: int) -> None:
    """Keep up to SAMPLE_PER_CATEGORY test rows of every category under results/demo/, so a fresh clone (no cache/)
    still has real test rows for the demo. Rewritten only when missing."""
    if path.exists():
        return
    rng = np.random.default_rng(seed)
    keep = np.sort(np.concatenate([rng.choice(ix, min(len(ix), SAMPLE_PER_CATEGORY), replace=False)
                                   for ix in (np.flatnonzero(cat == c) for c in np.unique(cat))]))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, X=X[keep].astype(np.float32), y=y[keep], cat=cat[keep].astype(str), test_index=keep)
    os.replace(tmp, path)

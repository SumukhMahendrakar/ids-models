"""Phase 6: evaluate the hybrid supervised + anomaly detector, with its ablation, on every completed split.

Nothing is retrained. For each prepared split that already has completed runs (closed-set,
leave-one-attack-class-out and cross-dataset runs), the saved supervised model and the saved benign-only anomaly detector of
that same split score its validation and test rows. Fusion thresholds are calibrated on validation only (see
``app.models.hybrid.fusion``); the test split is used once, for the reported numbers.

Which pair is "the" hybrid is decided per dataset before looking at any test data: the supervised model with the best
validation F1 and the anomaly detector with the best validation ROC-AUC on the closed-set baseline. Every other pair
is also evaluated and stored (``pairs``) so the choice can be checked.

Each split gets one experiment record of type ``hybrid``; re-running replaces them.
"""
from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Callable

import joblib
import numpy as np

from app.core.config import Settings
from app.core.store import Experiment, Store
from app.evaluation.metrics import MIN_ALLOWED_FALSE_POSITIVES, binary_metrics, unseen_report
from app.training.trainer import hardware_info
from app.models.hybrid.fusion import ABLATIONS, STATES, STRATEGIES, BenignPercentile, Params, alerts, calibrate, default_params, states

SUPERVISED = ("xgboost", "lightgbm", "random_forest", "logistic_regression", "mlp")
ANOMALY = ("autoencoder", "isolation_forest", "one_class_svm")
TARGETS = {"0.01": 0.01, "0.001": 0.001}
HEADLINE = ("rule_based", "0.01")            # "our method" in tables: rule-based fusion calibrated at 1% false alarms
BASE_TYPES = ("closed_set", "loaco", "cross_dataset")


def raw_scorer(e: Experiment, device: str = "cpu") -> Callable[[np.ndarray], np.ndarray]:
    """Attack probability (supervised) or anomaly score minus the detector's own threshold (anomaly)."""
    if e.model_name in ("mlp", "autoencoder"):
        from app.training.deep_trainer import load_deep_model
        m = load_deep_model(e.artifact_path, device=device)
        if e.model_name == "autoencoder":
            return m.decision_function
        col = list(m.present if m.present is not None else [0, 1]).index(1)
        return lambda X: m.predict_proba(X)[:, col]
    art = joblib.load(e.artifact_path)
    m = art["model"]
    if e.model_name in ANOMALY:
        return m.decision_function
    col = list(art["present_classes"]).index(1)
    return lambda X: m.predict_proba(X)[:, col]


def select_pair(closed: list[Experiment]) -> tuple[str, str]:
    """Validation-only choice of the headline pair from a dataset's closed-set baseline runs."""
    val = lambda e, k: ((e.metrics or {}).get("val") or {}).get(k) or 0.0
    sup = max((e for e in closed if e.model_name in SUPERVISED), key=lambda e: val(e, "f1"))
    ano = max((e for e in closed if e.model_name in ANOMALY), key=lambda e: val(e, "roc_auc"))
    return sup.model_name, ano.model_name


def _summ(m: dict) -> dict:
    return {k: m.get(k) for k in ("f1", "precision", "recall", "fpr", "accuracy", "tp", "fp", "tn", "fn")}


def evaluate_pair(sv, st, av, at, y_val, y_test, cat_test, sup_default: float, ano_default: float,
                  withheld: list[str], full: bool = True) -> dict:
    """All variants of one supervised/anomaly pair on one split. sv/st, av/at: raw validation/test scores."""
    bs, ba = BenignPercentile(sv[y_val == 0]), BenignPercentile(av[y_val == 0])
    qs_v, qs_t, qa_v, qa_t = bs(sv), bs(st), ba(av), ba(at)
    n_ben_val = int((y_val == 0).sum())
    sq, aq = bs.at(sup_default), ba.at(ano_default)
    out = {}
    strategies = (STRATEGIES + ABLATIONS) if full else (HEADLINE[0],)
    for strat in strategies:
        cand = {}
        if full:
            if strat == "supervised_only":
                cand["uncalibrated"] = (Params(s=sq), None)
            elif strat == "anomaly_only":
                cand["uncalibrated"] = (Params(s=2.0, a_hi=aq), None)
            else:
                cand["uncalibrated"] = (default_params(sq, aq), None)
        for name, t in TARGETS.items():
            if full or name == HEADLINE[1]:
                cand[name] = calibrate(strat, qs_v, qa_v, y_val, t)
        for name, (p, val_fpr) in cand.items():
            stt = states(strat, qs_t, qa_t, p)
            pred = (stt > 0).astype(int)
            v = {"params": p.as_dict(), "val_fpr": val_fpr if val_fpr is not None else float(alerts(strat, qs_v[y_val == 0], qa_v[y_val == 0], p).mean()),
                 "test": _summ(binary_metrics(y_test, pred))}
            if name in TARGETS:
                v["reliable"] = n_ben_val * TARGETS[name] >= MIN_ALLOWED_FALSE_POSITIVES
                if not v["reliable"]:
                    v["reason"] = (f"only {n_ben_val} validation benign rows: fewer than {MIN_ALLOWED_FALSE_POSITIVES} false alarms "
                                   f"expected at {TARGETS[name]:.1%}, so the operating point is not reliable")
            if withheld:
                v["unseen"] = unseen_report(pred, pred, cat_test, withheld, {})["default_threshold"]
            if full:
                v["states_by_category"] = {c: {STATES[i]: int(((cat_test == c) & (stt == i)).sum()) for i in range(len(STATES))}
                                           for c in np.unique(cat_test)}
            out[f"{strat}@{name}"] = v
    return out


def _splits(store: Store) -> dict[tuple[str, int, str], dict[str, Experiment]]:
    """(type, dataset, prepared key) -> {model: newest completed run}."""
    out: dict = defaultdict(dict)
    for e in sorted(store.experiments(status="completed", types=BASE_TYPES), key=lambda e: e.created_at):
        key = (e.meta or {}).get("prepared_data_key")
        if e.experiment_type == "cross_dataset" and key:
            key = f"{key}__ds{e.config.get('test_dataset_id')}"         # same training split, other dataset as test
        if key and e.artifact_path and e.model_name in SUPERVISED + ANOMALY and e.seed == 42:
            if (e.config.get("preprocessing") or {}).get("task") == "binary":
                out[(e.experiment_type, e.dataset_id, key)][e.model_name] = e
    return out


def run_all(store: Store, settings: Settings, log=print, only_dataset: int | None = None) -> list[Experiment]:
    device = "cuda" if _cuda() else "cpu"
    splits = _splits(store)
    pairs_by_ds = {ds: select_pair(list(m.values())) for (t, ds, _), m in splits.items()
                   if t == "closed_set" and set(m).intersection(SUPERVISED) and set(m).intersection(ANOMALY)}
    for ds, p in pairs_by_ds.items():
        log(f"dataset {ds}: headline pair chosen on validation = {p[0]} + {p[1]}")
    made = []
    for (etype, ds, key), models in sorted(splits.items(), key=lambda kv: (kv[0][1], kv[0][0] != "closed_set", kv[0][2])):
        if only_dataset and ds != only_dataset or ds not in pairs_by_ds:
            continue
        prep_key, _, test_ds = key.partition("__ds")
        folder = settings.artifacts_dir / "prepared" / prep_key
        target = store.dataset(int(test_ds)) if test_ds else None
        cross_file = settings.artifacts_dir / "cross" / f"{key}_{target.sha256[:8]}.npz" if target else None
        if not (folder / "COMPLETE").exists() or (test_ds and (cross_file is None or not cross_file.exists())):
            log(f"skip {key}: prepared split not in cache/ (run the experiments on this machine first)")
            continue
        t0 = time.perf_counter()
        with np.load(folder / "arrays.npz", allow_pickle=True) as z:
            Xv, yv = z["X_val"], z["y_val"].astype(int)
            if cross_file is None:
                Xt, yt, ct = z["X_test"], z["y_test"].astype(int), z["cat_test"].astype(str)
        if cross_file is not None:  # validation stays on the source dataset
            with np.load(cross_file, allow_pickle=True) as zc:
                Xt, yt, ct = zc["X"], zc["y"].astype(int), zc["cat"].astype(str)
        any_e = next(iter(models.values()))
        withheld = list((any_e.config.get("preprocessing") or {}).get("withheld_categories") or [])
        scores, secs = {}, {}
        for name, e in models.items():
            f = raw_scorer(e, device)
            sv = np.asarray(f(Xv), dtype="float64")
            t1 = time.perf_counter()
            scores[name] = (sv, np.asarray(f(Xt), dtype="float64"))
            secs[name] = time.perf_counter() - t1
        sup_name, ano_name = pairs_by_ds[ds]
        if sup_name not in scores or ano_name not in scores:
            log(f"skip {key}: headline pair not trained on this split")
            continue
        args = lambda s, a, full: evaluate_pair(*scores[s], *scores[a], yv, yt, ct, 0.5, 0.0, withheld, full)
        variants = args(sup_name, ano_name, True)
        grid = {f"{s}+{a}": {k: {"test": v["test"], **({"unseen_detection_rate": v["unseen"]["unseen_detection_rate"]} if withheld else {})}
                             for k, v in args(s, a, False).items()}
                for s in SUPERVISED for a in ANOMALY if s in scores and a in scores}
        head = variants[f"{HEADLINE[0]}@{HEADLINE[1]}"]
        # latency of the deployed hybrid on the test rows: both components score, then the fusion rule decides
        bs = BenignPercentile(scores[sup_name][0][yv == 0]); ba = BenignPercentile(scores[ano_name][0][yv == 0])
        t1 = time.perf_counter()
        states(HEADLINE[0], bs(scores[sup_name][1]), ba(scores[ano_name][1]), Params(**head["params"]))
        fuse = time.perf_counter() - t1
        tot = secs[sup_name] + secs[ano_name] + fuse
        latency = {"rows": int(len(yt)), "device": device, "supervised_s": secs[sup_name], "anomaly_s": secs[ano_name], "fusion_s": fuse,
                   "total_s": tot, "us_per_row": tot / max(len(yt), 1) * 1e6, "rows_per_s": len(yt) / tot if tot else None,
                   "note": "batch scoring of the whole test split on the training laptop"}
        metrics = {**head["test"], "headline_variant": f"{HEADLINE[0]}@{HEADLINE[1]}", "variants": variants, "pairs": grid,
                   "latency": latency}
        if withheld:
            metrics["unseen_detection_rate"] = head["unseen"]["unseen_detection_rate"]
            metrics["unseen"] = head["unseen"]
        names = {d.id: d.name for d in store.datasets()}
        label = ("baseline split" if etype == "closed_set" else f"withheld {'+'.join(withheld)}" if etype == "loaco"
                 else f"tested on {names.get(int(test_ds), test_ds)}")
        for old in store.experiments(types=("hybrid",), dataset_id=ds):
            if (old.config or {}).get("prepared_data_key") == key:
                store.delete_experiment(old.id)
        e = Experiment(name=f"Hybrid {sup_name} + {ano_name} · {label}", experiment_type="hybrid", status="completed", stage="done",
                       progress=1.0, dataset_id=ds, model_name="hybrid", family="hybrid", seed=any_e.seed,
                       config={"base_type": etype, "prepared_data_key": key, "withheld_categories": withheld,
                               "test_dataset_id": int(test_ds) if test_ds else None,
                               "preprocessing": any_e.config.get("preprocessing"), "group_id": any_e.config.get("group_id"),
                               "supervised": {"model": sup_name, "experiment_id": models[sup_name].id},
                               "anomaly": {"model": ano_name, "experiment_id": models[ano_name].id},
                               "pair_selection": "closed-set validation: best F1 (supervised), best ROC-AUC (anomaly)",
                               "calibration": "validation only; false-alarm budget split evenly between the two components"},
                       metrics=metrics, meta={"hardware": hardware_info(), "n_val": int(len(yv)), "n_test": int(len(yt))},
                       duration_s=round(time.perf_counter() - t0, 2))
        store.add_experiment(e)
        made.append(e)
        u = f", unseen {metrics['unseen_detection_rate']:.2%}" if withheld and metrics.get("unseen_detection_rate") is not None else ""
        log(f"{etype} ds{ds} {label}: F1 {head['test']['f1']:.4f}, FPR {head['test']['fpr']:.3%}{u} ({e.duration_s}s)")
    return made


SUMMARY_VARIANTS = ("supervised_only@0.01", "anomaly_only@0.01", "rule_based@0.01", "escalation@0.01", "override@0.01", "weighted@0.01")


def summary(store: Store, dataset_id: int) -> dict | None:
    """Website/README view of one dataset's hybrid records: each variant on the baseline split, averaged over the
    leave-one-attack-out folds, and on the other dataset."""
    hs = store.experiments(types=("hybrid",), dataset_id=dataset_id, status="completed")
    base = [h for h in hs if h.config.get("base_type") == "closed_set"]
    if not base:
        return None
    hb, folds = base[0], [h for h in hs if h.config.get("base_type") == "loaco"]
    cross = [h for h in hs if h.config.get("base_type") == "cross_dataset"]
    mean = lambda xs: (sum(xs) / len(xs)) if xs and None not in xs else None
    rows = []
    for k in SUMMARY_VARIANTS:
        t = hb.metrics["variants"][k]["test"]
        rows.append({"variant": k, "f1": t["f1"], "recall": t["recall"], "fpr": t["fpr"],
                     "unseen": mean([f.metrics["variants"][k]["unseen"]["unseen_detection_rate"] for f in folds]),
                     "unseen_fpr": mean([f.metrics["variants"][k]["test"]["fpr"] for f in folds]),
                     "cross_f1": cross[0].metrics["variants"][k]["test"]["f1"] if cross else None,
                     "cross_fpr": cross[0].metrics["variants"][k]["test"]["fpr"] if cross else None})
    return {"supervised": hb.config["supervised"]["model"], "anomaly": hb.config["anomaly"]["model"], "headline": hb.metrics["headline_variant"],
            "n_folds": len(folds), "cross_test_dataset_id": cross[0].config.get("test_dataset_id") if cross else None,
            "latency": hb.metrics.get("latency"), "rows": rows}


def _cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False

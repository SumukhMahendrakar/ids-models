"""Matched, closed-set comparisons of the two boosted trees. Never pool unlike protocols."""
from __future__ import annotations

from copy import deepcopy
import json

from app.core.store import Experiment, Store
from app.evaluation.statistics import holm, summarize, wilcoxon
from app.services.demo import baselines

MODELS = ("xgboost", "lightgbm")
METRICS = ("f1", "fpr", "tpr_1pct")


def _protocol(e: Experiment):
    cfg = deepcopy(e.config)
    cfg["preprocessing"].pop("seed", None)
    run = cfg.get("run") or {}
    (run.get("tuning") or {}).pop("use_cache", None)
    return cfg, (e.meta.get("dataset") or {}).get("sha256")


def matched(store: Store):
    """Match each model to its own baseline settings, then require identical test splits across models."""
    for ds, base in sorted(baselines(store).items()):
        refs = {e.model_name: _protocol(e) for e in base if e.model_name in MODELS}
        if len(refs) != 2:
            continue
        by_seed = {}
        for e in store.experiments(dataset_id=ds, types=("closed_set",), status="completed"):
            if e.model_name not in refs or e.seed is None or not e.meta.get("prepared_data_key"):
                continue
            if e.seed == e.config["preprocessing"].get("seed") and _protocol(e) == refs[e.model_name]:
                by_seed.setdefault(e.seed, {}).setdefault(e.model_name, e)  # newest first
        pairs = []
        for seed, group in sorted(by_seed.items()):
            if len(group) != 2:
                continue
            a, b = (group[k] for k in MODELS)
            if a.meta["prepared_data_key"] == b.meta["prepared_data_key"] and a.metrics.get("n") == b.metrics.get("n"):
                pairs.append((seed, a, b))
        if pairs:
            yield ds, pairs


def observations(e: Experiment):
    op = (e.metrics.get("fixed_fpr") or {}).get("0.01") or {}
    return {"id": e.id, "f1": e.metrics.get("f1"), "fpr": e.metrics.get("fpr"),
            "tpr_1pct": op.get("test_tpr") if op.get("reliable") else None}


def saved(store: Store, name: str):
    path = store.root / (name + ".json")
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def benchmark(store: Store):
    row_tests = {(t["a"], t["b"]): t for t in saved(store, "mcnemar")}
    result, signed, discordant = [], {}, {}
    for ds, pairs in matched(store):
        data = store.dataset(ds)
        rows = []
        for seed, a, b in pairs:
            test = row_tests.get((a.id, b.id))
            if test:
                discordant[a.id] = test
            rows.append({"seed": seed, "a": observations(a), "b": observations(b), "mcnemar": test})
        metrics = {}
        for key in METRICS:
            valid = [r for r in rows if r["a"][key] is not None and r["b"][key] is not None]
            av, bv = ([r[side][key] for r in valid] for side in ("a", "b"))
            test = wilcoxon(av, bv) if len(valid) >= 2 else None
            if test:
                signed[f"{ds}-{key}"] = test
            metrics[key] = {"a": summarize(av), "b": summarize(bv), "test": test}
        result.append({"dataset": data.name if data else str(ds), "dataset_id": ds, "rows": rows, "metrics": metrics})
    for family in (signed, discordant):
        for key, adjusted in holm({k: t["p"] for k, t in family.items()}).items():
            family[key].update(adjusted)
    return result

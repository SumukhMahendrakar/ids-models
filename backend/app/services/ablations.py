"""Phase 7. Keep matched closed-set feature and decision-threshold comparisons separate from baselines."""
from __future__ import annotations

from collections import defaultdict

from app.core.store import Experiment, Store
from app.evaluation.statistics import holm, summarize, wilcoxon
from app.services.benchmark import MODELS

SEEDS = (42, 1, 2, 3, 4, 5)
SELECTORS = ("variance", "correlation", "mutual_info", "rfe", "pca")
FEATURES = ("none", *SELECTORS)
POINTS = ("default", "0.01", "0.001")


def selector_options(method: str, width: int):
    if method not in SELECTORS:
        raise ValueError(f"Unknown selector: {method}")
    return {"selection": method, "n_features": None if method == "correlation" else max(1, width // 2)}


def compatible(control: Experiment, arm: Experiment) -> bool:
    """Require the original control, exact data protocol, fitted parameters and evaluation population."""
    cfg, ref = arm.config, control.config
    pre = cfg.get("preprocessing", {})
    method = pre.get("selection")
    if (method not in SELECTORS or control.status != "completed" or control.experiment_type != "closed_set"
            or control.model_name not in MODELS or control.seed not in SEEDS or cfg.get("control_id") != control.id
            or (control.dataset_id, control.seed, control.model_name) != (arm.dataset_id, arm.seed, arm.model_name)):
        return False
    report = control.meta.get("preprocessing_report", {})
    other = arm.meta.get("preprocessing_report", {})
    width = report.get("pipeline", {}).get("n_encoded")
    key = control.meta.get("prepared_data_key")
    sha = control.meta.get("dataset", {}).get("sha256")
    ref_pre = ref.get("preprocessing", {})
    if not width or not key or not sha or ref_pre.get("selection") != "none" or ref_pre.get("task") != "binary":
        return False
    params = control.metrics.get("model_info", {}).get("params")
    return (pre == {**ref_pre, **selector_options(method, width)}
            and other.get("pipeline", {}).get("n_encoded") == width
            and sha == arm.meta.get("dataset", {}).get("sha256")
            and key == arm.meta.get("control_data_key")
            and all(report.get(k) == other.get(k) for k in ("split_sizes", "category_counts"))
            and bool(params) and params == arm.metrics.get("model_info", {}).get("params")
            and all(control.metrics.get(k) == arm.metrics.get(k) for k in ("n", "n_benign", "n_malicious")))


def complete_blocks(store: Store):
    """Newest complete block per dataset, model and seed. Never splice arms from different control IDs."""
    candidates = defaultdict(dict)
    for arm in store.experiments(types=("ablation",), status="completed"):
        control = store.experiment(arm.config.get("control_id"))
        if control and compatible(control, arm):
            candidates[control.id].setdefault(arm.config["preprocessing"]["selection"], arm)
    blocks = {}
    for cid, arms in candidates.items():
        if len(arms) != len(SELECTORS):
            continue
        control = store.experiment(cid)
        key = (control.dataset_id, control.model_name, control.seed)
        if key not in blocks or blocks[key]["none"].created_at < control.created_at:
            blocks[key] = {"none": control, **arms}
    return blocks


def operating_point(metrics, point):
    """Summarise the recorded operating point. Unreliable validation thresholds stay missing."""
    if point == "default":
        return {"threshold": 0.5, "val_fpr": metrics["val"]["fpr"], "reliable": True, "reason": None,
                **{k: metrics[k] for k in ("f1", "recall", "precision", "fpr")}}
    op = metrics.get("fixed_fpr", {}).get(point) or {}
    valid = bool(op.get("reliable") and op.get("threshold") is not None and op.get("test_tpr") is not None
                 and op.get("test_fpr") is not None)
    recall, precision = (op["test_tpr"], op.get("test_precision")) if valid else (None, None)
    # F1 is the harmonic mean at this threshold. With positives but zero true positives it is zero.
    f1 = 0.0 if recall == 0 else None
    if recall and precision:
        f1 = 2 * precision * recall / (precision + recall)
    return {"threshold": op.get("threshold"), "val_fpr": op.get("val_fpr"), "reliable": valid,
            "reason": op.get("reason"), "f1": f1, "recall": recall, "precision": precision,
            "fpr": op["test_fpr"] if valid else None}


def observations(blocks):
    for (ds, model, seed), arms in sorted(blocks.items()):
        for feature in FEATURES:
            e = arms[feature]
            report = e.meta["preprocessing_report"]["pipeline"]
            for point in POINTS:
                yield {"dataset_id": ds, "dataset": e.meta["dataset"]["name"], "model": model, "seed": seed,
                       "control_id": arms["none"].id, "experiment_id": e.id, "selection": feature,
                       "n_features": report["n_selected"], "operating_point": point, "test_n": e.metrics["n"],
                       **operating_point(e.metrics, point)}


def contrasts(rows):
    """Primary endpoints: default F1 for selection, FPR and recall for threshold calibration on full features."""
    by_key = {(r["dataset_id"], r["model"], r["seed"], r["selection"], r["operating_point"]): r for r in rows}
    families = defaultdict(list)
    for (ds, model, seed, feature, point), r in by_key.items():
        if feature != "none" and point == "default":
            family, metrics = "features", ("f1",)
        elif feature == "none" and point != "default":
            family, metrics = "thresholds", ("fpr", "recall")
        else:
            continue
        control = by_key[ds, model, seed, "none", "default"]
        for metric in metrics:
            values = families[family, ds, model, feature, point, metric]
            if r[metric] is not None and control[metric] is not None:
                values.append((r[metric], control[metric]))
    tests = []
    for (family, ds, model, feature, point, metric), pairs in families.items():
        differences = summarize([a - b for a, b in pairs])
        test = wilcoxon(*zip(*pairs)) if len(pairs) >= 2 else {}
        ci = differences["ci95"] or [None, None]
        tests.append({"family": family, "dataset_id": ds, "model": model, "selection": feature,
                      "operating_point": point, "metric": metric, "n": differences["n"],
                      "mean_delta": differences["mean"], "sd_delta": differences["std"],
                      "lower95": ci[0], "upper95": ci[1], "rank_biserial": test.get("rank_biserial"),
                      "p": test.get("p")})
    for family in ("features", "thresholds"):
        adjusted = holm({str(i): t["p"] for i, t in enumerate(tests) if t["family"] == family})
        for i, correction in adjusted.items():
            tests[int(i)].update(correction)
    return tests


def summary(rows):
    """Use the same seeds across all six feature sets and three points for the displayed means."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset_id"], row["model"]].append(row)
    result = []
    for (ds, model), records in sorted(groups.items()):
        complete = {r["seed"] for r in records} - {r["seed"] for r in records if not r["reliable"]}
        if not complete:
            continue
        cells = []
        for feature in FEATURES:
            for point in POINTS:
                selected = [r for r in records if r["seed"] in complete and r["selection"] == feature
                            and r["operating_point"] == point]
                stats = {k: summarize([r[k] for r in selected]) for k in
                         ("n_features", "f1", "recall", "fpr", "val_fpr")}
                cells.append({"selection": feature, "point": point, "f1_sd": stats["f1"]["std"],
                              **{k: s["mean"] for k, s in stats.items()}})
        result.append({"dataset_id": ds, "dataset": records[0]["dataset"], "model": model,
                       "seeds": sorted(complete), "cells": cells})
    return result

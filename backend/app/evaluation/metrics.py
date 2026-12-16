"""Standard evaluation metrics (spec section 11) with FPR as a first-class result.

Conventions: positive class = Malicious (1). FPR = FP/(FP+TN); TPR = TP/(TP+FN). Scores are 'higher = more malicious'
and a sample is flagged when score >= threshold. Thresholds are ALWAYS derived from validation data; test data is only
ever used to report the result of an already-chosen threshold.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)

FIXED_FPR_TARGETS = (0.001, 0.01)   # 0.1% and 1%
MIN_ALLOWED_FALSE_POSITIVES = 5     # an operating point needs >=5 expected FPs on validation to be estimated at all


def _safe_div(a: float, b: float) -> float | None:
    return float(a / b) if b else None


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, score: np.ndarray | None = None) -> dict:
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "n": int(len(y_true)), "n_benign": int(tn + fp), "n_malicious": int(tp + fn),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "accuracy": _safe_div(tp + tn, len(y_true)),
        "precision": _safe_div(tp, tp + fp), "recall": _safe_div(tp, tp + fn),
        "specificity": _safe_div(tn, tn + fp), "fpr": _safe_div(fp, fp + tn), "fnr": _safe_div(fn, fn + tp),
        "f1": _safe_div(2 * tp, 2 * tp + fp + fn), "roc_auc": None, "pr_auc": None,
    }
    if score is not None and 0 < y_true.sum() < len(y_true):
        out["roc_auc"] = float(roc_auc_score(y_true, score))
        out["pr_auc"] = float(average_precision_score(y_true, score))
    return out


def multiclass_metrics(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> dict:
    labels = list(range(len(classes)))
    p, r, f, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    out = {"accuracy": float((np.asarray(y_true) == np.asarray(y_pred)).mean()), "averaging": "macro = unweighted mean over classes; weighted = support-weighted",
           "per_class": {classes[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(sup[i])} for i in labels},
           "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(), "classes": classes}
    for avg in ("macro", "weighted"):
        pa, ra, fa, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=avg, zero_division=0)
        out[f"{avg}_precision"], out[f"{avg}_recall"], out[f"{avg}_f1"] = float(pa), float(ra), float(fa)
    return out


def threshold_for_fpr(y_val: np.ndarray, s_val: np.ndarray, target_fpr: float) -> dict:
    """Highest-TPR threshold whose VALIDATION FPR does not exceed target. Flag when the target cannot be estimated."""
    y_val = np.asarray(y_val).astype(int)
    n_neg = int((y_val == 0).sum())
    if n_neg == 0 or y_val.sum() == 0:
        return {"threshold": None, "val_fpr": None, "val_tpr": None, "reliable": False, "reason": "validation set lacks one of the classes"}
    fpr, tpr, thr = roc_curve(y_val, s_val)
    ok = np.flatnonzero(fpr <= target_fpr)
    i = int(ok[-1])
    reliable = n_neg * target_fpr >= MIN_ALLOWED_FALSE_POSITIVES and np.isfinite(thr[i])
    reason = None if reliable else (
        f"only {n_neg} validation benign samples: at {target_fpr:.2%} FPR fewer than {MIN_ALLOWED_FALSE_POSITIVES} false positives are "
        "expected, so the threshold cannot be estimated reliably" if n_neg * target_fpr < MIN_ALLOWED_FALSE_POSITIVES
        else "no finite threshold achieves this FPR (scores are too tied/saturated to separate at this operating point)")
    return {"threshold": float(thr[i]) if np.isfinite(thr[i]) else None, "val_fpr": float(fpr[i]), "val_tpr": float(tpr[i]),
            "reliable": bool(reliable), "reason": reason}


def detection_at_fpr(y_val, s_val, y_test, s_test, target_fpr: float) -> dict:
    """Pick the threshold on validation, then report what it does on the untouched test set."""
    cal = threshold_for_fpr(y_val, s_val, target_fpr)
    res = {"target_fpr": target_fpr, **cal, "test_tpr": None, "test_fpr": None}
    if cal["threshold"] is None:
        return res
    pred = (np.asarray(s_test) >= cal["threshold"]).astype(int)
    m = binary_metrics(y_test, pred)
    res.update(test_tpr=m["recall"], test_fpr=m["fpr"], test_precision=m["precision"])
    return res


MIN_RELIABLE_UNSEEN = 30            # fewer withheld test rows than this -> rate flagged as high-variance


def score_distribution(scores, categories, thresholds: dict[str, float | None] | None = None, bins: int = 40) -> dict:
    """Histogram of the model's malicious-ness / anomaly score per standard category, on SHARED bin edges, as the fraction of
    that category's rows in each bin (so a 30-row category and a 300k-row category are comparable). Bin range is the
    0.5-99.5% quantile range of all scores; values outside are clipped into the end bins (recorded)."""
    s = np.asarray(scores, dtype="float64")
    cats = np.asarray(categories).astype(str)
    ok = np.isfinite(s)
    s, cats = s[ok], cats[ok]
    if len(s) == 0:
        return {}
    lo, hi = (float(v) for v in np.quantile(s, [0.005, 0.995]))
    if hi <= lo:
        hi = lo + 1e-6
    edges = np.linspace(lo, hi, bins + 1)
    out = {}
    for c in np.unique(cats):
        v = np.clip(s[cats == c], lo, hi)
        h, _ = np.histogram(v, bins=edges)
        out[str(c)] = {"n": int(len(v)), "fraction": (h / max(len(v), 1)).round(6).tolist(), "median": float(np.median(v))}
    return {"edges": edges.round(6).tolist(), "by_category": out, "clip_range": [lo, hi],
            "thresholds": {k: v for k, v in (thresholds or {}).items() if v is not None}}


def unseen_report(pred, score, categories, withheld: list[str], fixed_fpr: dict[str, dict]) -> dict:
    """Leave-one-attack-class-out result. `pred` are default-threshold binary predictions; `fixed_fpr` are the operating
    points whose thresholds were chosen on VALIDATION (which contains no withheld rows)."""
    pred, score, cats = np.asarray(pred).astype(int), np.asarray(score, dtype="float64"), np.asarray(categories).astype(str)
    unseen = np.isin(cats, withheld)
    benign = cats == "Benign"
    known = ~unseen & ~benign
    rate = lambda m, p: float(p[m].mean()) if m.any() else None
    def block(p):
        return {"unseen_detection_rate": rate(unseen, p), "known_attack_recall": rate(known, p), "benign_fpr": rate(benign, p),
                "per_withheld": {c: {"n": int((cats == c).sum()), "detection_rate": rate(cats == c, p)} for c in withheld}}
    out = {"withheld": list(withheld), "n_unseen": int(unseen.sum()), "n_known_attack": int(known.sum()), "n_benign": int(benign.sum()),
           "default_threshold": block(pred), "at_fixed_fpr": {}, "high_variance": bool(unseen.sum() < MIN_RELIABLE_UNSEEN),
           "note": (f"only {int(unseen.sum())} withheld rows in the test split: the unseen detection rate is high-variance"
                    if unseen.sum() < MIN_RELIABLE_UNSEEN else None)}
    for t, op in fixed_fpr.items():
        thr = op.get("threshold")
        if thr is None:
            out["at_fixed_fpr"][t] = {"threshold": None, "reliable": False, "reason": op.get("reason"), "unseen_detection_rate": None,
                                      "known_attack_recall": None, "benign_fpr": None, "per_withheld": {}}
        else:
            out["at_fixed_fpr"][t] = {"threshold": thr, "reliable": op.get("reliable"), "reason": op.get("reason"),
                                      **block((score >= thr).astype(int))}
    return out


def curves(y_true, score, max_points: int = 200) -> dict:
    """Down-sampled ROC and PR curves (stored with the experiment so plots never need the model or data again)."""
    y_true = np.asarray(y_true).astype(int)
    if not 0 < y_true.sum() < len(y_true):
        return {}
    fpr, tpr, _ = roc_curve(y_true, score)
    pr, rc, _ = precision_recall_curve(y_true, score)
    pick = lambda n: np.unique(np.linspace(0, n - 1, min(n, max_points)).astype(int))
    a, b = pick(len(fpr)), pick(len(pr))
    return {"roc": {"fpr": fpr[a].round(6).tolist(), "tpr": tpr[a].round(6).tolist()},
            "pr": {"precision": pr[b].round(6).tolist(), "recall": rc[b].round(6).tolist()}}

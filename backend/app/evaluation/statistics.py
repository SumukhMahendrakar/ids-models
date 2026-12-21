"""Phase 7 statistics: repeated-run summaries, paired tests, effect sizes, multiple-comparison correction.

Every function takes the individual run outcomes (never only averages) and returns plain JSON-ready dicts.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def summarize(values) -> dict:
    """Mean, sample standard deviation and a 95% t-interval of repeated-run outcomes (None values are left out)."""
    v = np.asarray([x for x in values if x is not None], dtype="float64")
    n = len(v)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci95": None, "values": []}
    mean = float(v.mean())
    if n < 2:
        return {"n": 1, "mean": mean, "std": None, "ci95": None, "values": v.tolist()}
    sd = float(v.std(ddof=1))
    h = float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n))
    return {"n": n, "mean": mean, "std": sd, "ci95": [mean - h, mean + h], "values": v.tolist()}


def wilcoxon(a, b) -> dict:
    """Two-sided Wilcoxon signed-rank test on paired outcomes (a[i] and b[i] from the same seed/fold), with the
    matched-pairs rank-biserial correlation as effect size (+1: a always higher, -1: b always higher)."""
    a, b = np.asarray(a, dtype="float64"), np.asarray(b, dtype="float64")
    ok = np.isfinite(a) & np.isfinite(b)
    d = a[ok] - b[ok]
    nz = d[d != 0]
    out = {"n_pairs": int(ok.sum()), "n_nonzero": int(len(nz)), "median_diff": float(np.median(d)) if len(d) else None,
           "statistic": None, "p": None, "rank_biserial": None, "note": None}
    if len(nz) == 0:
        out.update(p=1.0, rank_biserial=0.0, note="all paired differences are zero")
        return out
    ranks = stats.rankdata(np.abs(nz))
    out["rank_biserial"] = float((ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum())
    res = stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
    out["statistic"], out["p"] = float(res.statistic), float(res.pvalue)
    min_p = 2 * 0.5 ** len(nz)
    if min_p > 0.05:
        out["note"] = f"with {len(nz)} non-zero pairs the smallest possible p is {min_p:.3f}: significance at 0.05 is impossible"
    return out


def mcnemar(y, pred_a, pred_b) -> dict:
    """Exact McNemar test on the same test rows: b = rows only A gets right, c = rows only B gets right.
    Effect size: the odds ratio b / c (> 1 favours A), with a 0.5 continuity correction when a cell is empty."""
    y, pa, pb = (np.asarray(x).astype(int) for x in (y, pred_a, pred_b))
    ra, rb = pa == y, pb == y
    b, c = int((ra & ~rb).sum()), int((~ra & rb).sum())
    p = float(stats.binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0
    orr = (b + 0.5) / (c + 0.5) if 0 in (b, c) else b / c
    return {"only_a_correct": b, "only_b_correct": c, "p": p, "odds_ratio": float(orr), "n": int(len(y))}


def holm(pvalues: dict[str, float | None], alpha: float = 0.05) -> dict[str, dict]:
    """Holm-Bonferroni step-down adjustment. Returns {name: {p, p_holm, significant}} (None p-values pass through)."""
    items = sorted(((k, p) for k, p in pvalues.items() if p is not None), key=lambda kv: kv[1])
    m, run_max, out = len(items), 0.0, {}
    for i, (k, p) in enumerate(items):
        run_max = max(run_max, min(1.0, (m - i) * p))
        out[k] = {"p": p, "p_holm": run_max, "significant": run_max < alpha}
    for k, p in pvalues.items():
        if p is None:
            out[k] = {"p": None, "p_holm": None, "significant": False}
    return out

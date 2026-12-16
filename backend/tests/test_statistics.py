"""Phase 7 statistics helpers."""
import numpy as np
import pytest
from scipy import stats

from app.evaluation.statistics import holm, mcnemar, summarize, wilcoxon


def test_summarize():
    s = summarize([0.9, 0.8, None, 1.0])
    assert s["n"] == 3 and s["mean"] == pytest.approx(0.9) and s["std"] == pytest.approx(0.1)
    h = stats.t.ppf(0.975, 2) * 0.1 / np.sqrt(3)
    assert s["ci95"] == pytest.approx([0.9 - h, 0.9 + h])
    assert summarize([0.5])["ci95"] is None and summarize([])["mean"] is None


def test_wilcoxon_direction_and_small_n_note():
    a = np.arange(20) / 20 + 0.1
    r = wilcoxon(a, a - 0.05)
    assert r["rank_biserial"] == 1.0 and r["p"] < 0.001 and r["note"] is None
    r5 = wilcoxon([1, 2, 3, 4, 5], [0, 1, 2, 3, 4])
    assert r5["p"] > 0.05 and "impossible" in r5["note"]
    assert wilcoxon([1, 2], [1, 2])["p"] == 1.0


def test_mcnemar():
    y = np.array([1] * 30 + [0] * 30)
    a = y.copy()
    b = y.copy(); b[:12] = 0                                  # B misses 12 attacks A catches
    r = mcnemar(y, a, b)
    assert (r["only_a_correct"], r["only_b_correct"]) == (12, 0)
    assert r["p"] == pytest.approx(2 * 0.5 ** 12) and r["odds_ratio"] > 1


def test_holm():
    out = holm({"x": 0.01, "y": 0.04, "z": 0.03, "w": None})
    assert out["x"]["p_holm"] == pytest.approx(0.03)
    assert out["z"]["p_holm"] == pytest.approx(0.06) and out["y"]["p_holm"] == pytest.approx(0.06)   # monotone
    assert out["x"]["significant"] and not out["y"]["significant"] and out["w"]["p_holm"] is None

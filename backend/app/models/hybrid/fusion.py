"""Hybrid supervised + anomaly fusion (Phase 6).

Both component scores are first put on a common scale: the *benign percentile* on the validation split, i.e. the
fraction of validation benign rows that score strictly lower. A value of 0.999 therefore means "more suspicious than
99.9% of normal validation traffic", whatever the model. Every threshold below lives on that scale, so the same
strategy works for any supervised model and any anomaly detector.

Four fusion strategies (architecture document, section 5.4):

* ``rule_based``  : four decision states.
    malicious  - the supervised model is confident it is an attack (q_s >= s);
    suspicious - the supervised model is unsure (lo <= q_s < s) and the anomaly score is high (q_a >= a);
    unknown    - the supervised model says benign (q_s < lo) but the anomaly score is very high (q_a >= a_hi);
    benign     - everything else.
  Suspicious and unknown rows are alerts, but they are reported as *anomalous candidates*, not confirmed attacks.
* ``weighted``    : alert when 0.5 * q_s + 0.5 * q_a >= t.
* ``escalation``  : the supervised decision stands when it is confident; only uncertain rows (lo <= q_s < s) are
                    escalated to the anomaly detector (alert if q_a >= a).
* ``override``    : the supervised decision, overridden to "alert" whenever the anomaly score is very high (q_a >= a_hi).

Calibration uses validation data only. For a false-alarm budget T the supervised model and the anomaly detector each
get half of it (validation cannot contain unseen attacks, so letting an optimiser trade the two off on validation
would always starve the anomaly detector, which exists exactly for attacks validation does not contain). The shares
are then shrunk until the combined validation false-alarm rate is within T.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STRATEGIES = ("rule_based", "weighted", "escalation", "override")
ABLATIONS = ("supervised_only", "anomaly_only")     # the components alone, evaluated the same way
STATES = ("benign", "malicious", "suspicious", "unknown")


class BenignPercentile:
    """Empirical CDF of the validation benign scores."""

    def __init__(self, benign_scores: np.ndarray):
        s = np.sort(np.asarray(benign_scores, dtype="float64"))
        s = s[np.isfinite(s)]
        if len(s) == 0:
            raise ValueError("no finite benign validation scores to calibrate on")
        self._s = s

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.nan_to_num(np.asarray(x, dtype="float64"), nan=-np.inf)
        return np.searchsorted(self._s, x, side="left") / len(self._s)

    def at(self, raw: float) -> float:
        return float(self(np.array([raw]))[0])


@dataclass
class Params:
    s: float = 1.0          # supervised: confident attack at q_s >= s
    lo: float = 1.0         # supervised: "unsure" band starts at q_s >= lo
    a: float = 1.0          # anomaly: high
    a_hi: float = 1.0       # anomaly: very high
    t: float = 1.0          # weighted score threshold

    def as_dict(self) -> dict:
        return {k: float(v) for k, v in self.__dict__.items()}


def states(strategy: str, qs: np.ndarray, qa: np.ndarray, p: Params) -> np.ndarray:
    """Per-row decision state index into STATES (0 benign, 1 malicious, 2 suspicious, 3 unknown)."""
    out = np.zeros(len(qs), dtype=np.int8)
    if strategy == "supervised_only":
        out[qs >= p.s] = 1
        return out
    if strategy == "anomaly_only":
        out[qa >= p.a_hi] = 3
        return out
    if strategy == "weighted":
        hit = 0.5 * qs + 0.5 * qa >= p.t
        out[hit & (qs >= p.s)] = 1
        out[hit & (qs < p.s)] = 2
        return out
    mal = qs >= p.s
    out[mal] = 1
    if strategy in ("rule_based", "escalation"):
        out[~mal & (qs >= p.lo) & (qa >= p.a)] = 2
    if strategy in ("rule_based", "override"):
        out[~mal & (out == 0) & (qa >= p.a_hi)] = 3
    return out


def alerts(strategy: str, qs, qa, p: Params) -> np.ndarray:
    return (states(strategy, qs, qa, p) > 0).astype(int)


def default_params(sup_default_q: float, ano_default_q: float) -> Params:
    """'Uncalibrated' hybrid: each component keeps its own natural threshold (supervised probability 0.5 or decision
    score 0; the anomaly detector's training-time threshold). Fixed, not tuned to any false-alarm target."""
    return Params(s=sup_default_q, lo=min(sup_default_q, 0.9), a=ano_default_q, a_hi=ano_default_q, t=0.5 * (sup_default_q + ano_default_q))


def calibrate(strategy: str, qs_val, qa_val, y_val, target_fpr: float, max_iter: int = 40) -> tuple[Params, float]:
    """Validation-only calibration for a false-alarm budget. Returns (params, achieved validation FPR)."""
    y_val = np.asarray(y_val).astype(int)
    ben = y_val == 0
    fpr = lambda p: float(alerts(strategy, qs_val[ben], qa_val[ben], p).mean())
    if strategy == "weighted":
        w = 0.5 * qs_val + 0.5 * qa_val
        cut = float(np.quantile(w[ben], 1 - target_fpr, method="higher"))
        p = Params(s=1 - target_fpr / 2, t=np.nextafter(cut, np.inf))
        return p, fpr(p)
    f = target_fpr / 2
    for _ in range(max_iter):
        if strategy == "rule_based":
            p = Params(s=1 - f, lo=max(0.0, 1 - 20 * f), a=1 - f / 2, a_hi=1 - f / 2)
        elif strategy == "escalation":
            p = Params(s=1 - f, lo=max(0.0, 1 - 20 * f), a=1 - f)
        elif strategy == "supervised_only":            # ablation baselines get the whole budget
            p = Params(s=1 - 2 * f)
        elif strategy == "anomaly_only":
            p = Params(s=2.0, a_hi=1 - 2 * f)
        else:  # override
            p = Params(s=1 - f, a_hi=1 - f)
        achieved = fpr(p)
        if achieved <= target_fpr:
            return p, achieved
        f *= 0.85
    return p, achieved

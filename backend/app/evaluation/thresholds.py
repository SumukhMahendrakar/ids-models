"""Validation-only FPR operating-point selection and test evaluation."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
from sklearn.metrics import confusion_matrix

from app.core.logging import get_logger, log_event

logger = get_logger(__name__)


@dataclass
class OperatingPoint:
    """Validation-selected threshold and status for a target false positive rate."""

    target_fpr: float
    reachable: bool
    status: Literal["ok", "unreachable"]
    threshold: float | None
    achieved_val_fpr: float | None
    achieved_val_tpr: float | None
    closest_achieved_fpr: float | None
    warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def threshold_for_fpr(
    y_val: np.ndarray,
    scores_val: np.ndarray,
    target_fpr: float,
) -> OperatingPoint:
    """Select the lowest threshold on validation data with FPR <= target_fpr and TPR > 0.

    Never reads test data. If no threshold can achieve FPR <= target_fpr with non-zero
    detection (or if validation lacks negative/positive classes), returns status='unreachable'
    with the closest achieved validation FPR.
    """
    if not (0.0 < target_fpr < 1.0):
        raise ValueError(f"target_fpr must be in (0, 1), got {target_fpr}")

    y_v = np.asarray(y_val, dtype=np.int64)
    s_v = np.asarray(scores_val, dtype=np.float64)

    neg_scores = s_v[y_v == 0]
    pos_scores = s_v[y_v == 1]

    if len(neg_scores) == 0 or len(pos_scores) == 0:
        msg = "Validation split has a single class; target FPR is unreachable."
        log_event(logger, "threshold_unreachable_warning", msg, level=logging.WARNING, target_fpr=target_fpr)
        return OperatingPoint(
            target_fpr=target_fpr,
            reachable=False,
            status="unreachable",
            threshold=None,
            achieved_val_fpr=None,
            achieved_val_tpr=None,
            closest_achieved_fpr=None,
            warning=msg,
        )

    neg_sorted = np.sort(neg_scores)
    pos_sorted = np.sort(pos_scores)
    n_neg = len(neg_sorted)
    n_pos = len(pos_sorted)

    # Candidate thresholds: every unique score value in validation scores
    uniq_scores = np.unique(s_v)

    def _fpr_tpr(t: float) -> tuple[float, float]:
        # Count >= t using binary search
        neg_ge = n_neg - int(np.searchsorted(neg_sorted, t, side="left"))
        pos_ge = n_pos - int(np.searchsorted(pos_sorted, t, side="left"))
        return neg_ge / n_neg, pos_ge / n_pos

    # Evaluate FPR/TPR vectorized across unique thresholds
    neg_idx = np.searchsorted(neg_sorted, uniq_scores, side="left")
    pos_idx = np.searchsorted(pos_sorted, uniq_scores, side="left")
    fprs = (n_neg - neg_idx) / n_neg
    tprs = (n_pos - pos_idx) / n_pos

    # Valid operating points: fpr <= target_fpr AND tpr > 0
    valid_mask = (fprs <= target_fpr + 1e-12) & (tprs > 0.0)
    if np.any(valid_mask):
        # Choose threshold maximizing validation TPR; tie-break by lowest FPR, then highest threshold
        valid_indices = np.where(valid_mask)[0]
        best_pos = max(
            valid_indices,
            key=lambda i: (float(tprs[i]), -float(fprs[i]), float(uniq_scores[i])),
        )
        t_best = float(uniq_scores[best_pos])
        fpr_best, tpr_best = _fpr_tpr(t_best)
        return OperatingPoint(
            target_fpr=target_fpr,
            reachable=True,
            status="ok",
            threshold=t_best,
            achieved_val_fpr=fpr_best,
            achieved_val_tpr=tpr_best,
            closest_achieved_fpr=fpr_best,
        )

    # Unreachable: report closest achieved non-zero FPR (or 0 if none) without inventing a threshold
    nonzero_mask = fprs > 0.0
    pool = fprs[nonzero_mask] if np.any(nonzero_mask) else fprs
    closest_idx = int(np.argmin(np.abs(pool - target_fpr)))
    closest_fpr = float(pool[closest_idx])
    msg = (
        f"Target FPR {target_fpr:.4%} is unreachable on validation (n_neg={n_neg}); "
        f"closest achieved FPR is {closest_fpr:.4%}."
    )
    log_event(
        logger,
        "threshold_unreachable_warning",
        msg,
        level=logging.WARNING,
        target_fpr=target_fpr,
        closest_achieved_fpr=closest_fpr,
    )
    return OperatingPoint(
        target_fpr=target_fpr,
        reachable=False,
        status="unreachable",
        threshold=None,
        achieved_val_fpr=None,
        achieved_val_tpr=None,
        closest_achieved_fpr=closest_fpr,
        warning=msg,
    )


def detection_at_fpr(
    y_test: np.ndarray,
    scores_test: np.ndarray,
    threshold: float | OperatingPoint | None,
) -> dict[str, Any]:
    """Evaluate detection rate (TPR) and achieved FPR on the test split at a fixed threshold."""
    if isinstance(threshold, OperatingPoint):
        if not threshold.reachable or threshold.threshold is None:
            return {
                "status": "unreachable",
                "target_fpr": threshold.target_fpr,
                "threshold": None,
                "detection_rate": None,
                "test_fpr": None,
                "closest_achieved_val_fpr": threshold.closest_achieved_fpr,
                "warning": threshold.warning,
            }
        t_val = threshold.threshold
        target_fpr = threshold.target_fpr
    elif threshold is None:
        return {
            "status": "unreachable",
            "target_fpr": None,
            "threshold": None,
            "detection_rate": None,
            "test_fpr": None,
            "closest_achieved_val_fpr": None,
        }
    else:
        t_val = float(threshold)
        target_fpr = None

    y_t = np.asarray(y_test, dtype=np.int64)
    s_t = np.asarray(scores_test, dtype=np.float64)
    y_pred = (s_t >= t_val).astype(np.int64)
    cm = confusion_matrix(y_t, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    pos = tp + fn
    neg = tn + fp
    return {
        "status": "ok",
        "target_fpr": target_fpr,
        "threshold": t_val,
        "detection_rate": float(tp / pos) if pos > 0 else None,
        "test_fpr": float(fp / neg) if neg > 0 else None,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }

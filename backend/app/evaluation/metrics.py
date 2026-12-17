"""Binary classification evaluation metrics with single-class null+warning handling."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from app.core.logging import get_logger, log_event

logger = get_logger(__name__)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute binary IDS metrics and confusion matrix; return None with warnings on single-class inputs."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_s = np.asarray(y_score, dtype=np.float64)
    y_pred = (y_s >= threshold).astype(np.int64)

    warnings: list[str] = []
    unique_classes = np.unique(y_t)
    is_single_class = len(unique_classes) < 2

    cm = confusion_matrix(y_t, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    acc = float(accuracy_score(y_t, y_pred)) if len(y_t) > 0 else None
    prec = float(precision_score(y_t, y_pred, zero_division=0)) if (tp + fp) > 0 else 0.0
    rec = float(recall_score(y_t, y_pred, zero_division=0)) if (tp + fn) > 0 else None
    f1 = float(f1_score(y_t, y_pred, zero_division=0)) if not is_single_class else None

    neg_total = tn + fp
    pos_total = tp + fn
    specificity = float(tn / neg_total) if neg_total > 0 else None
    fpr = float(fp / neg_total) if neg_total > 0 else None
    fnr = float(fn / pos_total) if pos_total > 0 else None

    if is_single_class:
        cls_list = unique_classes.tolist()
        msg = f"Single-class y_true encountered (classes={cls_list}); returning null for undefined rank/class metrics."
        warnings.append(msg)
        log_event(
            logger,
            "single_class_metrics_warning",
            msg,
            level=logging.WARNING,
            classes=cls_list,
        )
        roc_auc = None
        pr_auc = None
    else:
        roc_auc = float(roc_auc_score(y_t, y_s))
        pr_auc = float(average_precision_score(y_t, y_s))

    return {
        "threshold": float(threshold),
        "accuracy": acc,
        "precision": prec if not is_single_class else None,
        "recall": rec,
        "f1": f1,
        "specificity": specificity,
        "fpr": fpr,
        "fnr": fnr,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "warnings": warnings,
    }

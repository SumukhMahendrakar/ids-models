"""Tests for evaluation metrics, single-class warnings, and validation-only FPR thresholds."""

from __future__ import annotations

import numpy as np
import pytest

from app.evaluation.metrics import compute_classification_metrics
from app.evaluation.thresholds import detection_at_fpr, threshold_for_fpr


def test_metrics_all_fields_and_confusion_matrix() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_score = np.array([0.1, 0.2, 0.6, 0.3, 0.8, 0.9, 0.4, 0.7])
    res = compute_classification_metrics(y_true, y_score, threshold=0.5)

    for key in (
        "accuracy",
        "precision",
        "recall",
        "f1",
        "specificity",
        "fpr",
        "fnr",
        "roc_auc",
        "pr_auc",
        "confusion_matrix",
    ):
        assert res[key] is not None
    assert res["confusion_matrix"] == {"tn": 3, "fp": 1, "fn": 1, "tp": 3}
    assert res["fpr"] == pytest.approx(0.25)
    assert res["fnr"] == pytest.approx(0.25)
    assert res["specificity"] == pytest.approx(0.75)
    assert res["warnings"] == []


def test_metrics_single_class_returns_null_with_warning() -> None:
    y_true = np.array([0, 0, 0, 0])
    y_score = np.array([0.1, 0.2, 0.6, 0.3])
    res = compute_classification_metrics(y_true, y_score, threshold=0.5)

    assert res["roc_auc"] is None
    assert res["pr_auc"] is None
    assert res["f1"] is None
    assert res["fnr"] is None
    assert len(res["warnings"]) == 1


def test_threshold_for_fpr_unchanged_when_test_scores_change() -> None:
    rng = np.random.default_rng(42)
    y_val = np.array([0] * 1000 + [1] * 200)
    scores_val = np.concatenate([rng.uniform(0.0, 0.5, 1000), rng.uniform(0.4, 1.0, 200)])

    op_01 = threshold_for_fpr(y_val, scores_val, target_fpr=0.001)
    op_1 = threshold_for_fpr(y_val, scores_val, target_fpr=0.01)
    assert op_01.reachable and op_01.threshold is not None
    assert op_1.reachable and op_1.threshold is not None

    y_test = np.array([0] * 500 + [1] * 100)
    scores_test_a = np.concatenate([rng.uniform(0.0, 0.5, 500), rng.uniform(0.4, 1.0, 100)])
    scores_test_b = np.concatenate([np.ones(500) * 0.99, np.zeros(100)])

    # Threshold is computed strictly from validation; test scores cannot alter it
    op_01_again = threshold_for_fpr(y_val, scores_val, target_fpr=0.001)
    assert op_01_again.threshold == op_01.threshold

    det_a = detection_at_fpr(y_test, scores_test_a, op_01)
    det_b = detection_at_fpr(y_test, scores_test_b, op_01)
    assert det_a["threshold"] == det_b["threshold"] == op_01.threshold
    assert det_a["detection_rate"] != det_b["detection_rate"]


def test_unreachable_target_fpr_reports_closest_achieved_fpr() -> None:
    # With 50 negatives and tied high scores, 0.1% FPR (1/1000) is unreachable
    y_val = np.array([0] * 50 + [1] * 10)
    scores_val = np.array([0.8] * 50 + [0.7] * 10)
    op = threshold_for_fpr(y_val, scores_val, target_fpr=0.001)
    assert not op.reachable
    assert op.status == "unreachable"
    assert op.threshold is None
    assert op.closest_achieved_fpr == pytest.approx(1.0)

    det = detection_at_fpr(np.array([0, 1]), np.array([0.2, 0.9]), op)
    assert det["status"] == "unreachable"
    assert det["detection_rate"] is None

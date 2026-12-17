"""Stage 3A-2.5 audit utilities: near-duplicates, group-aware re-split, per-category metrics, and baselines."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score

from app.core.logging import get_logger, log_event
from app.data.loader import LoadedDataset, load_cic2017
from app.data.manifest import repo_root
from app.data.splits import SplitConfig, SplitIndex, compute_split_hash
from app.evaluation.metrics import compute_classification_metrics
from app.evaluation.thresholds import OperatingPoint, detection_at_fpr, threshold_for_fpr
from app.experiments.traditional_closed_set import (
    evaluate_and_refit_model,
    run_random_search,
    stratified_subsample,
)
from app.models.traditional.base import BaseDetector
from app.preprocessing.config import PreprocessingConfig
from app.preprocessing.pipeline import FittedPipeline

logger = get_logger(__name__)


def count_near_duplicates(
    X_train: np.ndarray,
    X_test: np.ndarray,
    thresholds: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 5e-2, 1e-1),
    primary_threshold: float = 1e-2,
) -> dict[str, Any]:
    """Count test rows matching a training row exactly or within L2 tolerance on scaled features."""
    X_tr = np.asarray(X_train, dtype=np.float32)
    X_te = np.asarray(X_test, dtype=np.float32)
    n_test = len(X_te)

    if len(X_tr) == 0 or n_test == 0:
        return {
            "n_train": int(len(X_tr)),
            "n_test": int(n_test),
            "exact_matches": 0,
            "exact_share": 0.0,
            "primary_threshold": float(primary_threshold),
            "near_duplicate_counts": {str(t): 0 for t in thresholds},
            "near_duplicate_shares": {str(t): 0.0 for t in thresholds},
            "primary_near_matches": 0,
            "primary_near_share": 0.0,
        }

    train_bytes = {row.tobytes() for row in X_tr}
    exact_matches = sum(1 for row in X_te if row.tobytes() in train_bytes)

    max_r = max(max(thresholds), primary_threshold)
    tree = cKDTree(X_tr)
    dists, _ = tree.query(X_te, k=1, distance_upper_bound=max_r, workers=-1)

    counts: dict[str, int] = {}
    shares: dict[str, float] = {}
    for t in thresholds:
        c = int((dists <= t).sum())
        counts[str(t)] = c
        shares[str(t)] = float(c / n_test)

    prim_c = int((dists <= primary_threshold).sum())
    return {
        "n_train": int(len(X_tr)),
        "n_test": int(n_test),
        "exact_matches": int(exact_matches),
        "exact_share": float(exact_matches / n_test),
        "primary_threshold": float(primary_threshold),
        "near_duplicate_counts": counts,
        "near_duplicate_shares": shares,
        "primary_near_matches": prim_c,
        "primary_near_share": float(prim_c / n_test),
    }


def assign_quantized_groups(X_scaled: np.ndarray, delta: float = 1e-2) -> np.ndarray:
    """Assign deterministic group IDs so exact and quantized near-duplicates share a group."""
    X_arr = np.asarray(X_scaled, dtype=np.float32)
    quantized = np.round(X_arr / delta).astype(np.int64)
    row_hashes = pd.util.hash_pandas_object(pd.DataFrame(quantized), index=False).to_numpy(dtype=np.uint64)
    _, group_ids = np.unique(row_hashes, return_inverse=True)
    return group_ids.astype(np.int64)


def build_group_aware_split(
    categories: np.ndarray | pd.Series,
    group_ids: np.ndarray,
    config: SplitConfig,
    dataset_version: str,
    artifacts_dir: Path | None = None,
    save: bool = True,
) -> SplitIndex:
    """Build a deterministic stratified group split keeping every group_id in one partition."""
    cats = np.asarray(categories, dtype=str)
    groups = np.asarray(group_ids, dtype=np.int64)
    if len(cats) != len(groups):
        raise ValueError("categories and group_ids must have identical length")

    # Map each group_id -> member row indices and dominant category
    group_rows: dict[int, list[int]] = {}
    group_cat_counts: dict[int, dict[str, int]] = {}
    for idx, (gid, cat) in enumerate(zip(groups.tolist(), cats.tolist())):
        group_rows.setdefault(gid, []).append(idx)
        cdict = group_cat_counts.setdefault(gid, {})
        cdict[cat] = cdict.get(cat, 0) + 1

    groups_by_primary_cat: dict[str, list[int]] = {}
    for gid, cdict in group_cat_counts.items():
        primary = max(sorted(cdict.keys()), key=lambda c: cdict[c])
        groups_by_primary_cat.setdefault(primary, []).append(gid)

    rng = np.random.Generator(np.random.PCG64(config.seed))
    split_indices: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    warnings: list[str] = []
    ratios = {"train": config.train_ratio, "val": config.val_ratio, "test": config.test_ratio}

    for cat in sorted(groups_by_primary_cat.keys()):
        cat_gids = np.array(sorted(groups_by_primary_cat[cat]), dtype=np.int64)
        rng.shuffle(cat_gids)
        n_groups = len(cat_gids)
        if n_groups < 3:
            for gid in cat_gids.tolist():
                split_indices["train"].extend(group_rows[gid])
            msg = (
                f"Group-aware split: category {cat!r} has {n_groups} group(s) (< 3 splits); "
                "placed in train split only."
            )
            warnings.append(msg)
            log_event(logger, "group_split_rare_category_warning", msg, level=logging.WARNING, category=cat)
            continue

        # Seed one group into each split, then assign remaining groups to track target row ratios
        total_rows_cat = sum(len(group_rows[g]) for g in cat_gids.tolist())
        counts_rows = {"train": 0, "val": 0, "test": 0}
        for s_name, gid in zip(("train", "val", "test"), cat_gids[:3].tolist()):
            rows_g = group_rows[gid]
            split_indices[s_name].extend(rows_g)
            counts_rows[s_name] += len(rows_g)

        for gid in cat_gids[3:].tolist():
            rows_g = group_rows[gid]
            # Choose partition with largest deficit relative to target row share
            best_split = max(
                ("train", "val", "test"),
                key=lambda s: (ratios[s] * total_rows_cat - counts_rows[s]),
            )
            split_indices[best_split].extend(rows_g)
            counts_rows[best_split] += len(rows_g)

    for s_name in ("train", "val", "test"):
        split_indices[s_name].sort()

    def _counts_for(idxs: list[int]) -> dict[str, int]:
        if not idxs:
            return {}
        vc = pd.Series(cats[idxs]).value_counts()
        return {str(k): int(v) for k, v in sorted(vc.items(), key=lambda kv: str(kv[0]))}

    per_split_counts = {s: _counts_for(split_indices[s]) for s in ("train", "val", "test")}
    split_hash = compute_split_hash(config, dataset_version)

    split_index = SplitIndex(
        split_hash=split_hash,
        dataset_id=config.dataset_id,
        dataset_version=dataset_version,
        config=config,
        train_indices=split_indices["train"],
        val_indices=split_indices["val"],
        test_indices=split_indices["test"],
        per_split_counts=per_split_counts,
        warnings=warnings,
    )
    if save:
        split_index.save(artifacts_dir)
    return split_index


def compute_per_category_metrics(
    categories_test: np.ndarray | pd.Series,
    y_score_test: np.ndarray,
    threshold: float,
    *,
    expected_categories: list[str] | None = None,
    benign_label: str = "Normal",
    high_variance_threshold: int = 50,
) -> list[dict[str, Any]]:
    """Compute recall, precision, F1, and FPR per standard category at a fixed threshold.

    - BENIGN/Normal has recall excluded (None).
    - Zero-support categories return None (null) for all rate metrics, never 0.0.
    - Attack categories are evaluated against benign false positives (C vs BENIGN).
    """
    cats = np.asarray(categories_test, dtype=str)
    scores = np.asarray(y_score_test, dtype=np.float64)
    y_pred = (scores >= float(threshold)).astype(np.int64)

    benign_mask = cats == benign_label
    n_benign = int(benign_mask.sum())
    fp_benign = int((benign_mask & (y_pred == 1)).sum())
    tn_benign = n_benign - fp_benign
    benign_fpr = float(fp_benign / n_benign) if n_benign > 0 else None

    all_cats = list(expected_categories) if expected_categories is not None else sorted(set(cats.tolist()))
    rows: list[dict[str, Any]] = []

    for cat in all_cats:
        mask = cats == cat
        support = int(mask.sum())
        high_variance = support < high_variance_threshold

        if support == 0:
            rows.append(
                {
                    "category": cat,
                    "support": 0,
                    "high_variance": True,
                    "recall": None,
                    "precision": None,
                    "f1": None,
                    "fpr": None,
                    "warning": f"Zero support for category {cat!r}.",
                }
            )
            continue

        if cat == benign_label:
            # BENIGN excluded from attack recall; report FPR, benign precision (NPV), and benign F1
            fn_attack = int((~benign_mask & (y_pred == 0)).sum())
            prec_benign = float(tn_benign / (tn_benign + fn_attack)) if (tn_benign + fn_attack) > 0 else None
            spec_benign = float(tn_benign / n_benign) if n_benign > 0 else None
            f1_benign = (
                float(2 * prec_benign * spec_benign / (prec_benign + spec_benign))
                if (prec_benign is not None and spec_benign is not None and (prec_benign + spec_benign) > 0)
                else None
            )
            rows.append(
                {
                    "category": cat,
                    "support": support,
                    "high_variance": high_variance,
                    "recall": None,
                    "precision": prec_benign,
                    "f1": f1_benign,
                    "fpr": benign_fpr,
                    "note": "BENIGN excluded from recall",
                }
            )
            continue

        tp_c = int((mask & (y_pred == 1)).sum())
        recall_c = float(tp_c / support)
        if n_benign == 0:
            prec_c = 1.0 if tp_c > 0 else None
        else:
            prec_c = float(tp_c / (tp_c + fp_benign)) if (tp_c + fp_benign) > 0 else 0.0
        f1_c = (
            float(2 * prec_c * recall_c / (prec_c + recall_c))
            if (prec_c is not None and (prec_c + recall_c) > 0)
            else 0.0
        )
        rows.append(
            {
                "category": cat,
                "support": support,
                "high_variance": high_variance,
                "recall": recall_c,
                "precision": prec_c,
                "f1": f1_c,
                "fpr": benign_fpr,
            }
        )
    return rows


def run_trivial_baselines(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    *,
    mi_sample_fraction: float = 0.10,
    seed: int = 42,
) -> dict[str, Any]:
    """Train majority-class and single-feature MI-threshold baselines on the same split."""
    # 1. Majority class baseline
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    dummy_val_scores = dummy.predict_proba(X_val)[:, 1]
    dummy_test_scores = dummy.predict_proba(X_test)[:, 1]
    dummy_val_metrics = compute_classification_metrics(y_val, dummy_val_scores, threshold=0.5)
    dummy_test_metrics = compute_classification_metrics(y_test, dummy_test_scores, threshold=0.5)
    dummy_op = threshold_for_fpr(y_val, dummy_val_scores, target_fpr=0.001)
    dummy_det = detection_at_fpr(y_test, dummy_test_scores, dummy_op)

    # 2. Single strongest feature from Mutual Information (fitted on train subsample only)
    X_mi, y_mi, _ = stratified_subsample(X_train, y_train, fraction=mi_sample_fraction, seed=seed)
    mi_scores = mutual_info_classif(X_mi, y_mi, random_state=seed)
    best_feat_idx = int(np.argmax(mi_scores))
    best_feat_name = feature_names[best_feat_idx]
    best_feat_mi = float(mi_scores[best_feat_idx])

    lr_1d = LogisticRegression(random_state=seed, max_iter=500)
    lr_1d.fit(X_train[:, [best_feat_idx]], y_train)
    sf_val_scores = lr_1d.predict_proba(X_val[:, [best_feat_idx]])[:, 1]
    sf_test_scores = lr_1d.predict_proba(X_test[:, [best_feat_idx]])[:, 1]
    sf_val_metrics = compute_classification_metrics(y_val, sf_val_scores, threshold=0.5)
    sf_test_metrics = compute_classification_metrics(y_test, sf_test_scores, threshold=0.5)
    sf_op_01 = threshold_for_fpr(y_val, sf_val_scores, target_fpr=0.001)
    sf_det_01 = detection_at_fpr(y_test, sf_test_scores, sf_op_01)

    return {
        "majority_class": {
            "val_pr_auc": dummy_val_metrics["pr_auc"],
            "test_pr_auc": dummy_test_metrics["pr_auc"],
            "test_f1": dummy_test_metrics["f1"],
            "operating_point_0_1pct": {
                "val": dummy_op.to_dict(),
                "test": dummy_det,
            },
        },
        "single_feature_mi": {
            "feature_index": best_feat_idx,
            "feature_name": best_feat_name,
            "mutual_info_nats": best_feat_mi,
            "mi_sample_rows": int(len(y_mi)),
            "val_pr_auc": sf_val_metrics["pr_auc"],
            "test_pr_auc": sf_test_metrics["pr_auc"],
            "val_f1": sf_val_metrics["f1"],
            "test_f1": sf_test_metrics["f1"],
            "test_fpr": sf_test_metrics["fpr"],
            "operating_point_0_1pct": {
                "val": sf_op_01.to_dict(),
                "test": sf_det_01,
            },
        },
    }


def run_stage3a2_5_audit(
    *,
    near_dup_tolerance: float = 1e-2,
    seed: int = 42,
    retrain_best_model: bool = True,
) -> dict[str, Any]:
    """Run all 5 Stage 3A-2.5 audit analyses on the Stage 3A-2 CIC-IDS2017 experiment."""
    root = repo_root()
    exp_json_path = root / "artifacts" / "experiments" / "traditional_closed_set_cic2017_66245360abf1.json"
    exp_data = json.loads(exp_json_path.read_text(encoding="utf-8"))

    split_path = root / "artifacts" / "splits" / f"{exp_data['split_hash']}.json"
    pipe_dir = root / "artifacts" / "pipelines" / exp_data["pipeline_hash"]
    orig_split = SplitIndex.load(split_path)
    orig_pipe = FittedPipeline.load(pipe_dir)

    loaded = load_cic2017()
    X_train_orig = orig_pipe.transform(loaded.df.iloc[orig_split.train_indices][loaded.feature_columns])
    y_train_orig = loaded.df.iloc[orig_split.train_indices]["binary_label"].to_numpy(dtype=np.int64)
    X_val_orig = orig_pipe.transform(loaded.df.iloc[orig_split.val_indices][loaded.feature_columns])
    y_val_orig = loaded.df.iloc[orig_split.val_indices]["binary_label"].to_numpy(dtype=np.int64)
    X_test_orig = orig_pipe.transform(loaded.df.iloc[orig_split.test_indices][loaded.feature_columns])
    y_test_orig = loaded.df.iloc[orig_split.test_indices]["binary_label"].to_numpy(dtype=np.int64)
    test_cats_orig = loaded.df.iloc[orig_split.test_indices]["standard_category"].astype(str).to_numpy()

    # 1. Near-duplicate check
    log_event(logger, "audit_step_1", "Running exact and near-duplicate check on Stage 3A-2 split")
    sys.stdout.flush()
    near_dup_report = count_near_duplicates(
        X_train_orig,
        X_test_orig,
        thresholds=(1e-4, 1e-3, 1e-2, 5e-2, 1e-1),
        primary_threshold=near_dup_tolerance,
    )

    # 3. Per-category results for all 4 saved Stage 3A-2 models (no retraining)
    log_event(logger, "audit_step_3", "Evaluating per-category test metrics for saved Stage 3A-2 models")
    sys.stdout.flush()
    expected_cats = sorted(loaded.df["standard_category"].astype(str).unique().tolist())
    per_category_by_model: dict[str, Any] = {}
    for model_name, model_info in exp_data["models"].items():
        model_path = Path(model_info["model_path"])
        clf = BaseDetector.load(model_path)
        scores_test = clf.predict_proba(X_test_orig)
        thr_01 = float(model_info["operating_point_0_1pct"]["val"]["threshold"])
        thr_1 = float(model_info["operating_point_1pct"]["val"]["threshold"])
        per_category_by_model[model_name] = {
            "threshold_0_1pct_fpr": thr_01,
            "at_0_1pct_fpr": compute_per_category_metrics(
                test_cats_orig,
                scores_test,
                thr_01,
                expected_categories=expected_cats,
            ),
            "threshold_1pct_fpr": thr_1,
            "at_1pct_fpr": compute_per_category_metrics(
                test_cats_orig,
                scores_test,
                thr_1,
                expected_categories=expected_cats,
            ),
        }

    # 4. Baseline sanity check on same split
    log_event(logger, "audit_step_4", "Training trivial baselines on Stage 3A-2 split")
    sys.stdout.flush()
    baselines = run_trivial_baselines(
        X_train_orig,
        y_train_orig,
        X_val_orig,
        y_val_orig,
        X_test_orig,
        y_test_orig,
        orig_pipe.selected_feature_names_,
        mi_sample_fraction=0.10,
        seed=seed,
    )

    # 2. Group-aware re-split and best model retrain
    log_event(logger, "audit_step_2", "Building quantized group-aware split and retraining best model")
    sys.stdout.flush()
    X_all_orig_scaled = orig_pipe.transform(loaded.df[loaded.feature_columns])
    group_ids = assign_quantized_groups(X_all_orig_scaled, delta=near_dup_tolerance)
    n_groups = int(group_ids.max() + 1)
    del X_all_orig_scaled

    group_split_cfg = SplitConfig(
        dataset_id="cic2017",
        seed=seed,
        stratify_by="standard_category",
    )
    audit_dir = root / "artifacts" / "audits" / "stage3a2_5"
    group_split = build_group_aware_split(
        loaded.df["standard_category"].astype(str).to_numpy(),
        group_ids,
        group_split_cfg,
        dataset_version=f"{loaded.dataset_version}_grp_{near_dup_tolerance}",
        artifacts_dir=audit_dir,
        save=True,
    )

    # Fit a fresh pipeline on the group-aware train split ONLY
    grp_pipe = FittedPipeline(
        PreprocessingConfig(
            imputation_strategy="median",
            scaling_strategy="standard",
            drop_constant_features=True,
            imbalance_strategy="none",
            seed=seed,
        ),
        numeric_columns=loaded.numeric_columns,
        categorical_columns=loaded.categorical_columns,
    )
    X_tr_grp_df = loaded.df.iloc[group_split.train_indices][loaded.feature_columns]
    y_tr_grp = loaded.df.iloc[group_split.train_indices]["binary_label"].to_numpy(dtype=np.int64)
    X_va_grp_df = loaded.df.iloc[group_split.val_indices][loaded.feature_columns]
    y_va_grp = loaded.df.iloc[group_split.val_indices]["binary_label"].to_numpy(dtype=np.int64)
    X_te_grp_df = loaded.df.iloc[group_split.test_indices][loaded.feature_columns]
    y_te_grp = loaded.df.iloc[group_split.test_indices]["binary_label"].to_numpy(dtype=np.int64)

    X_tr_grp, y_tr_grp = grp_pipe.fit_transform_train(X_tr_grp_df, y_tr_grp)
    X_va_grp = grp_pipe.transform(X_va_grp_df)
    X_te_grp = grp_pipe.transform(X_te_grp_df)
    grp_pipe.save(artifacts_dir=audit_dir)

    # Verify post-group-split near-duplicate reduction
    post_group_near_dups = count_near_duplicates(
        X_tr_grp,
        X_te_grp,
        thresholds=(1e-4, 1e-3, 1e-2, 5e-2, 1e-1),
        primary_threshold=near_dup_tolerance,
    )

    # Identify best model from Stage 3A-2 by val_pr_auc
    best_model_name = max(
        exp_data["models"].keys(),
        key=lambda m: float(exp_data["models"][m]["val_metrics"]["pr_auc"]),
    )
    retrain_comparison: dict[str, Any] = {
        "best_model_name": best_model_name,
        "retrained": False,
    }

    if retrain_best_model:
        X_search_grp, y_search_grp, _ = stratified_subsample(X_tr_grp, y_tr_grp, fraction=0.10, seed=seed)
        grp_search = run_random_search(
            best_model_name,
            X_search_grp,
            y_search_grp,
            n_trials=30,
            cv_folds=3,
            subsample_fraction=0.10,
            seed=seed,
        )
        best_t = grp_search["best_trial"]
        grp_eval = evaluate_and_refit_model(
            best_model_name,
            X_tr_grp,
            y_tr_grp,
            X_va_grp,
            y_va_grp,
            X_te_grp,
            y_te_grp,
            best_params=best_t["params"],
            best_trial_index=best_t["trial_index"],
            best_trial_rank=best_t["rank"],
            n_trials=30,
            subsample_fraction=0.10,
            split_hash=group_split.split_hash,
            pipeline_hash=grp_pipe.pipeline_hash_,
            exp_dir=audit_dir / "models",
        )
        orig_best = exp_data["models"][best_model_name]
        retrain_comparison = {
            "best_model_name": best_model_name,
            "retrained": True,
            "group_split_result": grp_eval,
            "metric_differences_group_minus_orig": {
                "val_pr_auc": float(grp_eval["val_metrics"]["pr_auc"] - orig_best["val_metrics"]["pr_auc"]),
                "val_f1": float(grp_eval["val_metrics"]["f1"] - orig_best["val_metrics"]["f1"]),
                "test_pr_auc": float(grp_eval["test_metrics"]["pr_auc"] - orig_best["test_metrics"]["pr_auc"]),
                "test_f1": float(grp_eval["test_metrics"]["f1"] - orig_best["test_metrics"]["f1"]),
                "test_fpr": float(grp_eval["test_metrics"]["fpr"] - orig_best["test_metrics"]["fpr"]),
                "det_at_0_1pct_fpr": (
                    float(
                        grp_eval["operating_point_0_1pct"]["test"]["detection_rate"]
                        - orig_best["operating_point_0_1pct"]["test"]["detection_rate"]
                    )
                    if grp_eval["operating_point_0_1pct"]["test"]["detection_rate"] is not None
                    else None
                ),
                "det_at_1pct_fpr": (
                    float(
                        grp_eval["operating_point_1pct"]["test"]["detection_rate"]
                        - orig_best["operating_point_1pct"]["test"]["detection_rate"]
                    )
                    if grp_eval["operating_point_1pct"]["test"]["detection_rate"] is not None
                    else None
                ),
            },
        }

    audit_result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "original_experiment_id": exp_data["experiment_id"],
        "original_split_hash": orig_split.split_hash,
        "original_pipeline_hash": orig_pipe.pipeline_hash_,
        "near_duplicate_check": near_dup_report,
        "group_aware_split": {
            "delta": near_dup_tolerance,
            "total_groups": n_groups,
            "split_hash": group_split.split_hash,
            "row_counts": {
                "train": len(group_split.train_indices),
                "val": len(group_split.val_indices),
                "test": len(group_split.test_indices),
            },
            "per_split_counts": group_split.per_split_counts,
            "warnings": group_split.warnings,
            "post_split_near_duplicates": post_group_near_dups,
        },
        "orig_split_counts": orig_split.per_split_counts,
        "best_model_retrain": retrain_comparison,
        "per_category_results": per_category_by_model,
        "baselines": baselines,
    }
    out_path = root / "artifacts" / "audits" / "stage3a2_5_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(audit_result, indent=2) + "\n", encoding="utf-8")
    audit_result["audit_json_path"] = str(out_path)
    return audit_result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 3A-2.5 closed-set audit.")
    parser.add_argument("--tolerance", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-retrain", action="store_true")
    args = parser.parse_args(argv)
    res = run_stage3a2_5_audit(
        near_dup_tolerance=args.tolerance,
        seed=args.seed,
        retrain_best_model=not args.skip_retrain,
    )
    print(json.dumps({"audit_json_path": res["audit_json_path"], "near_duplicate_check": res["near_duplicate_check"], "baselines": res["baselines"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

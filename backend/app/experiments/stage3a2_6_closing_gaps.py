"""Stage 3A-2.6: Group-aware 4-model retraining, grouping sensitivity, Wilson CIs, and Bot failure analysis."""

from __future__ import annotations

import argparse
import json
import logging
import math
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from app.core.logging import get_logger, log_event
from app.core.run_config import RunConfig, capture_run_metadata
from app.data.loader import LoadedDataset, load_cic2017
from app.data.manifest import repo_root
from app.data.splits import SplitConfig, SplitIndex
from app.db.models import Experiment
from app.db.repository import create_record, init_db, update_record
from app.db.session import create_db_engine, get_session_factory, session_scope
from app.experiments.stage3a2_5_audit import (
    assign_quantized_groups,
    build_group_aware_split,
    compute_per_category_metrics,
    count_near_duplicates,
)
from app.experiments.traditional_closed_set import (
    evaluate_and_refit_model,
    run_random_search,
    stratified_subsample,
)
from app.models.registry import MODEL_REGISTRY
from app.models.traditional.base import BaseDetector
from app.preprocessing.config import PreprocessingConfig
from app.preprocessing.pipeline import FittedPipeline

logger = get_logger(__name__)

RARE_AUDIT_CATEGORIES = (
    "Infiltration",
    "Heartbleed",
    "Web Attack - Sql Injection",
    "Bot",
)


def wilson_interval(detected: int, total: int, z: float = 1.959963984540054) -> dict[str, Any]:
    """Compute proportion and 95% Wilson score confidence interval."""
    if total < 0 or detected < 0 or detected > total:
        raise ValueError(f"Invalid counts: detected={detected}, total={total}")
    if total == 0:
        return {
            "detected": 0,
            "total": 0,
            "recall": None,
            "ci_low": None,
            "ci_high": None,
            "z": float(z),
        }
    p = detected / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p)) / total + z2 / (4.0 * total * total))) / denom
    return {
        "detected": int(detected),
        "total": int(total),
        "recall": float(p),
        "ci_low": float(max(0.0, center - margin)),
        "ci_high": float(min(1.0, center + margin)),
        "z": float(z),
    }


def assign_nn_graph_groups(
    X_scaled: np.ndarray,
    radius: float = 0.01,
    k_neighbors: int = 16,
) -> np.ndarray:
    """Assign group IDs from connected components on pairs within L2 <= radius.

    Combines exact-vector deduplication, safe-clique hypercube cells (side = radius / sqrt(d)),
    and parallel cKDTree k-NN edges within L2 <= radius.
    """
    X_arr = np.asarray(X_scaled, dtype=np.float32)
    n_rows, n_dims = X_arr.shape
    if n_rows == 0:
        return np.array([], dtype=np.int64)

    # 1. Collapse exact duplicate transformed rows first
    h_exact = pd.util.hash_pandas_object(pd.DataFrame(X_arr), index=False).to_numpy(dtype=np.uint64)
    _, first_u, inv_u = np.unique(h_exact, return_index=True, return_inverse=True)
    X_u = X_arr[first_u]
    n_u = len(X_u)

    # 2. Safe-clique hypercubes (any two points in the same cell have L2 <= radius)
    side = radius / math.sqrt(max(1, n_dims))
    q_cells = np.floor(X_u / side).astype(np.int64)
    h_cells = pd.util.hash_pandas_object(pd.DataFrame(q_cells), index=False).to_numpy(dtype=np.uint64)
    _, cell_first, cell_inv = np.unique(h_cells, return_index=True, return_inverse=True)
    cell_edges_r = np.arange(n_u, dtype=np.int32)
    cell_edges_c = cell_first[cell_inv].astype(np.int32)

    # 3. Parallel cKDTree k-NN edges within L2 <= radius
    k_eff = min(k_neighbors, n_u)
    tree = cKDTree(X_u)
    dists, nbrs = tree.query(X_u, k=k_eff, distance_upper_bound=radius, workers=-1)
    if k_eff == 1:
        dists = dists[:, None]
        nbrs = nbrs[:, None]
    valid = np.isfinite(dists) & (nbrs < n_u)
    knn_r = np.repeat(np.arange(n_u, dtype=np.int32), k_eff)[valid.ravel()]
    knn_c = nbrs.ravel()[valid.ravel()].astype(np.int32)

    all_r = np.concatenate([cell_edges_r, knn_r])
    all_c = np.concatenate([cell_edges_c, knn_c])
    adj = csr_matrix((np.ones(len(all_r), dtype=np.int8), (all_r, all_c)), shape=(n_u, n_u))
    _, labels_u = connected_components(adj, directed=False)
    return labels_u[inv_u].astype(np.int64)


def assign_groups(
    X_scaled: np.ndarray,
    method: Literal["quantized", "nn_graph"],
    delta: float = 0.01,
    k_neighbors: int = 16,
) -> np.ndarray:
    """Dispatch deterministic group assignment for quantized or nn_graph grouping."""
    if method == "quantized":
        return assign_quantized_groups(X_scaled, delta=delta)
    if method == "nn_graph":
        return assign_nn_graph_groups(X_scaled, radius=delta, k_neighbors=k_neighbors)
    raise ValueError(f"Unsupported grouping method: {method!r}")


def verify_no_cross_split_exact_matches(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
) -> dict[str, Any]:
    """Verify cross-split exact matches == 0 and count cross-split L2 <= 1e-4 neighbors."""
    tr_te = count_near_duplicates(X_train, X_test, thresholds=(1e-4, 1e-3, 1e-2), primary_threshold=1e-4)
    tr_va = count_near_duplicates(X_train, X_val, thresholds=(1e-4,), primary_threshold=1e-4)
    va_te = count_near_duplicates(X_val, X_test, thresholds=(1e-4,), primary_threshold=1e-4)

    total_exact = tr_te["exact_matches"] + tr_va["exact_matches"] + va_te["exact_matches"]
    if total_exact > 0:
        raise AssertionError(
            f"Cross-split exact matches detected: train-test={tr_te['exact_matches']}, "
            f"train-val={tr_va['exact_matches']}, val-test={va_te['exact_matches']}"
        )
    return {
        "train_test_exact_matches": tr_te["exact_matches"],
        "train_val_exact_matches": tr_va["exact_matches"],
        "val_test_exact_matches": va_te["exact_matches"],
        "train_test_1e_4_neighbors": tr_te["near_duplicate_counts"]["0.0001"],
        "train_test_1e_4_share": tr_te["near_duplicate_shares"]["0.0001"],
        "train_test_1e_3_neighbors": tr_te["near_duplicate_counts"]["0.001"],
        "train_test_1e_2_neighbors": tr_te["near_duplicate_counts"]["0.01"],
    }


def build_and_verify_group_split(
    categories: np.ndarray | pd.Series,
    X_for_grouping: np.ndarray,
    *,
    method: Literal["quantized", "nn_graph"],
    delta: float,
    dataset_id: str = "cic2017",
    dataset_version: str,
    seed: int = 42,
    artifacts_dir: Path | None = None,
    save: bool = True,
) -> tuple[SplitIndex, np.ndarray, dict[str, Any]]:
    """Assign groups, build SplitIndex, and verify zero cross-split exact matches."""
    group_ids = assign_groups(X_for_grouping, method=method, delta=delta)
    _, counts = np.unique(group_ids, return_counts=True)
    policy_tag = f"{method}_{delta}"
    cfg = SplitConfig(dataset_id=dataset_id, seed=seed, stratify_by="standard_category")
    split_idx = build_group_aware_split(
        categories,
        group_ids,
        cfg,
        dataset_version=f"{dataset_version}_{policy_tag}",
        artifacts_dir=artifacts_dir,
        save=save,
    )
    cross_stats = verify_no_cross_split_exact_matches(
        X_for_grouping[split_idx.train_indices],
        X_for_grouping[split_idx.val_indices],
        X_for_grouping[split_idx.test_indices],
    )
    cross_stats["group_count"] = int(len(counts))
    cross_stats["largest_group_size"] = int(counts.max()) if len(counts) > 0 else 0
    return split_idx, group_ids, cross_stats


def analyze_bot_failure(
    lr_model: BaseDetector,
    X_test: np.ndarray,
    test_categories: np.ndarray,
    feature_names: list[str],
    threshold_0_1pct: float,
) -> dict[str, Any]:
    """Analyze Logistic Regression's Bot probability distribution and top Bot-vs-Benign feature shifts."""
    probs = lr_model.predict_proba(X_test)
    cats = np.asarray(test_categories, dtype=str)
    bot_mask = cats == "Bot"
    benign_mask = cats == "Normal"

    def _summary(arr: np.ndarray) -> dict[str, float]:
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        return {
            "count": int(len(arr)),
            "median": float(med),
            "q25": float(q25),
            "q75": float(q75),
            "iqr": float(q75 - q25),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "mean": float(arr.mean()),
        }

    bot_probs = probs[bot_mask]
    benign_probs = probs[benign_mask]

    X_bot = X_test[bot_mask].astype(np.float64)
    X_benign = X_test[benign_mask].astype(np.float64)
    n_b, n_n = len(X_bot), len(X_benign)
    mean_b = X_bot.mean(axis=0)
    mean_n = X_benign.mean(axis=0)
    var_b = X_bot.var(axis=0, ddof=1) if n_b > 1 else np.zeros(X_bot.shape[1])
    var_n = X_benign.var(axis=0, ddof=1) if n_n > 1 else np.zeros(X_benign.shape[1])
    pooled_std = np.sqrt(((n_b - 1) * var_b + (n_n - 1) * var_n) / max(1, n_b + n_n - 2))

    # Standardized mean difference (Cohen's d); guard zero pooled std
    smd = np.where(pooled_std > 1e-12, (mean_b - mean_n) / pooled_std, 0.0)
    abs_smd = np.abs(smd)
    top_idx = np.argsort(abs_smd)[::-1][:10]

    # Also extract LR coefficients to show why those shifts did or did not trigger Bot predictions
    lr_coefs = getattr(lr_model, "_estimator", None)
    coef_vec = lr_coefs.coef_[0] if lr_coefs is not None and hasattr(lr_coefs, "coef_") else None

    top_features = []
    for idx in top_idx[:3]:
        i = int(idx)
        entry: dict[str, Any] = {
            "feature": feature_names[i],
            "standardized_mean_diff": float(smd[i]),
            "abs_standardized_mean_diff": float(abs_smd[i]),
            "bot_mean_scaled": float(mean_b[i]),
            "benign_mean_scaled": float(mean_n[i]),
        }
        if coef_vec is not None:
            entry["lr_coefficient"] = float(coef_vec[i])
            entry["expected_logit_contribution"] = float((mean_b[i] - mean_n[i]) * coef_vec[i])
        top_features.append(entry)

    return {
        "threshold_0_1pct_fpr": float(threshold_0_1pct),
        "bot_detected_at_0_1pct": int((bot_probs >= threshold_0_1pct).sum()),
        "bot_total": int(n_b),
        "bot_prob_stats": _summary(bot_probs),
        "benign_prob_stats": _summary(benign_probs),
        "top_3_features_by_smd": top_features,
    }


def _label_original_random_experiment(db_path: Path) -> None:
    """Annotate original Experiment 5 as random-split without altering its metrics or hash."""
    if not db_path.is_file():
        return
    con = sqlite3.connect(str(db_path))
    try:
        cur = con.cursor()
        row = cur.execute("SELECT id, name, config FROM experiments WHERE id = 5").fetchone()
        if row is not None:
            exp_id, name, cfg_str = row
            cfg = json.loads(cfg_str)
            cfg["split_policy"] = "random_stratified"
            new_name = (
                "traditional_closed_set_cic2017_random_split"
                if name == "traditional_closed_set_cic2017"
                else name
            )
            cur.execute(
                "UPDATE experiments SET name = ?, config = ? WHERE id = ?",
                (new_name, json.dumps(cfg), exp_id),
            )
            con.commit()
    finally:
        con.close()


def _prepare_group_pipeline_arrays(
    loaded: LoadedDataset,
    split_idx: SplitIndex,
    seed: int,
    artifacts_dir: Path,
) -> tuple[FittedPipeline, dict[str, np.ndarray]]:
    prep_cfg = PreprocessingConfig(
        imputation_strategy="median",
        scaling_strategy="standard",
        drop_constant_features=True,
        imbalance_strategy="none",
        seed=seed,
    )
    pipe = FittedPipeline(
        prep_cfg,
        numeric_columns=loaded.numeric_columns,
        categorical_columns=loaded.categorical_columns,
    )
    X_tr_df = loaded.df.iloc[split_idx.train_indices][loaded.feature_columns]
    y_tr = loaded.df.iloc[split_idx.train_indices]["binary_label"].to_numpy(dtype=np.int64)
    X_va_df = loaded.df.iloc[split_idx.val_indices][loaded.feature_columns]
    y_va = loaded.df.iloc[split_idx.val_indices]["binary_label"].to_numpy(dtype=np.int64)
    X_te_df = loaded.df.iloc[split_idx.test_indices][loaded.feature_columns]
    y_te = loaded.df.iloc[split_idx.test_indices]["binary_label"].to_numpy(dtype=np.int64)

    X_tr_t, y_tr_t = pipe.fit_transform_train(X_tr_df, y_tr)
    X_va_t = pipe.transform(X_va_df)
    X_te_t = pipe.transform(X_te_df)
    pipe.save(artifacts_dir=artifacts_dir)
    return pipe, {
        "X_train": X_tr_t,
        "y_train": y_tr_t,
        "X_val": X_va_t,
        "y_val": y_va,
        "X_test": X_te_t,
        "y_test": y_te,
        "test_cats": loaded.df.iloc[split_idx.test_indices]["standard_category"].astype(str).to_numpy(),
    }


def run_stage3a2_6(
    *,
    seed: int = 42,
    n_trials: int = 30,
    cv_folds: int = 3,
    subsample_fraction: float = 0.10,
    headline_method: Literal["quantized", "nn_graph"] = "quantized",
    headline_delta: float = 0.01,
    mode: Literal["all", "sensitivity-only", "headline-only"] = "all",
) -> dict[str, Any]:
    """Execute Stage 3A-2.6 grouping sensitivity and/or 4-model headline group-aware training."""
    root = repo_root()
    base_artifacts = root / "artifacts"
    stage_dir = base_artifacts / "stage3a2_6"
    stage_dir.mkdir(parents=True, exist_ok=True)
    sens_cache_path = stage_dir / "grouping_sensitivity.json"
    db_path = base_artifacts / "ids_platform.db"
    _label_original_random_experiment(db_path)

    loaded = load_cic2017()
    orig_pipe = FittedPipeline.load(base_artifacts / "pipelines" / "d879f1b9fc05d347")
    X_all_scaled = orig_pipe.transform(loaded.df[loaded.feature_columns])
    cats_all = loaded.df["standard_category"].astype(str).to_numpy()

    audit_3a25_path = base_artifacts / "audits" / "stage3a2_5_audit.json"
    audit_3a25 = json.loads(audit_3a25_path.read_text(encoding="utf-8")) if audit_3a25_path.is_file() else None

    sensitivity_configs = [
        {"label": "quantized_delta_0.005", "method": "quantized", "delta": 0.005},
        {"label": "quantized_delta_0.01", "method": "quantized", "delta": 0.01},
        {"label": "quantized_delta_0.02", "method": "quantized", "delta": 0.02},
        {"label": "nn_graph_l2_0.01", "method": "nn_graph", "delta": 0.01},
    ]

    sensitivity_results: dict[str, Any] = {}
    if mode == "headline-only" and sens_cache_path.is_file():
        sensitivity_results = json.loads(sens_cache_path.read_text(encoding="utf-8"))
        configs_to_run = [
            sc for sc in sensitivity_configs if sc["method"] == headline_method and sc["delta"] == headline_delta
        ]
    else:
        configs_to_run = sensitivity_configs

    headline_split_bundle: tuple[SplitIndex, FittedPipeline, dict[str, np.ndarray], dict[str, Any]] | None = None

    for sc in configs_to_run:
        label = sc["label"]
        method = sc["method"]
        delta = sc["delta"]
        log_event(logger, "sensitivity_started", f"Running grouping sensitivity for {label}", label=label)
        sys.stdout.flush()

        sens_dir = stage_dir / "sensitivity" / label
        split_idx, _, cross_pre_stats = build_and_verify_group_split(
            cats_all,
            X_all_scaled,
            method=method,  # type: ignore[arg-type]
            delta=delta,
            dataset_id="cic2017",
            dataset_version=loaded.dataset_version,
            seed=seed,
            artifacts_dir=sens_dir,
            save=True,
        )
        pipe_s, arrays_s = _prepare_group_pipeline_arrays(loaded, split_idx, seed=seed, artifacts_dir=sens_dir)
        cross_post_stats = verify_no_cross_split_exact_matches(
            arrays_s["X_train"], arrays_s["X_val"], arrays_s["X_test"]
        )
        cross_post_stats["group_count"] = cross_pre_stats["group_count"]
        cross_post_stats["largest_group_size"] = cross_pre_stats["largest_group_size"]

        if method == headline_method and delta == headline_delta:
            headline_split_bundle = (split_idx, pipe_s, arrays_s, cross_post_stats)
            if mode == "headline-only" and label in sensitivity_results:
                continue

        if (
            label == "quantized_delta_0.01"
            and audit_3a25 is not None
            and audit_3a25["best_model_retrain"].get("retrained")
            and audit_3a25["group_aware_split"]["row_counts"]["train"] == len(split_idx.train_indices)
        ):
            rf_eval = audit_3a25["best_model_retrain"]["group_split_result"]
        else:
            X_srch, y_srch, _ = stratified_subsample(
                arrays_s["X_train"], arrays_s["y_train"], fraction=subsample_fraction, seed=seed
            )
            srch = run_random_search(
                "random_forest",
                X_srch,
                y_srch,
                n_trials=n_trials,
                cv_folds=cv_folds,
                subsample_fraction=subsample_fraction,
                seed=seed,
            )
            best_t = srch["best_trial"]
            rf_eval = evaluate_and_refit_model(
                "random_forest",
                arrays_s["X_train"],
                arrays_s["y_train"],
                arrays_s["X_val"],
                arrays_s["y_val"],
                arrays_s["X_test"],
                arrays_s["y_test"],
                best_params=best_t["params"],
                best_trial_index=best_t["trial_index"],
                best_trial_rank=best_t["rank"],
                n_trials=n_trials,
                subsample_fraction=subsample_fraction,
                split_hash=split_idx.split_hash,
                pipeline_hash=pipe_s.pipeline_hash_,
                exp_dir=sens_dir / "models",
            )

        sensitivity_results[label] = {
            "method": method,
            "delta": delta,
            "split_hash": split_idx.split_hash,
            "pipeline_hash": pipe_s.pipeline_hash_,
            "row_counts": {
                "train": len(split_idx.train_indices),
                "val": len(split_idx.val_indices),
                "test": len(split_idx.test_indices),
            },
            "cross_split_stats": cross_post_stats,
            "best_model_name": "random_forest",
            "test_pr_auc": rf_eval["test_metrics"]["pr_auc"],
            "val_pr_auc": rf_eval["val_metrics"]["pr_auc"],
            "det_at_0_1pct_fpr": rf_eval["operating_point_0_1pct"]["test"]["detection_rate"],
            "test_fpr_at_0_1pct_target": rf_eval["operating_point_0_1pct"]["test"]["test_fpr"],
            "best_params": rf_eval["best_params"],
        }
        sens_cache_path.write_text(json.dumps(sensitivity_results, indent=2) + "\n", encoding="utf-8")

    if mode == "sensitivity-only":
        return {
            "results_json_path": str(sens_cache_path),
            "experiment_id": None,
            "grouping_sensitivity": sensitivity_results,
        }

    del X_all_scaled
    assert headline_split_bundle is not None
    h_split, h_pipe, h_arrays, h_cross_stats = headline_split_bundle

    # ------------------------------------------------------------------
    # Section 1 & 5: Retrain ALL 4 models on headline group-aware split under new Experiment
    # ------------------------------------------------------------------
    runtime_meta = capture_run_metadata()
    model_list = list(MODEL_REGISTRY.keys())
    run_cfg = RunConfig(
        experiment_name=f"traditional_closed_set_cic2017_group_{headline_method}_{headline_delta}",
        split=h_split.config,
        preprocessing=h_pipe.config,
        model_name=",".join(model_list),
        hyperparameters={
            "split_policy": f"group_aware_{headline_method}_{headline_delta}",
            "group_split_hash": h_split.split_hash,
            "pipeline_hash": h_pipe.pipeline_hash_,
            "models": model_list,
            "n_trials": n_trials,
            "cv_folds": cv_folds,
            "subsample_fraction": subsample_fraction,
        },
        search_budget=n_trials,
        seed=seed,
    )

    X_train, y_train = h_arrays["X_train"], h_arrays["y_train"]
    X_val, y_val = h_arrays["X_val"], h_arrays["y_val"]
    X_test, y_test = h_arrays["X_test"], h_arrays["y_test"]
    test_cats = h_arrays["test_cats"]
    X_search, y_search, _ = stratified_subsample(X_train, y_train, fraction=subsample_fraction, seed=seed)

    engine = create_db_engine()
    init_db(engine)
    factory = get_session_factory(engine)
    exp_dir = base_artifacts / "models" / run_cfg.config_hash[:16]

    headline_models: dict[str, Any] = {}
    rare_wilson_by_model: dict[str, Any] = {}
    per_category_by_model: dict[str, Any] = {}
    bot_analysis: dict[str, Any] = {}
    expected_cats = sorted(loaded.df["standard_category"].astype(str).unique().tolist())

    with session_scope(factory) as session:
        exp_row = create_record(
            session,
            Experiment(
                name=run_cfg.experiment_name,
                status="running",
                config={
                    "split_policy": f"group_aware_{headline_method}_{headline_delta}",
                    "split_hash": h_split.split_hash,
                    "run_config": run_cfg.model_dump(mode="json"),
                    "runtime_metadata": runtime_meta,
                },
                config_hash=run_cfg.config_hash,
                dataset_id=loaded.dataset_id,
                dataset_version=h_split.dataset_version,
                seed=seed,
                started_at=datetime.now(timezone.utc),
            ),
        )
        experiment_id = exp_row.id

        try:
            for m_name in model_list:
                log_event(
                    logger,
                    "group_model_started",
                    f"Running 30-trial search and refit for {m_name} on headline group-aware split",
                    model_name=m_name,
                    split_hash=h_split.split_hash,
                )
                sys.stdout.flush()
                search_res = run_random_search(
                    m_name,
                    X_search,
                    y_search,
                    n_trials=n_trials,
                    cv_folds=cv_folds,
                    subsample_fraction=subsample_fraction,
                    seed=seed,
                    session=session,
                    experiment_id=experiment_id,
                )
                best_t = search_res["best_trial"]
                eval_res = evaluate_and_refit_model(
                    m_name,
                    X_train,
                    y_train,
                    X_val,
                    y_val,
                    X_test,
                    y_test,
                    best_params=best_t["params"],
                    best_trial_index=best_t["trial_index"],
                    best_trial_rank=best_t["rank"],
                    n_trials=n_trials,
                    subsample_fraction=subsample_fraction,
                    split_hash=h_split.split_hash,
                    pipeline_hash=h_pipe.pipeline_hash_,
                    exp_dir=exp_dir,
                    session=session,
                    experiment_id=experiment_id,
                )
                eval_res["search_summary"] = {
                    "best_cv_pr_auc_mean": best_t["mean_pr_auc"],
                    "best_cv_pr_auc_std": best_t["std_pr_auc"],
                    "best_cv_f1_mean": best_t["mean_f1"],
                    "best_cv_f1_std": best_t["std_f1"],
                }
                headline_models[m_name] = eval_res

                # Section 3: Wilson CIs for rare categories on test split at val 0.1% FPR threshold
                clf = BaseDetector.load(Path(eval_res["model_path"]))
                scores_test = clf.predict_proba(X_test)
                thr_01 = float(eval_res["operating_point_0_1pct"]["val"]["threshold"])
                y_pred_01 = (scores_test >= thr_01).astype(np.int64)

                per_category_by_model[m_name] = compute_per_category_metrics(
                    test_cats,
                    scores_test,
                    thr_01,
                    expected_categories=expected_cats,
                )

                rare_wilson_by_model[m_name] = {}
                for r_cat in RARE_AUDIT_CATEGORIES:
                    mask = test_cats == r_cat
                    total_c = int(mask.sum())
                    detected_c = int((mask & (y_pred_01 == 1)).sum())
                    rare_wilson_by_model[m_name][r_cat] = wilson_interval(detected_c, total_c)

                # Section 4: Bot failure analysis on Logistic Regression
                if m_name == "logistic_regression":
                    bot_analysis = analyze_bot_failure(
                        clf,
                        X_test,
                        test_cats,
                        h_pipe.selected_feature_names_,
                        thr_01,
                    )

            update_record(
                session,
                exp_row,
                status="completed",
                finished_at=datetime.now(timezone.utc),
            )
        except Exception as exc:
            update_record(
                session,
                exp_row,
                status="failed",
                finished_at=datetime.now(timezone.utc),
                error=str(exc),
            )
            raise

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "experiment_id": experiment_id,
        "experiment_name": run_cfg.experiment_name,
        "config_hash": run_cfg.config_hash,
        "headline_grouping": {
            "method": headline_method,
            "delta": headline_delta,
            "split_hash": h_split.split_hash,
            "pipeline_hash": h_pipe.pipeline_hash_,
            "row_counts": {
                "train": int(len(y_train)),
                "train_search_subsample": int(len(y_search)),
                "val": int(len(y_val)),
                "test": int(len(y_test)),
            },
            "per_split_counts": h_split.per_split_counts,
            "cross_split_stats": h_cross_stats,
            "warnings": h_split.warnings,
        },
        "grouping_sensitivity": sensitivity_results,
        "headline_models": headline_models,
        "rare_category_wilson_ci": rare_wilson_by_model,
        "per_category_at_0_1pct_fpr": per_category_by_model,
        "bot_failure_analysis_lr": bot_analysis,
        "runtime_metadata": runtime_meta,
    }
    out_path = stage_dir / "stage3a2_6_results.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["results_json_path"] = str(out_path)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 3A-2.6 closing gaps pipeline.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--subsample-fraction", type=float, default=0.10)
    parser.add_argument("--headline-method", default="quantized", choices=["quantized", "nn_graph"])
    parser.add_argument("--headline-delta", type=float, default=0.01)
    parser.add_argument("--mode", default="all", choices=["all", "sensitivity-only", "headline-only"])
    args = parser.parse_args(argv)

    res = run_stage3a2_6(
        seed=args.seed,
        n_trials=args.n_trials,
        cv_folds=args.cv_folds,
        subsample_fraction=args.subsample_fraction,
        headline_method=args.headline_method,
        headline_delta=args.headline_delta,
        mode=args.mode,
    )
    print(json.dumps({"results_json_path": res["results_json_path"], "experiment_id": res["experiment_id"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Closed-set traditional ML experiment runner (search, refit, operating points, persistence)."""

from __future__ import annotations

import argparse
import json
import logging
import math
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from app.core.logging import get_logger, log_event
from app.core.run_config import RunConfig, capture_run_metadata
from app.data.loader import LoadedDataset, load_dataset
from app.data.manifest import repo_root, sha256_file
from app.data.splits import SplitConfig, SplitIndex, build_split
from app.db.models import Artifact, Experiment, Run, RunMetric
from app.db.repository import create_record, init_db, update_record
from app.db.session import create_db_engine, get_session_factory, session_scope
from app.evaluation.metrics import compute_classification_metrics
from app.evaluation.thresholds import detection_at_fpr, threshold_for_fpr
from app.models.registry import MODEL_REGISTRY, build_model, load_search_spaces
from app.preprocessing.config import PreprocessingConfig
from app.preprocessing.pipeline import FittedPipeline

logger = get_logger(__name__)


def sample_search_trials(
    model_name: str,
    n_trials: int = 30,
    seed: int = 42,
    root: Path | None = None,
) -> list[dict[str, Any]]:
    """Sample deterministic random-search hyperparameter trials from search_spaces.yaml."""
    spec = load_search_spaces(root)["models"][model_name]
    defaults = dict(spec.get("default", {}))
    space = spec.get("search_space", {})

    # Offset RNG deterministically by model name hash while keeping fixed seed reproducible
    rng = np.random.Generator(np.random.PCG64(seed))
    trials: list[dict[str, Any]] = []
    for _ in range(n_trials):
        params = dict(defaults)
        for param_name, cfg in space.items():
            ptype = cfg["type"]
            if ptype == "choice":
                values = cfg["values"]
                idx = int(rng.integers(0, len(values)))
                params[param_name] = values[idx]
            elif ptype == "int_range":
                params[param_name] = int(rng.integers(int(cfg["low"]), int(cfg["high"]) + 1))
            elif ptype == "uniform":
                val = float(rng.uniform(float(cfg["low"]), float(cfg["high"])))
                params[param_name] = round(val, 6)
            elif ptype == "log_uniform":
                log_low = math.log(float(cfg["low"]))
                log_high = math.log(float(cfg["high"]))
                val = float(math.exp(rng.uniform(log_low, log_high)))
                params[param_name] = float(f"{val:.6g}")
            else:
                raise ValueError(f"Unsupported search space type {ptype!r} for {model_name}.{param_name}")
        if "random_state" in params:
            params["random_state"] = seed
        trials.append(params)
    return trials


def stratified_subsample(
    X: np.ndarray,
    y: np.ndarray,
    fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a stratified subsample of (X, y) and its selected indices."""
    if fraction >= 1.0:
        idx = np.arange(len(y), dtype=np.int64)
        return X, y, idx
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=fraction, random_state=seed)
    sub_idx, _ = next(splitter.split(X, y))
    sub_idx = np.sort(sub_idx)
    return X[sub_idx], y[sub_idx], sub_idx


def measure_inference_latency_ms_per_1k(
    model: Any,
    X_sample: np.ndarray,
    n_runs: int = 5,
    max_rows: int = 10_000,
) -> float:
    """Measure median inference latency in ms per 1,000 rows over n_runs."""
    X_bench = X_sample[: min(max_rows, len(X_sample))]
    if len(X_bench) == 0:
        return 0.0
    # Warm up once
    _ = model.predict_proba(X_bench[: min(128, len(X_bench))])
    timings_ms_per_1k: list[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = model.predict_proba(X_bench)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        timings_ms_per_1k.append((elapsed_ms / len(X_bench)) * 1000.0)
    return float(round(statistics.median(timings_ms_per_1k), 4))


def run_random_search(
    model_name: str,
    X_search: np.ndarray,
    y_search: np.ndarray,
    *,
    n_trials: int = 30,
    cv_folds: int = 3,
    subsample_fraction: float = 0.10,
    seed: int = 42,
    session=None,
    experiment_id: int | None = None,
) -> dict[str, Any]:
    """Execute stratified K-fold random search and record every trial and fold metric."""
    trials = sample_search_trials(model_name, n_trials=n_trials, seed=seed)
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    folds = list(skf.split(X_search, y_search))

    trial_records: list[dict[str, Any]] = []
    for trial_idx, params in enumerate(trials):
        t_start = datetime.now(timezone.utc)
        fold_pr_aucs: list[float] = []
        fold_f1s: list[float] = []

        for fold_idx, (tr_idx, va_idx) in enumerate(folds):
            X_f_tr, y_f_tr = X_search[tr_idx], y_search[tr_idx]
            X_f_va, y_f_va = X_search[va_idx], y_search[va_idx]
            clf = build_model(model_name, params)
            clf.fit(X_f_tr, y_f_tr, eval_set=(X_f_va, y_f_va))
            scores = clf.predict_proba(X_f_va)
            pr_auc = float(average_precision_score(y_f_va, scores))
            f1 = float(f1_score(y_f_va, (scores >= 0.5).astype(np.int64), zero_division=0))
            fold_pr_aucs.append(pr_auc)
            fold_f1s.append(f1)

        mean_pr_auc = float(np.mean(fold_pr_aucs))
        std_pr_auc = float(np.std(fold_pr_aucs))
        mean_f1 = float(np.mean(fold_f1s))
        std_f1 = float(np.std(fold_f1s))
        t_end = datetime.now(timezone.utc)

        if session is not None and experiment_id is not None:
            run_row = create_record(
                session,
                Run(
                    experiment_id=experiment_id,
                    model_name=model_name,
                    status="completed",
                    hyperparameters={
                        "is_final": False,
                        "trial_index": trial_idx,
                        "params": params,
                        "n_trials": n_trials,
                        "cv_folds": cv_folds,
                        "subsample_fraction": subsample_fraction,
                        "seed": seed,
                    },
                    progress=1.0,
                    started_at=t_start,
                    finished_at=t_end,
                ),
            )
            for f_i, (p_val, f1_val) in enumerate(zip(fold_pr_aucs, fold_f1s)):
                create_record(
                    session,
                    RunMetric(run_id=run_row.id, split=f"cv_fold_{f_i}", metric_name="pr_auc", value=p_val),
                )
                create_record(
                    session,
                    RunMetric(run_id=run_row.id, split=f"cv_fold_{f_i}", metric_name="f1", value=f1_val),
                )
            for metric_name, val in (
                ("pr_auc", mean_pr_auc),
                ("f1", mean_f1),
            ):
                create_record(
                    session,
                    RunMetric(run_id=run_row.id, split="cv_mean", metric_name=metric_name, value=val),
                )
            for metric_name, val in (
                ("pr_auc", std_pr_auc),
                ("f1", std_f1),
            ):
                create_record(
                    session,
                    RunMetric(run_id=run_row.id, split="cv_std", metric_name=metric_name, value=val),
                )

        trial_records.append(
            {
                "trial_index": trial_idx,
                "params": params,
                "fold_pr_aucs": fold_pr_aucs,
                "fold_f1s": fold_f1s,
                "mean_pr_auc": mean_pr_auc,
                "std_pr_auc": std_pr_auc,
                "mean_f1": mean_f1,
                "std_f1": std_f1,
            }
        )
        if (trial_idx + 1) % 5 == 0 or trial_idx == n_trials - 1:
            log_event(
                logger,
                "trial_progress",
                f"{model_name}: completed trial {trial_idx + 1}/{n_trials}",
                model_name=model_name,
                trial=trial_idx + 1,
                n_trials=n_trials,
                mean_pr_auc=mean_pr_auc,
                mean_f1=mean_f1,
            )
            sys.stdout.flush()

    ranked = sorted(
        trial_records,
        key=lambda r: (r["mean_pr_auc"], r["mean_f1"], -r["trial_index"]),
        reverse=True,
    )
    for rank_idx, rec in enumerate(ranked, start=1):
        rec["rank"] = rank_idx

    best = ranked[0]
    log_event(
        logger,
        "random_search_completed",
        f"Completed {n_trials}-trial random search for {model_name}",
        model_name=model_name,
        n_trials=n_trials,
        cv_folds=cv_folds,
        subsample_fraction=subsample_fraction,
        best_trial_index=best["trial_index"],
        best_mean_pr_auc=best["mean_pr_auc"],
        best_mean_f1=best["mean_f1"],
    )
    return {
        "best_trial": best,
        "trials": trial_records,
        "ranked_trials": ranked,
    }


def evaluate_and_refit_model(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    best_params: dict[str, Any],
    best_trial_index: int,
    best_trial_rank: int,
    n_trials: int,
    subsample_fraction: float,
    split_hash: str,
    pipeline_hash: str,
    exp_dir: Path,
    session=None,
    experiment_id: int | None = None,
) -> dict[str, Any]:
    """Refit winning model on full training split, choose val-only thresholds, evaluate test once."""
    t_start_dt = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    model = build_model(model_name, best_params)
    model.fit(X_train, y_train, eval_set=(X_val, y_val))
    train_seconds = float(round(time.perf_counter() - t0, 4))
    t_end_dt = datetime.now(timezone.utc)

    best_iteration = getattr(model, "best_iteration_", None)

    # Validation evaluation and threshold selection (NEVER touches test)
    scores_val = model.predict_proba(X_val)
    val_metrics = compute_classification_metrics(y_val, scores_val, threshold=0.5)
    op_01pct = threshold_for_fpr(y_val, scores_val, target_fpr=0.001)
    op_1pct = threshold_for_fpr(y_val, scores_val, target_fpr=0.01)

    # Inference latency on validation rows
    latency_ms_per_1k = measure_inference_latency_ms_per_1k(model, X_val, n_runs=5)

    # Single final test split evaluation
    scores_test = model.predict_proba(X_test)
    test_metrics = compute_classification_metrics(y_test, scores_test, threshold=0.5)
    det_01pct = detection_at_fpr(y_test, scores_test, op_01pct)
    det_1pct = detection_at_fpr(y_test, scores_test, op_1pct)

    # Save model artifact with SHA-256
    model_path = exp_dir / model_name / "model.joblib"
    model.save(model_path)
    model_size_bytes = model_path.stat().st_size
    model_size_mb = float(round(model_size_bytes / (1024 * 1024), 4))
    model_sha256 = sha256_file(model_path)

    if session is not None and experiment_id is not None:
        final_run = create_record(
            session,
            Run(
                experiment_id=experiment_id,
                model_name=model_name,
                status="completed",
                hyperparameters={
                    "is_final": True,
                    "best_trial_index": best_trial_index,
                    "best_trial_rank": best_trial_rank,
                    "params": best_params,
                    "best_iteration": best_iteration,
                    "n_trials": n_trials,
                    "subsample_fraction": subsample_fraction,
                    "split_hash": split_hash,
                    "pipeline_hash": pipeline_hash,
                },
                progress=1.0,
                started_at=t_start_dt,
                finished_at=t_end_dt,
            ),
        )
        create_record(
            session,
            Artifact(
                run_id=final_run.id,
                kind="model",
                path=str(model_path),
                size_bytes=model_size_bytes,
                sha256=model_sha256,
            ),
        )
        for split_name, m_dict in (("val", val_metrics), ("test", test_metrics)):
            for m_key in ("accuracy", "precision", "recall", "f1", "specificity", "fpr", "fnr", "roc_auc", "pr_auc"):
                if m_dict[m_key] is not None:
                    create_record(
                        session,
                        RunMetric(run_id=final_run.id, split=split_name, metric_name=m_key, value=float(m_dict[m_key])),
                    )
        for m_key, m_val in (
            ("train_seconds", train_seconds),
            ("inference_latency_ms_per_1k", latency_ms_per_1k),
            ("model_size_mb", model_size_mb),
        ):
            create_record(
                session,
                RunMetric(run_id=final_run.id, split="test", metric_name=m_key, value=float(m_val)),
            )
        if det_01pct["status"] == "ok" and det_01pct["detection_rate"] is not None:
            create_record(
                session,
                RunMetric(
                    run_id=final_run.id,
                    split="test",
                    metric_name="detection_at_0_1pct_fpr",
                    value=float(det_01pct["detection_rate"]),
                ),
            )
            create_record(
                session,
                RunMetric(
                    run_id=final_run.id,
                    split="test",
                    metric_name="test_fpr_at_0_1pct_target",
                    value=float(det_01pct["test_fpr"]),
                ),
            )
        if det_1pct["status"] == "ok" and det_1pct["detection_rate"] is not None:
            create_record(
                session,
                RunMetric(
                    run_id=final_run.id,
                    split="test",
                    metric_name="detection_at_1pct_fpr",
                    value=float(det_1pct["detection_rate"]),
                ),
            )
            create_record(
                session,
                RunMetric(
                    run_id=final_run.id,
                    split="test",
                    metric_name="test_fpr_at_1pct_target",
                    value=float(det_1pct["test_fpr"]),
                ),
            )

    result = {
        "model_name": model_name,
        "best_trial_index": best_trial_index,
        "best_trial_rank": best_trial_rank,
        "best_params": best_params,
        "best_iteration": best_iteration,
        "train_seconds": train_seconds,
        "inference_latency_ms_per_1k": latency_ms_per_1k,
        "model_size_bytes": model_size_bytes,
        "model_size_mb": model_size_mb,
        "model_sha256": model_sha256,
        "model_path": str(model_path),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "operating_point_0_1pct": {
            "val": op_01pct.to_dict(),
            "test": det_01pct,
        },
        "operating_point_1pct": {
            "val": op_1pct.to_dict(),
            "test": det_1pct,
        },
    }
    log_event(
        logger,
        "model_evaluated",
        f"Refitted and evaluated {model_name}",
        model_name=model_name,
        val_pr_auc=val_metrics["pr_auc"],
        val_f1=val_metrics["f1"],
        test_fpr=test_metrics["fpr"],
        det_at_0_1pct_fpr=det_01pct["detection_rate"],
        det_at_1pct_fpr=det_1pct["detection_rate"],
        train_seconds=train_seconds,
        latency_ms_per_1k=latency_ms_per_1k,
        model_size_mb=model_size_mb,
    )
    return result


def _prepare_dataset_splits(
    dataset_id: str,
    seed: int,
    dry_run_rows: int | None,
    artifacts_dir: Path,
) -> tuple[LoadedDataset, SplitIndex, FittedPipeline, dict[str, Any]]:
    split_cfg = SplitConfig(dataset_id=dataset_id, seed=seed)
    loaded = load_dataset(split_cfg.dataset_id)

    if dry_run_rows is not None and len(loaded.df) > dry_run_rows:
        y_strat = loaded.df["standard_category"].astype(str).to_numpy()
        # Keep only categories with enough samples or keep full representation via StratifiedShuffleSplit
        vc = loaded.df["standard_category"].astype(str).value_counts()
        # Ensure rare categories with >= 1 row remain representable if needed; drop only if <2 for StratifiedShuffleSplit
        eligible_mask = loaded.df["standard_category"].astype(str).isin(vc[vc >= 2].index)
        df_pool = loaded.df.loc[eligible_mask].reset_index(drop=True)
        splitter = StratifiedShuffleSplit(
            n_splits=1,
            train_size=min(dry_run_rows, len(df_pool)),
            random_state=seed,
        )
        sub_idx, _ = next(splitter.split(df_pool, df_pool["standard_category"].astype(str)))
        sub_df = df_pool.iloc[np.sort(sub_idx)].reset_index(drop=True)
        loaded = LoadedDataset(
            dataset_id=loaded.dataset_id,
            dataset_version=f"{loaded.dataset_version}_dry{dry_run_rows}",
            df=sub_df,
            feature_columns=loaded.feature_columns,
            numeric_columns=loaded.numeric_columns,
            categorical_columns=loaded.categorical_columns,
            cleaning_report=loaded.cleaning_report,
        )

    split_idx = build_split(loaded, split_cfg, artifacts_dir=artifacts_dir, save=True)
    prep_cfg = PreprocessingConfig(
        imputation_strategy="median",
        scaling_strategy="standard",
        drop_constant_features=True,
        imbalance_strategy="none",
        seed=seed,
    )

    X_train_df = loaded.df.iloc[split_idx.train_indices][loaded.feature_columns]
    y_train = loaded.df.iloc[split_idx.train_indices]["binary_label"].to_numpy(dtype=np.int64)
    X_val_df = loaded.df.iloc[split_idx.val_indices][loaded.feature_columns]
    y_val = loaded.df.iloc[split_idx.val_indices]["binary_label"].to_numpy(dtype=np.int64)
    X_test_df = loaded.df.iloc[split_idx.test_indices][loaded.feature_columns]
    y_test = loaded.df.iloc[split_idx.test_indices]["binary_label"].to_numpy(dtype=np.int64)

    pipeline = FittedPipeline(
        prep_cfg,
        numeric_columns=loaded.numeric_columns,
        categorical_columns=loaded.categorical_columns,
    )
    X_train_t, y_train_t = pipeline.fit_transform_train(X_train_df, y_train)
    X_val_t = pipeline.transform(X_val_df)
    X_test_t = pipeline.transform(X_test_df)
    pipeline_dir = pipeline.save(artifacts_dir=artifacts_dir)

    arrays = {
        "X_train": X_train_t,
        "y_train": y_train_t,
        "X_val": X_val_t,
        "y_val": y_val,
        "X_test": X_test_t,
        "y_test": y_test,
        "pipeline_dir": str(pipeline_dir),
    }
    return loaded, split_idx, pipeline, arrays


def run_closed_set_experiment(
    *,
    dataset_id: str = "cic2017",
    models: list[str] | None = None,
    seed: int = 42,
    n_trials: int = 30,
    cv_folds: int = 3,
    subsample_fraction: float = 0.10,
    dry_run_rows: int | None = None,
    artifacts_dir: Path | None = None,
    db_url: str | None = None,
    experiment_name: str | None = None,
) -> dict[str, Any]:
    """Run traditional closed-set search + refit + persistence on one unified split."""
    base_artifacts = artifacts_dir or (repo_root() / "artifacts")
    model_list = models or list(MODEL_REGISTRY.keys())
    runtime_meta = capture_run_metadata()

    loaded, split_idx, pipeline, arrays = _prepare_dataset_splits(
        dataset_id=dataset_id,
        seed=seed,
        dry_run_rows=dry_run_rows,
        artifacts_dir=base_artifacts,
    )

    split_cfg = split_idx.config
    prep_cfg = pipeline.config
    exp_run_cfg = RunConfig(
        experiment_name=experiment_name
        or (f"traditional_closed_set_{loaded.dataset_id}_dry{dry_run_rows}" if dry_run_rows else f"traditional_closed_set_{loaded.dataset_id}"),
        split=split_cfg,
        preprocessing=prep_cfg,
        model_name=",".join(model_list),
        hyperparameters={
            "models": model_list,
            "n_trials": n_trials,
            "cv_folds": cv_folds,
            "subsample_fraction": subsample_fraction,
            "dry_run_rows": dry_run_rows,
            "split_hash": split_idx.split_hash,
            "pipeline_hash": pipeline.pipeline_hash_,
        },
        search_budget=n_trials,
        seed=seed,
    )

    X_train, y_train = arrays["X_train"], arrays["y_train"]
    X_val, y_val = arrays["X_val"], arrays["y_val"]
    X_test, y_test = arrays["X_test"], arrays["y_test"]

    X_search, y_search, search_indices = stratified_subsample(
        X_train, y_train, fraction=subsample_fraction, seed=seed
    )

    engine = create_db_engine(db_url)
    init_db(engine)
    factory = get_session_factory(engine)
    exp_dir = base_artifacts / "models" / exp_run_cfg.config_hash[:16]

    started_at = datetime.now(timezone.utc)
    model_results: dict[str, Any] = {}

    with session_scope(factory) as session:
        exp_row = create_record(
            session,
            Experiment(
                name=exp_run_cfg.experiment_name,
                status="running",
                config={
                    "run_config": exp_run_cfg.model_dump(mode="json"),
                    "runtime_metadata": runtime_meta,
                },
                config_hash=exp_run_cfg.config_hash,
                dataset_id=loaded.dataset_id,
                dataset_version=loaded.dataset_version,
                seed=seed,
                started_at=started_at,
            ),
        )
        experiment_id = exp_row.id

        try:
            for m_name in model_list:
                log_event(
                    logger,
                    "model_stage_started",
                    f"Starting {n_trials}-trial search and full refit for {m_name}",
                    model_name=m_name,
                    experiment_id=experiment_id,
                    search_rows=len(y_search),
                    full_train_rows=len(y_train),
                )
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
                best_trial = search_res["best_trial"]
                eval_res = evaluate_and_refit_model(
                    m_name,
                    X_train,
                    y_train,
                    X_val,
                    y_val,
                    X_test,
                    y_test,
                    best_params=best_trial["params"],
                    best_trial_index=best_trial["trial_index"],
                    best_trial_rank=best_trial["rank"],
                    n_trials=n_trials,
                    subsample_fraction=subsample_fraction,
                    split_hash=split_idx.split_hash,
                    pipeline_hash=pipeline.pipeline_hash_,
                    exp_dir=exp_dir,
                    session=session,
                    experiment_id=experiment_id,
                )
                eval_res["search_summary"] = {
                    "n_trials": n_trials,
                    "cv_folds": cv_folds,
                    "subsample_fraction": subsample_fraction,
                    "search_rows": int(len(y_search)),
                    "best_cv_pr_auc_mean": best_trial["mean_pr_auc"],
                    "best_cv_pr_auc_std": best_trial["std_pr_auc"],
                    "best_cv_f1_mean": best_trial["mean_f1"],
                    "best_cv_f1_std": best_trial["std_f1"],
                    "trials": search_res["trials"],
                }
                model_results[m_name] = eval_res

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
        "experiment_id": experiment_id,
        "experiment_name": exp_run_cfg.experiment_name,
        "config_hash": exp_run_cfg.config_hash,
        "dataset_id": loaded.dataset_id,
        "dataset_version": loaded.dataset_version,
        "split_hash": split_idx.split_hash,
        "pipeline_hash": pipeline.pipeline_hash_,
        "seed": seed,
        "n_trials": n_trials,
        "cv_folds": cv_folds,
        "subsample_fraction": subsample_fraction,
        "dry_run_rows": dry_run_rows,
        "split_row_counts": {
            "train": int(len(y_train)),
            "train_search_subsample": int(len(y_search)),
            "val": int(len(y_val)),
            "test": int(len(y_test)),
        },
        "split_warnings": split_idx.warnings,
        "runtime_metadata": runtime_meta,
        "models": model_results,
    }
    report_path = base_artifacts / "experiments" / f"{exp_run_cfg.experiment_name}_{exp_run_cfg.config_hash[:12]}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["report_path"] = str(report_path)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 3A-2 traditional ML closed-set experiment.")
    parser.add_argument("--dataset", default="cic2017")
    parser.add_argument("--models", nargs="+", default=None, help="Subset of model names in registry order")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--subsample-fraction", type=float, default=0.10)
    parser.add_argument("--dry-run-rows", type=int, default=None)
    parser.add_argument("--experiment-name", default=None)
    args = parser.parse_args(argv)

    result = run_closed_set_experiment(
        dataset_id=args.dataset,
        models=args.models,
        seed=args.seed,
        n_trials=args.n_trials,
        cv_folds=args.cv_folds,
        subsample_fraction=args.subsample_fraction,
        dry_run_rows=args.dry_run_rows,
        experiment_name=args.experiment_name,
    )
    compact = {
        "experiment_id": result["experiment_id"],
        "config_hash": result["config_hash"],
        "split_hash": result["split_hash"],
        "pipeline_hash": result["pipeline_hash"],
        "report_path": result["report_path"],
        "models": {
            k: {
                "best_trial_index": v["best_trial_index"],
                "best_params": v["best_params"],
                "val_pr_auc": v["val_metrics"]["pr_auc"],
                "val_f1": v["val_metrics"]["f1"],
                "test_fpr": v["test_metrics"]["fpr"],
                "det_0_1pct_fpr": v["operating_point_0_1pct"]["test"]["detection_rate"],
                "det_1pct_fpr": v["operating_point_1pct"]["test"]["detection_rate"],
                "train_seconds": v["train_seconds"],
                "latency_ms_per_1k": v["inference_latency_ms_per_1k"],
                "model_size_mb": v["model_size_mb"],
            }
            for k, v in result["models"].items()
        },
    }
    print(json.dumps(compact, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

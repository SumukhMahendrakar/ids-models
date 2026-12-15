"""Dry-run CLI to verify loading, cleaning, splitting, and training-only preprocessing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Literal

import numpy as np

from app.core.logging import get_logger, log_event
from app.core.run_config import RunConfig, capture_run_metadata
from app.data.loader import load_dataset
from app.data.splits import SplitConfig, build_split
from app.preprocessing.config import PreprocessingConfig
from app.preprocessing.pipeline import FittedPipeline

logger = get_logger(__name__)


def run_dry_run(
    dataset_id: str,
    seed: int = 42,
    unsw_policy: Literal["official", "merged_stratified"] = "official",
    imbalance_strategy: Literal[
        "none",
        "class_weights",
        "random_oversample",
        "smote",
        "random_undersample",
    ] = "none",
    artifacts_dir: Path | None = None,
    max_rows_per_file: int | None = None,
) -> dict[str, Any]:
    """Execute Stage 3A-1 pipeline end-to-end without model training."""
    metadata = capture_run_metadata()
    split_cfg = SplitConfig(dataset_id=dataset_id, unsw_policy=unsw_policy, seed=seed)
    prep_cfg = PreprocessingConfig(imbalance_strategy=imbalance_strategy, seed=seed)
    run_cfg = RunConfig(
        experiment_name=f"dry_run_{split_cfg.dataset_id}_seed{seed}",
        split=split_cfg,
        preprocessing=prep_cfg,
        model_name="dry_run",
        seed=seed,
    )

    log_event(
        logger,
        "dry_run_started",
        f"Starting dry-run for {split_cfg.dataset_id} with seed={seed}",
        config_hash=run_cfg.config_hash,
        dataset_id=split_cfg.dataset_id,
        seed=seed,
        runtime=metadata,
    )

    loaded = load_dataset(
        split_cfg.dataset_id,
        unsw_policy=unsw_policy,
        max_rows_per_file=max_rows_per_file,
    )
    split_idx = build_split(loaded, split_cfg, artifacts_dir=artifacts_dir, save=True)

    X_train = loaded.df.iloc[split_idx.train_indices][loaded.feature_columns]
    y_train = loaded.df.iloc[split_idx.train_indices]["standard_category"].astype(str).to_numpy()
    X_val = loaded.df.iloc[split_idx.val_indices][loaded.feature_columns]
    X_test = loaded.df.iloc[split_idx.test_indices][loaded.feature_columns]

    pipeline = FittedPipeline(
        prep_cfg,
        numeric_columns=loaded.numeric_columns,
        categorical_columns=loaded.categorical_columns,
    )
    X_train_t, y_train_t = pipeline.fit_transform_train(X_train, y_train)
    X_val_t = pipeline.transform(X_val)
    X_test_t = pipeline.transform(X_test)
    pipeline_dir = pipeline.save(artifacts_dir=artifacts_dir)

    if np.isnan(X_train_t).any() or np.isnan(X_val_t).any() or np.isnan(X_test_t).any():
        raise AssertionError("Transformed feature matrices contain unexpected NaNs after imputation")

    dropped_const = sorted(set(pipeline.encoded_feature_names_) - set(pipeline.selected_feature_names_))
    summary = {
        "dataset_id": loaded.dataset_id,
        "dataset_version": loaded.dataset_version,
        "seed": seed,
        "config_hash": run_cfg.config_hash,
        "split_hash": split_idx.split_hash,
        "pipeline_hash": pipeline.pipeline_hash_,
        "pipeline_dir": str(pipeline_dir),
        "cleaning_report": loaded.cleaning_report.to_dict(),
        "per_split_row_counts": {
            "train": len(split_idx.train_indices),
            "val": len(split_idx.val_indices),
            "test": len(split_idx.test_indices),
        },
        "per_category_counts": split_idx.per_split_counts,
        "transformed_shapes": {
            "train": list(X_train_t.shape),
            "val": list(X_val_t.shape),
            "test": list(X_test_t.shape),
        },
        "selected_feature_count": len(pipeline.selected_feature_names_),
        "dropped_constant_columns": dropped_const,
        "warnings": split_idx.warnings,
        "runtime_metadata": metadata,
    }

    log_event(
        logger,
        "dry_run_completed",
        "Dry-run completed successfully",
        config_hash=run_cfg.config_hash,
        split_hash=split_idx.split_hash,
        pipeline_hash=pipeline.pipeline_hash_,
        per_split_row_counts=summary["per_split_row_counts"],
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 3A-1 dataset and pipeline dry-run.")
    parser.add_argument("--dataset", required=True, help="Dataset ID: cic2017 or unsw_nb15")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--unsw-policy",
        default="official",
        choices=["official", "merged_stratified"],
        help="UNSW-NB15 split policy",
    )
    parser.add_argument(
        "--imbalance-strategy",
        default="none",
        choices=["none", "class_weights", "random_oversample", "smote", "random_undersample"],
        help="Train-only imbalance strategy",
    )
    parser.add_argument(
        "--max-rows-per-file",
        type=int,
        default=None,
        help="Optional cap per CSV file for quick smoke tests",
    )
    args = parser.parse_args(argv)

    summary = run_dry_run(
        dataset_id=args.dataset,
        seed=args.seed,
        unsw_policy=args.unsw_policy,
        imbalance_strategy=args.imbalance_strategy,
        max_rows_per_file=args.max_rows_per_file,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

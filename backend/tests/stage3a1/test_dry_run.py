"""Smoke test for python -m app.data.dry_run CLI."""

from __future__ import annotations

from pathlib import Path

from app.data.dry_run import run_dry_run


def test_dry_run_unsw_produces_counts_and_hashes(tmp_path: Path) -> None:
    """Dry-run executes split + train-only pipeline without training and saves artifacts."""
    summary = run_dry_run(
        dataset_id="unsw_nb15",
        seed=42,
        unsw_policy="official",
        artifacts_dir=tmp_path,
        max_rows_per_file=500,
    )
    assert summary["dataset_id"] == "unsw_nb15"
    assert len(summary["config_hash"]) == 64
    assert len(summary["split_hash"]) == 64
    assert (tmp_path / "splits" / f"{summary['split_hash']}.json").is_file()
    assert (Path(summary["pipeline_dir"]) / "pipeline.joblib").is_file()
    assert summary["per_split_row_counts"]["train"] > 0
    assert summary["per_split_row_counts"]["val"] > 0
    assert summary["per_split_row_counts"]["test"] > 0

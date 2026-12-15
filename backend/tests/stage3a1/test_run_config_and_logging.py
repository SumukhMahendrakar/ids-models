"""Tests for RunConfig canonical hash stability, runtime metadata, and JSON logging."""

from __future__ import annotations

import json
import logging

from app.core.logging import get_logger, log_event
from app.core.run_config import RunConfig, capture_run_metadata
from app.data.splits import SplitConfig
from app.preprocessing.config import PreprocessingConfig


def test_config_hash_stable_across_key_order_and_float_formatting() -> None:
    """Dictionary key ordering and float formatting differences must not change config_hash."""
    cfg1 = RunConfig(
        experiment_name="exp",
        split=SplitConfig(dataset_id="cic2017", train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=42),
        preprocessing=PreprocessingConfig(seed=42),
        model_name="rf",
        hyperparameters={"b": 10, "a": {"z": 1.0, "x": 0.5000000000000}},
        search_budget=5,
        seed=42,
        software_versions={"python": "3.10.11", "numpy": "2.2.6"},
    )
    cfg2 = RunConfig(
        experiment_name="exp",
        split=SplitConfig(dataset_id="cic_ids2017", train_ratio=0.60, val_ratio=0.20, test_ratio=0.20, seed=42),
        preprocessing=PreprocessingConfig(seed=42),
        model_name="rf",
        hyperparameters={"a": {"x": 0.5, "z": 1.0}, "b": 10},
        search_budget=5,
        seed=42,
        software_versions={"numpy": "2.2.6", "python": "3.10.11"},
    )
    assert cfg1.config_hash == cfg2.config_hash

    cfg_diff = cfg1.model_copy(update={"seed": 7})
    assert cfg_diff.config_hash != cfg1.config_hash


def test_capture_run_metadata_fields() -> None:
    """Run metadata must include required versions, OS, CPU count, and RAM."""
    meta = capture_run_metadata()
    versions = meta["versions"]
    for key in ("python", "scikit_learn", "pandas", "numpy"):
        assert key in versions and versions[key] != "not-installed"
    assert meta["os"]
    assert isinstance(meta["cpu_count"], int) and meta["cpu_count"] >= 1
    assert isinstance(meta["ram_bytes"], int) and meta["ram_bytes"] > 0


def test_structured_json_logger_emits_valid_json(capsys) -> None:
    """Structured JSON logger emits valid single-line JSON with event and context fields."""
    logger = get_logger("test_json_logger")
    log_event(logger, "unit_test_event", "hello", level=logging.INFO, count=3)
    captured = capsys.readouterr()
    line = captured.out.strip().splitlines()[-1]
    parsed = json.loads(line)
    assert parsed["event"] == "unit_test_event"
    assert parsed["message"] == "hello"
    assert parsed["count"] == 3
    assert parsed["level"] == "INFO"

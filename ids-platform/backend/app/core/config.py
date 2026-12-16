"""Central configuration. All values can be overridden with IDS_* environment variables.

Everything lives inside the project folder, so a clone runs without any set-up:
    data/      uploaded CSV files (git-ignored: large)
    results/   experiment records, logs, summary.csv, trained models, fitted pipelines
    cache/     re-creatable speed-ups: Parquet copies, prepared matrices, tuning results, checkpoints (git-ignored)
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[3]          # .../ids-platform


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("IDS_DATA_DIR", PROJECT_DIR)))
    log_level: str = field(default_factory=lambda: os.getenv("IDS_LOG_LEVEL", "INFO"))
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            os.getenv("IDS_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
        )
    )
    max_upload_mb: int = field(default_factory=lambda: int(os.getenv("IDS_MAX_UPLOAD_MB", "4096")))
    n_jobs: int = field(default_factory=lambda: int(os.getenv("IDS_N_JOBS", "-1")))          # CPU threads per model
    max_workers: int = field(default_factory=lambda: int(os.getenv("IDS_MAX_WORKERS", "1")))   # concurrent experiments
    # read-only viewer: never writes results/, never trains; re-reads records another process writes (e.g. a second
    # server showing the site while the main one trains)
    read_only: bool = field(default_factory=lambda: os.getenv("IDS_READ_ONLY", "0") == "1")
    profile_chunk_rows: int = 200_000
    preview_max_rows: int = 100

    @property
    def datasets_dir(self) -> Path:
        return self.data_dir / "data"

    @property
    def results_dir(self) -> Path:
        return self.data_dir / "results"

    @property
    def models_dir(self) -> Path:
        return self.results_dir / "models"

    @property
    def pipelines_dir(self) -> Path:
        return self.results_dir / "pipelines"

    @property
    def artifacts_dir(self) -> Path:
        """Re-creatable caches (safe to delete)."""
        return self.data_dir / "cache"

    def ensure_dirs(self) -> None:
        for p in (self.datasets_dir, self.results_dir / "datasets", self.results_dir / "experiments", self.results_dir / "logs",
                  self.models_dir, self.pipelines_dir, self.artifacts_dir):
            p.mkdir(parents=True, exist_ok=True)

"""Central configuration. All values can be overridden with IDS_* environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("IDS_DATA_DIR", BASE_DIR)))
    database_url: str | None = field(default_factory=lambda: os.getenv("IDS_DATABASE_URL"))
    log_level: str = field(default_factory=lambda: os.getenv("IDS_LOG_LEVEL", "INFO"))
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            os.getenv("IDS_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
        )
    )
    max_upload_mb: int = field(default_factory=lambda: int(os.getenv("IDS_MAX_UPLOAD_MB", "4096")))
    n_jobs: int = field(default_factory=lambda: int(os.getenv("IDS_N_JOBS", "-1")))          # CPU threads per model
    max_workers: int = field(default_factory=lambda: int(os.getenv("IDS_MAX_WORKERS", "1")))   # concurrent experiments
    profile_chunk_rows: int = 200_000
    preview_max_rows: int = 100

    @property
    def datasets_dir(self) -> Path:
        return self.data_dir / "datasets"

    @property
    def artifacts_dir(self) -> Path:
        return self.data_dir / "artifacts"

    @property
    def db_url(self) -> str:
        # SQLite by default; any SQLAlchemy URL (e.g. PostgreSQL) works via IDS_DATABASE_URL.
        return self.database_url or f"sqlite:///{(self.data_dir / 'experiments' / 'ids_platform.db').as_posix()}"

    def ensure_dirs(self) -> None:
        for p in (self.datasets_dir, self.artifacts_dir, self.data_dir / "experiments"):
            p.mkdir(parents=True, exist_ok=True)

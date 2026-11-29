"""SQLAlchemy setup + ORM tables. SQLite now; swap IDS_DATABASE_URL for PostgreSQL later."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, Integer, String, Text, create_engine, event, inspect, text
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from app.core.config import Settings


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Dataset(Base):
    __tablename__ = "datasets"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(200), index=True)
    version: Mapped[int] = mapped_column(Integer, default=1)  # increments per distinct file content under same name
    source: Mapped[str] = mapped_column(String(300), default="")  # e.g. URL / provider, user-supplied
    description: Mapped[str] = mapped_column(Text, default="")
    original_filename: Mapped[str] = mapped_column(String(300))
    stored_path: Mapped[str] = mapped_column(String(600))
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    size_bytes: Mapped[int] = mapped_column(Integer)
    n_rows: Mapped[int] = mapped_column(Integer, default=0)
    n_cols: Mapped[int] = mapped_column(Integer, default=0)
    label_column: Mapped[str | None] = mapped_column(String(200), nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="profiled")  # profiled | failed
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    profile_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    def profile(self) -> dict:
        return json.loads(self.profile_json or "{}")


class Experiment(Base):
    """Phase 1 creates the table only; the Experiment Manager (Phase 3+) populates it."""
    __tablename__ = "experiments"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    name: Mapped[str] = mapped_column(String(200))
    experiment_type: Mapped[str] = mapped_column(String(40))  # closed_set | loaco | cross_dataset | hybrid | ablation
    status: Mapped[str] = mapped_column(String(20), default="queued")
    dataset_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    model_name: Mapped[str | None] = mapped_column(String(80), nullable=True)
    seed: Mapped[int | None] = mapped_column(Integer, nullable=True)
    config_json: Mapped[str] = mapped_column(Text, default="{}")
    metrics_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)
    # --- added in Phase 3 (see _MIGRATIONS below for upgrading databases created earlier)
    family: Mapped[str | None] = mapped_column(String(30), nullable=True)      # traditional | deep | anomaly | hybrid
    stage: Mapped[str | None] = mapped_column(String(60), nullable=True)       # human-readable current step
    progress: Mapped[float] = mapped_column(Float, default=0.0)                # 0..1
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    artifact_path: Mapped[str | None] = mapped_column(String(600), nullable=True)
    duration_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    parent_id: Mapped[str | None] = mapped_column(String(36), nullable=True)   # set when reproduced from another run
    meta_json: Mapped[str] = mapped_column(Text, default="{}")                 # hardware/software/timing/tuning details


def make_session_factory(settings: Settings) -> sessionmaker[Session]:
    settings.ensure_dirs()
    kwargs = {"connect_args": {"check_same_thread": False}} if settings.db_url.startswith("sqlite") else {}
    engine = create_engine(settings.db_url, **kwargs)
    if settings.db_url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _pragma(dbapi_conn, _):  # WAL = safer concurrent reads while long experiments write
            dbapi_conn.execute("PRAGMA journal_mode=WAL")
    Base.metadata.create_all(engine)
    _migrate(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)


# create_all() never alters existing tables, so a database created by Phase 1/2 needs the new columns added.
_MIGRATIONS = {"experiments": {"family": "VARCHAR(30)", "stage": "VARCHAR(60)", "progress": "FLOAT DEFAULT 0",
                               "error": "TEXT", "artifact_path": "VARCHAR(600)", "duration_s": "FLOAT",
                               "parent_id": "VARCHAR(36)", "meta_json": "TEXT DEFAULT '{}'"}}


def _migrate(engine) -> None:
    insp = inspect(engine)
    with engine.begin() as conn:
        for table, cols in _MIGRATIONS.items():
            have = {c["name"] for c in insp.get_columns(table)}
            for name, ddl in cols.items():
                if name not in have:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}"))

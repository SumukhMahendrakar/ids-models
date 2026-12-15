"""CRUD tests for all 4 SQLAlchemy tables and Alembic migration via env var."""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import inspect

from app.data.manifest import repo_root
from app.db.models import Artifact, Experiment, Run, RunMetric
from app.db.repository import (
    create_record,
    delete_record,
    get_record,
    init_db,
    list_records,
    update_record,
)
from app.db.session import create_db_engine, get_session_factory, session_scope


def test_crud_all_four_tables(tmp_path: Path) -> None:
    """Test create, read, update, and delete on experiments, runs, run_metrics, and artifacts."""
    db_url = f"sqlite:///{(tmp_path / 'test_crud.db').as_posix()}"
    engine = create_db_engine(db_url)
    init_db(engine)
    factory = get_session_factory(engine)

    with session_scope(factory) as session:
        # 1. Experiment CRUD
        exp = create_record(
            session,
            Experiment(
                name="stage3a1-exp",
                status="pending",
                config={"seed": 42},
                config_hash="a" * 64,
                dataset_id="cic2017",
                dataset_version="v1",
                seed=42,
            ),
        )
        assert exp.id is not None
        assert get_record(session, Experiment, exp.id).name == "stage3a1-exp"
        update_record(session, exp, status="running")
        assert get_record(session, Experiment, exp.id).status == "running"

        # 2. Run CRUD
        run = create_record(
            session,
            Run(
                experiment_id=exp.id,
                model_name="rf",
                status="pending",
                hyperparameters={"n_estimators": 100},
                progress=0.0,
            ),
        )
        assert get_record(session, Run, run.id).model_name == "rf"
        update_record(session, run, status="completed", progress=1.0)
        assert get_record(session, Run, run.id).progress == 1.0

        # 3. RunMetric CRUD
        metric = create_record(
            session,
            RunMetric(run_id=run.id, split="val", metric_name="macro_f1", value=0.91),
        )
        assert get_record(session, RunMetric, metric.id).value == 0.91
        update_record(session, metric, value=0.93)
        assert get_record(session, RunMetric, metric.id).value == 0.93

        # 4. Artifact CRUD
        art = create_record(
            session,
            Artifact(
                run_id=run.id,
                kind="pipeline",
                path="artifacts/pipelines/abc/pipeline.joblib",
                size_bytes=1024,
                sha256="b" * 64,
            ),
        )
        assert get_record(session, Artifact, art.id).kind == "pipeline"
        update_record(session, art, size_bytes=2048)
        assert get_record(session, Artifact, art.id).size_bytes == 2048

        # Delete in child->parent order
        delete_record(session, art)
        assert get_record(session, Artifact, art.id) is None

        delete_record(session, metric)
        assert get_record(session, RunMetric, metric.id) is None

        delete_record(session, run)
        assert get_record(session, Run, run.id) is None

        delete_record(session, exp)
        assert get_record(session, Experiment, exp.id) is None
        assert list_records(session, Experiment) == []


def test_alembic_migration_uses_env_var(tmp_path: Path, monkeypatch) -> None:
    """Switching DB target via DATABASE_URL runs Alembic migrations cleanly."""
    db_file = tmp_path / "alembic_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)

    backend_dir = repo_root() / "backend"
    cfg = Config(str(backend_dir / "alembic.ini"))
    cfg.set_main_option("script_location", str(backend_dir / "migrations"))
    command.upgrade(cfg, "head")

    engine = create_db_engine(db_url)
    tables = set(inspect(engine).get_table_names())
    assert {"experiments", "runs", "run_metrics", "artifacts", "alembic_version"}.issubset(tables)

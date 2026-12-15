"""Database engine and session configuration (SQLite default, PostgreSQL-ready via DATABASE_URL)."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from app.data.manifest import repo_root


def get_database_url(db_url: str | None = None) -> str:
    """Resolve database URL from argument or DATABASE_URL / IDS_DATABASE_URL env vars."""
    if db_url:
        return db_url
    env_url = os.environ.get("IDS_DATABASE_URL") or os.environ.get("DATABASE_URL")
    if env_url:
        return env_url
    default_db = (repo_root() / "artifacts" / "ids_platform.db").resolve()
    default_db.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{default_db.as_posix()}"


def create_db_engine(db_url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine configured for SQLite or PostgreSQL."""
    url = get_database_url(db_url)
    kwargs: dict = {"future": True, "pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    engine = create_engine(url, **kwargs)

    if url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _enable_sqlite_fk(dbapi_conn, _conn_record) -> None:
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def get_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Return a configured SQLAlchemy sessionmaker."""
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


@contextmanager
def session_scope(factory: sessionmaker[Session]) -> Iterator[Session]:
    """Context manager yielding a transactional database session."""
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()

"""CRUD repository helpers and schema initialization for SQLAlchemy models."""

from __future__ import annotations

from typing import Any, TypeVar

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from app.db.models import Artifact, Base, Experiment, Run, RunMetric

TModel = TypeVar("TModel", Experiment, Run, RunMetric, Artifact)


def init_db(engine: Engine) -> None:
    """Create all tables on the configured SQLAlchemy engine."""
    Base.metadata.create_all(bind=engine)


def create_record(session: Session, instance: TModel) -> TModel:
    """Persist a new ORM record and flush to populate its primary key."""
    session.add(instance)
    session.flush()
    session.refresh(instance)
    return instance


def get_record(session: Session, model_cls: type[TModel], record_id: int) -> TModel | None:
    """Fetch a single ORM record by primary key."""
    return session.get(model_cls, record_id)


def list_records(session: Session, model_cls: type[TModel]) -> list[TModel]:
    """Return all records for a model ordered by primary key."""
    return list(session.scalars(select(model_cls).order_by(model_cls.id)).all())


def update_record(session: Session, instance: TModel, **fields: Any) -> TModel:
    """Update fields on an existing ORM record and flush."""
    for key, value in fields.items():
        if not hasattr(instance, key):
            raise AttributeError(f"{type(instance).__name__} has no field {key!r}")
        setattr(instance, key, value)
    session.flush()
    session.refresh(instance)
    return instance


def delete_record(session: Session, instance: TModel) -> None:
    """Delete an ORM record and flush."""
    session.delete(instance)
    session.flush()

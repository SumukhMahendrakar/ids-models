from __future__ import annotations

from fastapi import HTTPException, Request

from app.core.config import Settings
from app.core.store import Dataset, Store


def get_store(request: Request) -> Store:
    return request.app.state.store


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def dataset_or_404(store: Store, dataset_id: int) -> Dataset:
    d = store.dataset(dataset_id)
    if d is None:
        raise HTTPException(404, f"Dataset {dataset_id} not found")
    return d

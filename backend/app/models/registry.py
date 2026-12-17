"""Detector registry and search-space specification loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.data.manifest import repo_root
from app.data.yaml_utils import load_yaml_file
from app.models.traditional.base import BaseDetector
from app.models.traditional.lightgbm_model import LightGBMDetector
from app.models.traditional.logistic_regression import LogisticRegressionDetector
from app.models.traditional.random_forest import RandomForestDetector
from app.models.traditional.xgboost_model import XGBoostDetector

MODEL_REGISTRY: dict[str, type[BaseDetector]] = {
    "logistic_regression": LogisticRegressionDetector,
    "random_forest": RandomForestDetector,
    "xgboost": XGBoostDetector,
    "lightgbm": LightGBMDetector,
}


def search_spaces_path(root: Path | None = None) -> Path:
    """Return path to backend/app/models/traditional/search_spaces.yaml."""
    base = root or repo_root()
    return base / "backend" / "app" / "models" / "traditional" / "search_spaces.yaml"


def load_search_spaces(root: Path | None = None) -> dict[str, Any]:
    """Load default configs, search ranges, and budget from search_spaces.yaml."""
    return load_yaml_file(search_spaces_path(root))


def get_model_class(name: str) -> type[BaseDetector]:
    """Resolve a registered detector class by canonical model name."""
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model {name!r}; registered models: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name]


def build_model(name: str, params: dict[str, Any] | None = None) -> BaseDetector:
    """Instantiate a registered detector with default or overridden hyperparameters."""
    cls = get_model_class(name)
    spec = load_search_spaces()["models"].get(name, {})
    merged = dict(spec.get("default", {}))
    if params:
        merged.update(params)
    return cls(**merged)

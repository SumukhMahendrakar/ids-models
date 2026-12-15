"""Configuration schema for the Stage 3A-1 preprocessing pipeline."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PreprocessingConfig(BaseModel):
    """Deterministic preprocessing configuration fitted on training split only."""

    model_config = ConfigDict(extra="forbid")

    imputation_strategy: Literal["median", "mean"] = "median"
    scaling_strategy: Literal["standard", "robust", "minmax", "none"] = "standard"
    categorical_encoding: Literal["ordinal", "onehot"] = "ordinal"
    drop_constant_features: bool = True
    variance_threshold: float = Field(default=0.0, ge=0.0)
    feature_selection: Literal["none", "mutual_info", "f_classif"] = "none"
    max_features: int | None = Field(default=None, ge=1)
    imbalance_strategy: Literal[
        "none",
        "class_weights",
        "random_oversample",
        "smote",
        "random_undersample",
    ] = "none"
    seed: int = 42

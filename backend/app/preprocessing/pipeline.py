"""Training-only preprocessing pipeline with persistence and imbalance handling."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from app.core.logging import get_logger, log_event
from app.core.run_config import canonical_json_dumps
from app.data.manifest import repo_root, sha256_file
from app.preprocessing.config import PreprocessingConfig

logger = get_logger(__name__)


def _build_scaler(strategy: str):
    if strategy == "standard":
        return StandardScaler()
    if strategy == "robust":
        return RobustScaler()
    if strategy == "minmax":
        return MinMaxScaler()
    if strategy == "none":
        return None
    raise ValueError(f"Unsupported scaling_strategy: {strategy!r}")


def _build_encoder(strategy: str):
    if strategy == "ordinal":
        return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)
    if strategy == "onehot":
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    raise ValueError(f"Unsupported categorical_encoding: {strategy!r}")


class FittedPipeline:
    """Preprocessing pipeline fitted strictly on the training split.

    Supports transform(X) for validation/test without ever refitting or resampling,
    plus training-only imbalance handling and disk persistence under
    artifacts/pipelines/<pipeline_hash>/.
    """

    def __init__(
        self,
        config: PreprocessingConfig,
        numeric_columns: list[str],
        categorical_columns: list[str],
    ) -> None:
        self.config = config
        self.numeric_columns = list(numeric_columns)
        self.categorical_columns = list(categorical_columns)
        self.input_columns = self.numeric_columns + self.categorical_columns

        self.column_transformer: ColumnTransformer | None = None
        self.encoded_feature_names_: list[str] = []
        self.variance_selector_: VarianceThreshold | None = None
        self.scaler_: Any = None
        self.feature_selector_: SelectKBest | None = None
        self.selected_feature_names_: list[str] = []
        self.class_weights_: dict[Any, float] | None = None
        self.imbalance_applied_: str = config.imbalance_strategy
        self.is_fitted_: bool = False
        self.pipeline_hash_: str = ""

    def fit(self, X_train: pd.DataFrame, y_train: np.ndarray | pd.Series) -> "FittedPipeline":
        """Fit imputation, encoding, constant removal, scaling, and feature selection on train only."""
        y_arr = np.asarray(y_train)
        transformers = []
        if self.numeric_columns:
            transformers.append(
                ("num", SimpleImputer(strategy=self.config.imputation_strategy), self.numeric_columns)
            )
        if self.categorical_columns:
            from sklearn.pipeline import Pipeline as SkPipeline

            cat_pipe = SkPipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", _build_encoder(self.config.categorical_encoding)),
                ]
            )
            transformers.append(("cat", cat_pipe, self.categorical_columns))

        self.column_transformer = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            sparse_threshold=0.0,
        )
        X_mat = self.column_transformer.fit_transform(X_train[self.input_columns])
        raw_names = list(self.column_transformer.get_feature_names_out())
        self.encoded_feature_names_ = [n.split("__", 1)[-1] for n in raw_names]
        cur_names = list(self.encoded_feature_names_)

        if self.config.drop_constant_features:
            self.variance_selector_ = VarianceThreshold(threshold=self.config.variance_threshold)
            X_mat = self.variance_selector_.fit_transform(X_mat)
            mask = self.variance_selector_.get_support()
            cur_names = [name for name, keep in zip(cur_names, mask) if keep]
        else:
            self.variance_selector_ = None

        self.scaler_ = _build_scaler(self.config.scaling_strategy)
        if self.scaler_ is not None:
            X_mat = self.scaler_.fit_transform(X_mat)

        if self.config.feature_selection != "none":
            k = min(self.config.max_features or X_mat.shape[1], X_mat.shape[1])
            if self.config.feature_selection == "mutual_info":
                score_fn = lambda X, y: mutual_info_classif(X, y, random_state=self.config.seed)
            else:
                score_fn = f_classif
            self.feature_selector_ = SelectKBest(score_func=score_fn, k=k)
            X_mat = self.feature_selector_.fit_transform(X_mat, y_arr)
            mask = self.feature_selector_.get_support()
            cur_names = [name for name, keep in zip(cur_names, mask) if keep]
        else:
            self.feature_selector_ = None

        self.selected_feature_names_ = cur_names

        if self.config.imbalance_strategy == "class_weights":
            classes = np.unique(y_arr)
            weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_arr)
            self.class_weights_ = {
                (cls.item() if hasattr(cls, "item") else cls): float(w)
                for cls, w in zip(classes, weights)
            }
        else:
            self.class_weights_ = None

        self.is_fitted_ = True
        self.pipeline_hash_ = self._compute_pipeline_hash()
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform validation, test, or inference features without ever refitting."""
        if not self.is_fitted_ or self.column_transformer is None:
            raise RuntimeError("FittedPipeline must be fitted before calling transform().")
        X_mat = self.column_transformer.transform(X[self.input_columns])
        if self.variance_selector_ is not None:
            X_mat = self.variance_selector_.transform(X_mat)
        if self.scaler_ is not None:
            X_mat = self.scaler_.transform(X_mat)
        if self.feature_selector_ is not None:
            X_mat = self.feature_selector_.transform(X_mat)
        return np.asarray(X_mat, dtype=np.float32)

    def fit_transform_train(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray | pd.Series,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit pipeline on train split, transform it, and apply train-only imbalance handling."""
        y_arr = np.asarray(y_train)
        self.fit(X_train, y_arr)
        X_trans = self.transform(X_train)
        return self.apply_imbalance_train(X_trans, y_arr)

    def apply_imbalance_train(
        self,
        X_train_transformed: np.ndarray,
        y_train: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply configured imbalance handling to the transformed training split only."""
        strat = self.config.imbalance_strategy
        if strat in ("none", "class_weights"):
            return X_train_transformed, y_train

        if strat == "random_oversample":
            sampler = RandomOverSampler(random_state=self.config.seed)
            return sampler.fit_resample(X_train_transformed, y_train)

        if strat == "random_undersample":
            sampler = RandomUnderSampler(random_state=self.config.seed)
            return sampler.fit_resample(X_train_transformed, y_train)

        if strat == "smote":
            _, counts = np.unique(y_train, return_counts=True)
            min_count = int(counts.min())
            if min_count < 2:
                log_event(
                    logger,
                    "smote_fallback_warning",
                    "Smallest training class has < 2 samples; falling back to RandomOverSampler.",
                    level=logging.WARNING,
                    min_class_count=min_count,
                )
                sampler = RandomOverSampler(random_state=self.config.seed)
                self.imbalance_applied_ = "random_oversample_fallback"
                return sampler.fit_resample(X_train_transformed, y_train)
            k_neighbors = min(5, min_count - 1)
            sampler = SMOTE(random_state=self.config.seed, k_neighbors=k_neighbors)
            return sampler.fit_resample(X_train_transformed, y_train)

        raise ValueError(f"Unsupported imbalance_strategy: {strat!r}")

    def _compute_pipeline_hash(self) -> str:
        payload = {
            "config": self.config.model_dump(mode="json"),
            "input_columns": self.input_columns,
            "selected_feature_names": self.selected_feature_names_,
        }
        return hashlib.sha256(canonical_json_dumps(payload).encode("utf-8")).hexdigest()[:16]

    def save(self, artifacts_dir: Path | None = None) -> Path:
        """Persist FittedPipeline under artifacts/pipelines/<pipeline_hash>/."""
        if not self.is_fitted_:
            raise RuntimeError("Cannot save an unfitted FittedPipeline.")
        base = artifacts_dir or (repo_root() / "artifacts")
        out_dir = base / "pipelines" / self.pipeline_hash_
        out_dir.mkdir(parents=True, exist_ok=True)
        model_path = out_dir / "pipeline.joblib"
        joblib.dump(self, model_path)

        meta = {
            "pipeline_hash": self.pipeline_hash_,
            "config": self.config.model_dump(mode="json"),
            "input_columns": self.input_columns,
            "selected_feature_names": self.selected_feature_names_,
            "dropped_constant_columns": sorted(
                set(self.encoded_feature_names_) - set(self.selected_feature_names_)
            ),
            "imbalance_applied": self.imbalance_applied_,
            "class_weights": self.class_weights_,
            "artifact_sha256": sha256_file(model_path),
            "artifact_size_bytes": model_path.stat().st_size,
        }
        (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        log_event(
            logger,
            "pipeline_saved",
            f"Saved FittedPipeline to {out_dir}",
            pipeline_hash=self.pipeline_hash_,
            selected_features=len(self.selected_feature_names_),
            imbalance_strategy=self.imbalance_applied_,
        )
        return out_dir

    @classmethod
    def load(cls, pipeline_dir: Path) -> "FittedPipeline":
        """Load a persisted FittedPipeline from artifacts/pipelines/<pipeline_hash>/."""
        model_path = pipeline_dir / "pipeline.joblib"
        meta_path = pipeline_dir / "metadata.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            actual_hash = sha256_file(model_path)
            if actual_hash != meta["artifact_sha256"]:
                raise ValueError(f"Pipeline artifact hash mismatch in {pipeline_dir}")
        loaded = joblib.load(model_path)
        if not isinstance(loaded, cls):
            raise TypeError(f"Expected FittedPipeline, got {type(loaded)}")
        return loaded

"""Abstract base class for traditional ML intrusion detectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import joblib
import numpy as np


class BaseDetector(ABC):
    """Unified interface for Stage 3A-2 binary intrusion detectors."""

    model_name: str = "base"

    @abstractmethod
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        eval_set: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> "BaseDetector":
        """Fit detector on training features and binary labels."""

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return 1D float64 array of P(malicious) in [0, 1]."""

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Return binary predictions (1=malicious, 0=normal) at a fixed threshold."""
        probs = self.predict_proba(X)
        return (probs >= threshold).astype(np.int64)

    @abstractmethod
    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return detector hyperparameters."""

    @abstractmethod
    def set_params(self, **params: Any) -> "BaseDetector":
        """Set detector hyperparameters and return self."""

    def save(self, path: Path) -> Path:
        """Persist detector to disk and return the saved file path."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)
        return target

    @classmethod
    def load(cls, path: Path) -> "BaseDetector":
        """Load detector from disk."""
        loaded = joblib.load(Path(path))
        if not isinstance(loaded, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(loaded).__name__}")
        return loaded

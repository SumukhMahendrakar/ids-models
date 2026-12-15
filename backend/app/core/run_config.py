"""Reproducible RunConfig, canonical config hashing, and runtime metadata capture."""

from __future__ import annotations

import ctypes
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.data.splits import SplitConfig
from app.preprocessing.config import PreprocessingConfig


def _pkg_version(dist_name: str) -> str:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def capture_software_versions() -> dict[str, str]:
    """Capture exact Python and core ML library versions."""
    return {
        "python": platform.python_version(),
        "scikit_learn": _pkg_version("scikit-learn"),
        "pandas": _pkg_version("pandas"),
        "numpy": _pkg_version("numpy"),
        "pydantic": _pkg_version("pydantic"),
        "sqlalchemy": _pkg_version("sqlalchemy"),
        "imbalanced_learn": _pkg_version("imbalanced-learn"),
    }


def _total_ram_bytes() -> int | None:
    if sys.platform.startswith("win"):
        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return int(stat.ullTotalPhys)
        return None
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            return int(pages * page_size)
        except (ValueError, OSError):
            return None
    return None


def capture_run_metadata() -> dict[str, Any]:
    """Capture environment hardware and software metadata at run start."""
    ram_bytes = _total_ram_bytes()
    return {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "versions": capture_software_versions(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "ram_bytes": ram_bytes,
        "ram_gb": round(ram_bytes / (1024**3), 2) if ram_bytes is not None else None,
    }


def canonicalize_value(value: Any) -> Any:
    """Recursively sort dict keys and normalize floats for canonical JSON hashing."""
    if isinstance(value, dict):
        return {
            str(k): canonicalize_value(v)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, (list, tuple)):
        return [canonicalize_value(v) for v in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        # Format floats consistently so equivalent numeric representations hash identically.
        return float(f"{value:.12g}")
    return value


def canonical_json_dumps(data: Any) -> str:
    """Serialize data to canonical JSON with sorted keys and fixed number formatting."""
    return json.dumps(
        canonicalize_value(data),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )


class RunConfig(BaseModel):
    """Complete experiment/run configuration with deterministic canonical SHA-256 hash."""

    model_config = ConfigDict(extra="forbid")

    experiment_name: str = "stage3a1-experiment"
    split: SplitConfig
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    model_name: str = "dry_run"
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    search_budget: int = Field(default=0, ge=0)
    seed: int = 42
    software_versions: dict[str, str] = Field(default_factory=capture_software_versions)

    @property
    def config_hash(self) -> str:
        """Compute canonical SHA-256 over the full RunConfig."""
        return hashlib.sha256(
            canonical_json_dumps(self.model_dump(mode="json")).encode("utf-8")
        ).hexdigest()

    def to_canonical_json(self) -> str:
        """Return canonical JSON representation of this RunConfig."""
        return canonical_json_dumps(self.model_dump(mode="json"))

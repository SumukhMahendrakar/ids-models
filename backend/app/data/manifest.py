"""Manifest loading and raw-file SHA-256 verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def repo_root() -> Path:
    """Return the repository root path."""
    return Path(__file__).resolve().parents[3]


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(manifest_path: Path | None = None) -> dict[str, Any]:
    """Load datasets/manifest_raw.json."""
    root = repo_root()
    target = manifest_path or (root / "datasets" / "manifest_raw.json")
    return json.loads(target.read_text(encoding="utf-8"))


def verify_manifest(manifest_path: Path | None = None, root: Path | None = None) -> list[dict[str, Any]]:
    """Verify every file in the manifest exists and matches size and SHA-256."""
    base = root or repo_root()
    manifest = load_manifest(manifest_path or (base / "datasets" / "manifest_raw.json"))
    verified: list[dict[str, Any]] = []
    for entry in manifest["files"]:
        fpath = base / entry["path"]
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing raw manifest file: {fpath}")
        actual_size = fpath.stat().st_size
        if actual_size != entry["size_bytes"]:
            raise ValueError(
                f"Size mismatch for {entry['path']}: expected {entry['size_bytes']}, got {actual_size}"
            )
        actual_hash = sha256_file(fpath)
        if actual_hash != entry["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch for {entry['path']}: expected {entry['sha256']}, got {actual_hash}"
            )
        verified.append(entry)
    return verified

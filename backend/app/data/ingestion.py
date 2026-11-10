"""Safe, streaming file ingestion: never loads a whole upload into memory."""
from __future__ import annotations

import hashlib
import re
import shutil
import tempfile
from pathlib import Path
from typing import BinaryIO

ALLOWED_SUFFIXES = (".csv", ".csv.gz")


class IngestionError(ValueError):
    """Raised for client-correctable upload problems (bad type, too large, empty)."""


def sanitize_filename(name: str) -> str:
    base = Path(name or "upload").name  # drop any directory components (path traversal)
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._") or "upload"
    return base


def check_suffix(filename: str) -> None:
    if not filename.lower().endswith(ALLOWED_SUFFIXES):
        raise IngestionError(f"Unsupported file type '{filename}'. Phase 1 accepts: {', '.join(ALLOWED_SUFFIXES)}")


def save_stream(stream: BinaryIO, filename: str, dest_dir: Path, max_bytes: int) -> tuple[Path, str, int]:
    """Stream `stream` to dest_dir, returning (final_path, sha256, size). Content-addressed by hash prefix."""
    check_suffix(filename)
    dest_dir.mkdir(parents=True, exist_ok=True)
    h, size = hashlib.sha256(), 0
    with tempfile.NamedTemporaryFile(dir=dest_dir, delete=False, suffix=".part") as tmp:
        tmp_path = Path(tmp.name)
        try:
            while chunk := stream.read(1024 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    raise IngestionError(f"File exceeds the {max_bytes // (1024 * 1024)} MB upload limit")
                h.update(chunk)
                tmp.write(chunk)
        except Exception:
            tmp.close()
            tmp_path.unlink(missing_ok=True)
            raise
    if size == 0:
        tmp_path.unlink(missing_ok=True)
        raise IngestionError("Uploaded file is empty")
    digest = h.hexdigest()
    final = dest_dir / f"{digest[:12]}_{sanitize_filename(filename)}"
    if final.exists():
        tmp_path.unlink(missing_ok=True)
    else:
        shutil.move(str(tmp_path), final)
    return final, digest, size


def load_frame(path: Path, n_total: int, max_rows: int | None = None, seed: int = 42,
               keep_labels: set[str] | None = None, label_col: str | None = None,
               downcast: bool = True, chunk_rows: int = 200_000):
    """Load a stored dataset, optionally as an approximate class-aware sample.

    With `max_rows`, each chunk is randomly sampled at max_rows/n_total, EXCEPT rows whose raw label is in
    `keep_labels` (rare classes), which are always kept so a small sample does not erase minority attacks.
    The sample therefore does NOT preserve the population class prior; callers record that in reports.
    """
    import numpy as np
    import pandas as pd

    frac = 1.0 if not max_rows or max_rows >= n_total else max_rows / n_total
    parts = []
    for i, chunk in enumerate(pd.read_csv(path, chunksize=chunk_rows, low_memory=False, encoding_errors="replace")):
        chunk.columns = [str(c).strip() for c in chunk.columns]
        if frac < 1.0:
            take = chunk.sample(frac=frac, random_state=seed + i)
            if keep_labels and label_col and label_col in chunk:
                rare = chunk[chunk[label_col].astype("string").str.strip().isin(keep_labels)]
                take = pd.concat([take, rare[~rare.index.isin(take.index)]]).sort_index()
            chunk = take
        if downcast:
            for c in chunk.select_dtypes(include="float64").columns:
                chunk[c] = chunk[c].astype(np.float32)
        parts.append(chunk)
    return pd.concat(parts, ignore_index=True)

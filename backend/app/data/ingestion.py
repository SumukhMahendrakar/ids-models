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

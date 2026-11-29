"""Fast, memory-aware access to big CSVs (CIC-IDS2017 is ~2-2.8M rows x 79 columns, ~1 GB of text).

The CSV is parsed ONCE into a Parquet file (columnar, compressed, ~10x faster to reload). Every later experiment reads
the Parquet copy. Numeric columns are stored as float64 so exact-duplicate detection stays exact; they are narrowed to
float32 inside `prepare_experiment` only after duplicates are removed.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from app.core.config import Settings
from app.core.database import Dataset
from app.data.preprocessing import class_aware_sample

log = logging.getLogger(__name__)


def parquet_path(settings: Settings, d: Dataset) -> Path:
    return settings.artifacts_dir / "cache" / f"ds{d.id}_{d.sha256[:10]}.parquet"


def _normalise(chunk: pd.DataFrame, kinds: dict[str, str]) -> pd.DataFrame:
    chunk.columns = [str(c).strip() for c in chunk.columns]
    out = {}
    for c, kind in kinds.items():
        col = chunk[c]
        out[c] = pd.to_numeric(col, errors="coerce").astype("float64") if kind == "num" else col.astype("string")
    return pd.DataFrame(out)


def ensure_parquet(csv_path: Path, out: Path, chunk_rows: int = 200_000, progress=None) -> Path:
    """Convert the CSV to Parquet chunk by chunk (constant memory). Idempotent; written atomically."""
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".parquet.part")
    writer, kinds, rows = None, {}, 0
    try:
        for i, chunk in enumerate(pd.read_csv(csv_path, chunksize=chunk_rows, low_memory=False, encoding_errors="replace")):
            if writer is None:
                chunk.columns = [str(c).strip() for c in chunk.columns]
                kinds = {c: "num" if pd.api.types.is_numeric_dtype(chunk[c]) else "str" for c in chunk.columns}
            tbl = pa.Table.from_pandas(_normalise(chunk, kinds), preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(tmp, tbl.schema, compression="zstd")
            writer.write_table(tbl)
            rows += len(chunk)
            if progress:
                progress(f"converting CSV to Parquet ({rows:,} rows)", None)
    except Exception:
        if writer:
            writer.close()
        tmp.unlink(missing_ok=True)
        raise
    writer.close()
    tmp.replace(out)
    log.info("parquet cache built", extra={"ctx": {"rows": rows, "path": str(out), "mb": round(out.stat().st_size / 1e6, 1)}})
    return out


def get_frame(d: Dataset, settings: Settings, max_rows: int | None, seed: int, progress=None) -> pd.DataFrame:
    """Load a dataset (optionally class-aware sampled) from its Parquet cache, building the cache on first use."""
    pq_file = ensure_parquet(Path(d.stored_path), parquet_path(settings, d), settings.profile_chunk_rows, progress)
    if progress:
        progress("loading cached frame", None)
    df = pq.read_table(pq_file).to_pandas()
    if max_rows and max_rows < len(df):
        if not d.label_column:
            raise ValueError("A label column is required for class-aware sampling")
        df = class_aware_sample(df, d.label_column, max_rows, seed).reset_index(drop=True)
    return df

"""One-time migration from the old SQLite layout (backend/experiments/ids_platform.db + backend/artifacts) to the file
layout (data/, results/, cache/ in the project folder).

    python scripts/migrate_sqlite_to_files.py            # dry run: prints what would happen
    python scripts/migrate_sqlite_to_files.py --apply

Uses only the standard library. Files are MOVED (datasets can be GBs); the old database is left in place untouched.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from app.core.config import Settings  # noqa: E402
from app.core.store import Dataset, Experiment, Store  # noqa: E402
from datetime import datetime, timezone  # noqa: E402


def ts(v):
    if not v:
        return datetime.now(timezone.utc)
    d = datetime.fromisoformat(str(v))
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", type=Path, default=BACKEND, help="old data folder (holds datasets/, artifacts/, experiments/)")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    old, s = a.old, Settings()
    db = old / "experiments" / "ids_platform.db"
    if not db.exists():
        sys.exit(f"no database at {db}")
    moves: list[tuple[Path, Path]] = []

    def move_to(src: str | None, dst_dir: Path) -> str | None:
        if not src:
            return src
        p = Path(src)
        if p.exists():
            moves.append((p, dst_dir / p.name))
        return str(dst_dir / p.name)

    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    datasets, exps = [], []
    for r in con.execute("SELECT * FROM datasets"):
        r = dict(r)
        prof = json.loads(r.get("profile_json") or "{}")
        if prof.get("preprocessing", {}).get("artifact"):
            prof["preprocessing"]["artifact"] = str(s.pipelines_dir / Path(prof["preprocessing"]["artifact"]).name)
        datasets.append(Dataset(id=r["id"], name=r["name"], version=r["version"], source=r.get("source") or "",
                                description=r.get("description") or "", original_filename=r["original_filename"],
                                stored_path=move_to(r["stored_path"], s.datasets_dir), sha256=r["sha256"], size_bytes=r["size_bytes"],
                                n_rows=r["n_rows"], n_cols=r["n_cols"], label_column=r["label_column"], status=r["status"],
                                error=r.get("error"), profile_data=prof, created_at=ts(r["created_at"])))
    for r in con.execute("SELECT * FROM experiments"):
        r = dict(r)
        exps.append(Experiment(id=r["id"], name=r["name"], experiment_type=r["experiment_type"], status=r["status"],
                               dataset_id=r["dataset_id"], model_name=r["model_name"], seed=r["seed"], family=r.get("family"),
                               stage=r.get("stage"), progress=r.get("progress") or 0.0, error=r.get("error"),
                               artifact_path=move_to(r.get("artifact_path"), s.models_dir), duration_s=r.get("duration_s"),
                               parent_id=r.get("parent_id"), config=json.loads(r.get("config_json") or "{}"),
                               metrics=json.loads(r.get("metrics_json") or "{}"), meta=json.loads(r.get("meta_json") or "{}"),
                               created_at=ts(r["created_at"]), updated_at=ts(r["updated_at"])))
    con.close()

    for p in (old / "artifacts" / "preprocessing").glob("*.joblib"):
        moves.append((p, s.pipelines_dir / p.name))
    for p in (old / "experiments" / "logs").glob("*.jsonl"):
        moves.append((p, s.results_dir / "logs" / p.name))
    for sub in ("cache", "prepared", "tuning", "checkpoints", "analysis", "cross"):
        if (old / "artifacts" / sub).is_dir():
            moves.append((old / "artifacts" / sub, s.artifacts_dir / sub))

    print(f"{len(datasets)} datasets, {len(exps)} experiments, {len(moves)} files/folders to move into {s.data_dir}")
    for src, dst in moves:
        print(f"  {src.relative_to(old)}  ->  {dst.relative_to(s.data_dir)}")
    if not a.apply:
        print("dry run: nothing changed (add --apply)")
        return
    s.ensure_dirs()
    for src, dst in moves:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and dst.is_dir():
            for child in src.iterdir():
                shutil.move(str(child), str(dst / child.name))
            src.rmdir()
        else:
            shutil.move(str(src), str(dst))
    st = Store(s)
    for d in datasets:
        st._ds[d.id] = d
        st._save_ds(d)
    for e in exps:
        st._exp[e.id] = e
        st._save_exp(e)
    st.export_summary()
    print("done; the old database was not modified and can be deleted once you have checked the results")


if __name__ == "__main__":
    main()

"""Measure how a dataset scales through the pipeline BEFORE you launch long experiments.

Usage:
  python scripts/scale_probe.py --csv /path/CIC-IDS2017.csv [--max-rows 1000000] [--model lightgbm]
  python scripts/scale_probe.py --synthetic 300000            # generates a CIC-shaped CSV (for testing the probe itself)

Reports wall time and peak process RAM for: CSV->Parquet, loading, preprocessing, one model fit, and scoring, then a
linear extrapolation of RAM to larger row counts. Nothing is written to the application database.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from app.core.config import Settings
from app.data.dataset_mapping import detect_family
from app.data.frame_cache import ensure_parquet
from app.data.preprocessing import PreprocessingConfig, class_aware_sample, prepare_experiment
from app.training.hyperparameter_tuning import TuningConfig
from app.training.trainer import PeakMemory, RunConfig, train_and_evaluate


def make_synthetic(path: Path, n: int, n_extra: int = 55) -> None:
    from tests.synth import synthetic_cic
    r = np.random.default_rng(0)
    first = True
    for s in range(0, n, 100_000):
        df = synthetic_cic(min(100_000, n - s), seed=s, extra_rare=first)
        for i in range(n_extra):
            df[f"f{i}"] = (r.normal(size=len(df)) * (1 + (df[" Label"] == "DDoS"))).astype("float32")
        df.to_csv(path, mode="w" if first else "a", header=first, index=False)
        first = False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv"); ap.add_argument("--synthetic", type=int)
    ap.add_argument("--max-rows", type=int); ap.add_argument("--model", default="lightgbm")
    ap.add_argument("--workdir", default="/tmp/scale_probe")
    a = ap.parse_args()
    work = Path(a.workdir); work.mkdir(parents=True, exist_ok=True)
    csv = Path(a.csv) if a.csv else work / f"synthetic_{a.synthetic}.csv"
    if a.synthetic and not csv.exists():
        print(f"generating {a.synthetic:,}-row synthetic CSV ...", flush=True); make_synthetic(csv, a.synthetic)
    print(f"file: {csv} ({csv.stat().st_size / 1e6:.0f} MB)")

    import psutil
    baseline = psutil.Process().memory_info().rss / 1e6   # interpreter + libraries: a fixed cost, not per-row
    res, t_all = {}, time.perf_counter()
    def stage(name, fn):
        with PeakMemory() as m:
            t = time.perf_counter(); out = fn(); dt = time.perf_counter() - t
        res[name] = (dt, m.peak_mb); print(f"  {name:<22s} {dt:7.1f} s   peak RAM {m.peak_mb:8.0f} MB", flush=True)
        return out

    pqf = work / (csv.stem + ".parquet")
    pqf.unlink(missing_ok=True)
    stage("csv -> parquet", lambda: ensure_parquet(csv, pqf))
    print(f"  parquet size: {pqf.stat().st_size / 1e6:.0f} MB")
    df = stage("load parquet", lambda: pq.read_table(pqf).to_pandas())
    n_total = len(df)
    label = next(c for c in df.columns if c.lower() in ("label", "attack_cat"))
    if a.max_rows and a.max_rows < n_total:
        df = class_aware_sample(df, label, a.max_rows, 42).reset_index(drop=True)
    n_used = len(df)
    adapter = detect_family(list(df.columns))
    cfg = PreprocessingConfig(task="binary", on_unmapped="drop", imbalance="class_weight", max_rows=None)
    prep = stage("preprocess", lambda: prepare_experiment(df, adapter, cfg))
    del df
    run = RunConfig(model=a.model, tuning=TuningConfig(method="none"), n_jobs=-1)
    out = stage(f"fit+score {a.model}", lambda: train_and_evaluate(run, prep, 42, "probe", Settings(data_dir=work), "probe"))
    h = out["headline"]
    print(f"\nrows total {n_total:,}, used {n_used:,}, train {len(prep.y_train):,}, features {prep.X_train.shape[1]}")
    print(f"test F1 {h['f1']:.4f}  FPR {h['fpr']:.4%}  | train {out['timing']['train_s']}s, predict {out['timing']['predict_s_test']}s")
    peak = max(v[1] for v in res.values())
    slope = (peak - baseline) / n_used                       # MB per row, baseline removed
    print(f"\nTOTAL {time.perf_counter() - t_all:.0f} s; PEAK RAM {peak:.0f} MB (baseline {baseline:.0f} MB + {slope * 1e3:.2f} KB per row)")
    for target in (1_000_000, 2_000_000, 2_830_743):
        print(f"  estimated peak RAM at {target:>9,} rows: ~{(baseline + slope * target) / 1e3:5.1f} GB   (preprocessing stage dominates)")


if __name__ == "__main__":
    main()

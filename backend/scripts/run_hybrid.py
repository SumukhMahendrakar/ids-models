"""Evaluate the Phase 6 hybrid detector on every completed split (no retraining; needs cache/prepared from training).

    cd backend
    .venv\\Scripts\\python scripts\\run_hybrid.py            (all datasets)
    .venv\\Scripts\\python scripts\\run_hybrid.py --dataset 1

Stop the server first: this writes experiment records into results/.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import Settings  # noqa: E402
from app.core.store import Store  # noqa: E402
from app.experiments.hybrid import run_all  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=int, default=None)
    a = ap.parse_args()
    s = Settings()
    t0 = time.perf_counter()
    made = run_all(Store(s), s, log=lambda m: print(m, flush=True), only_dataset=a.dataset)
    print(f"{len(made)} hybrid records written in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()

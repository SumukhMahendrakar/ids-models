"""Re-score trusted local model artifacts on full cached test splits to produce exact McNemar tests."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core.config import Settings
from app.core.store import Store
from app.evaluation.statistics import mcnemar
from app.experiments.hybrid import raw_scorer
from app.services.benchmark import matched


def checked_prediction(e, X, y):
    pred = raw_scorer(e)(X) >= 0.5
    counts = np.bincount(2 * y.astype(int) + pred, minlength=4)
    if counts.tolist() != [e.metrics[k] for k in ("tn", "fp", "fn", "tp")]:
        raise ValueError(f"Test confusion counts changed for {e.id}")
    return pred


def main():
    store = Store(Settings(read_only=True))
    tests = []
    for ds, pairs in matched(store):
        for seed, a, b in pairs:
            folder = store.settings.artifacts_dir / "prepared" / a.meta["prepared_data_key"]
            with np.load(folder / "arrays.npz", allow_pickle=False) as z:
                X, y = z["X_test"], z["y_test"]
            test = mcnemar(y, checked_prediction(a, X, y), checked_prediction(b, X, y))
            print(ds, seed, test)
            tests.append({"a": a.id, "b": b.id, **test})
    if not tests:
        sys.exit("No paired runs")
    (store.root / "mcnemar.json").write_text(json.dumps(tests, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

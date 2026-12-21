"""Export recorded ablations, check their CSV snapshots, or verify fitted models on the full split caches."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import Settings
from app.core.store import Store
from app.evaluation.metrics import binary_metrics, threshold_for_fpr
from app.models.traditional.registry import get_spec
from app.services.ablations import FEATURES, POINTS, SEEDS, complete_blocks, contrasts, observations, operating_point
from app.services.benchmark import MODELS
from app.services.reports import as_csv
from app.training.trainer import score_rows
from scripts.reproduce import DATASETS


def verify(db, blocks):
    """Replay each arm from trusted local artifacts. No evaluation score participates in choosing a threshold."""
    for (ds, model, seed), arms in sorted(blocks.items()):
        parent = arms["none"]
        folder = db.settings.artifacts_dir / "prepared"
        with np.load(folder / parent.meta["prepared_data_key"] / "arrays.npz") as raw:
            xv, yv = raw["X_val"], raw["y_val"]
            xt, yt = raw["X_test"], raw["y_test"]
        for feature in FEATURES:
            e = arms[feature]
            artifact = joblib.load(e.artifact_path)
            # Some pre-move controls store just the file name. Resolve under the canonical pipeline folder.
            filename = f"ds{ds}_{e.meta['preprocessing_report']['config_hash']}.joblib"
            if Path(artifact["preprocessing_artifact"]).name != filename:
                raise ValueError(f"Pipeline reference mismatch for {e.id}")
            pipeline = joblib.load(db.settings.pipelines_dir / filename)["pipeline"]
            if pipeline.cfg.model_dump() != e.config["preprocessing"] or artifact["seed"] != seed:
                raise ValueError(f"Wrong pipeline or model seed for {e.id}")

            def scores(x):
                z = pipeline.pca_.transform(x) if pipeline.pca_ is not None else x[:, pipeline.keep_idx_]
                return score_rows(artifact["model"], np.ascontiguousarray(z, dtype=np.float32),
                                  artifact["present_classes"], 2, get_spec(model), "binary", 0)[1]

            sv = scores(xv)
            thresholds = {"default": 0.5}
            for point in POINTS[1:]:
                op = threshold_for_fpr(yv, sv, float(point))
                saved = e.metrics["fixed_fpr"][point]
                if any(op[k] != saved[k] for k in ("threshold", "val_fpr", "reliable")):
                    raise ValueError(f"Validation calibration mismatch {e.id} {point}")
                if op["reliable"]:
                    thresholds[point] = op["threshold"]
            st = scores(xt)
            for point, threshold in thresholds.items():
                actual = binary_metrics(yt, st >= threshold)
                saved = operating_point(e.metrics, point)
                for k in ("f1", "fpr", "precision", "recall"):
                    if actual[k] != saved[k] and not np.isclose(actual[k], saved[k], rtol=0, atol=1e-12):
                        raise ValueError(f"Test metric mismatch {e.id} {point} {k}")
        print(f"Verified dataset {ds}, {model}, seed {seed}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare saved tables without writing")
    parser.add_argument("--verify", action="store_true", help="replay models using trusted artifacts and prepared caches")
    args = parser.parse_args()
    db = Store(Settings(read_only=args.check))
    blocks = complete_blocks(db)
    expected = {(db.dataset_by_sha(spec["sha256"]).id, m, seed)
                for spec in DATASETS.values() if db.dataset_by_sha(spec["sha256"]) for m in MODELS for seed in SEEDS}
    if len(expected) != len(DATASETS) * len(MODELS) * len(SEEDS) or set(blocks) != expected:
        sys.exit(f"Incomplete or unexpected ablation matrix. Found {len(blocks)} complete blocks.")
    if args.verify:
        verify(db, blocks)
    rows = list(observations(blocks))
    for name, table in (("observations", rows), ("tests", contrasts(rows))):
        path = db.root / f"ablation_{name}.csv"
        content = as_csv(table)
        if args.check:
            # Git may normalise CRLF when a checkout moves between platforms.
            if not path.exists() or path.read_bytes().replace(b"\r\n", b"\n") != content.replace(b"\r\n", b"\n"):
                sys.exit(f"Missing or stale {path.name}")
        else:
            path.write_bytes(content)
        print(path.name, len(table), "rows")


if __name__ == "__main__":
    main()

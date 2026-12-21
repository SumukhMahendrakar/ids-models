"""Phase 7 matched feature and threshold ablations. Stop the platform before writing results.

Run with the backend environment after reproducing the two closed-set tree batches for all six seeds.
Re-running reuses completed arms for the same control experiment IDs.
"""
from __future__ import annotations

import sys
import time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import Settings
from app.core.store import Experiment, Store
from app.data import prepared_store
from app.data.preprocessing import PreprocessingConfig
from app.experiments.common import base_meta, base_metrics, portable_path
from app.experiments.experiment_manager import ExperimentLogger
from app.services.ablations import SEEDS, SELECTORS, selector_options
from app.services.benchmark import matched
from app.training.trainer import RunConfig, train_and_evaluate
from scripts.reproduce import DATASETS


def selected_data(base, method):
    """Reuse the fitted train-only encoder and the exact split, replacing only its selector."""
    pipe = deepcopy(base.pipeline)
    if pipe.cfg.selection != "none" or pipe.cfg.imbalance != "class_weight":
        raise ValueError("Expected encoded inputs without resampling or selection")
    pipe.cfg = pipe.cfg.model_copy(update=selector_options(method, base.X_train.shape[1]))
    pipe._fit_selector(base.X_train, base.y_train, pipe.encoded_names_)

    def project(x):
        z = pipe.pca_.transform(x) if pipe.pca_ is not None else x[:, pipe.keep_idx_]
        return np.ascontiguousarray(z, dtype=np.float32)

    report = {**base.report, "config_hash": pipe.cfg.config_hash(), "pipeline": pipe.summary()}
    return replace(base, pipeline=pipe, report=report, X_train=project(base.X_train),
                   X_val=project(base.X_val), X_test=project(base.X_test))


def fit_arm(db, dataset, prep, control, selection_s):
    cfg = prep.pipeline.cfg
    run = RunConfig(**{**control.config["run"], "params": control.metrics["model_info"]["params"],
                       "tuning": {"method": "none"}})
    key = prepared_store.store_key(dataset, cfg)
    config = {"dataset_id": dataset.id, "control_id": control.id, "preprocessing": cfg.model_dump(),
              "run": run.model_dump()}
    exp = Experiment(name=f"{control.model_name} · {dataset.name} · {cfg.selection} · seed {cfg.seed}",
                     experiment_type="ablation", dataset_id=dataset.id, family="traditional",
                     model_name=control.model_name, seed=cfg.seed, config=config)
    log = ExperimentLogger(db.settings, exp.id)
    log("info", f"Matched to {control.id}, frozen tree settings, {cfg.selection} fitted on training only")
    pipeline = db.settings.pipelines_dir / f"ds{dataset.id}_{cfg.config_hash()}.joblib"
    start = time.perf_counter()
    result = train_and_evaluate(run, prep, cfg.seed, exp.id, db.settings, key,
                                portable_path(str(pipeline), db.settings), log=log)
    exp.duration_s = round(time.perf_counter() - start, 2)
    exp.metrics = base_metrics(result, "binary")
    exp.metrics["timing"]["selection_s_shared"] = selection_s
    exp.meta = base_meta(prep, key, False, dataset)
    exp.meta["control_data_key"] = control.meta["prepared_data_key"]
    exp.artifact_path = result["artifact_path"]
    exp.status, exp.stage, exp.progress = "completed", "done", 1.0
    if exp.metrics["n"] != control.metrics["n"] or exp.metrics["model_info"]["params"] != run.params:
        raise ValueError(f"Protocol mismatch for {control.id}")
    db.add_experiment(exp)
    log("info", f"Saved {exp.id} with {prep.X_train.shape[1]} features")
    print(exp.name, exp.id, f"{exp.duration_s:.1f}s", flush=True)


def main():
    db = Store(Settings())
    if db.settings.read_only or db.experiments(status=("running", "queued")):
        sys.exit("Use a writable archive with no other jobs running")
    by_dataset = {ds: {s: (a, b) for s, a, b in pairs} for ds, pairs in matched(db)}
    plan = []
    for spec in DATASETS.values():
        dataset = db.dataset_by_sha(spec["sha256"])
        if not dataset or not set(SEEDS).issubset(by_dataset.get(dataset.id, {})):
            sys.exit(f"Missing matched control runs for {spec['name']}")
        for seed in SEEDS:
            controls = by_dataset[dataset.id][seed]
            cfg = PreprocessingConfig(**controls[0].config["preprocessing"])
            for c in controls:
                if (c.meta["dataset"]["sha256"] != dataset.sha256 or c.config["preprocessing"] != cfg.model_dump()
                        or c.meta["prepared_data_key"] != prepared_store.store_key(dataset, cfg)
                        or cfg.selection != "none" or cfg.imbalance != "class_weight" or cfg.withheld_categories
                        or cfg.seed != seed or set(c.metrics["fixed_fpr"]) != {"0.01", "0.001"}):
                    sys.exit(f"Invalid control protocol for {c.id}")
            plan.append((dataset, cfg, controls))
    existing = {(e.config.get("control_id"), e.config["preprocessing"]["selection"]) for e in
                db.experiments(status="completed", types=("ablation",)) if e.artifact_path and Path(e.artifact_path).is_file()}
    for dataset, cfg, controls in plan:
        base = None
        for method in SELECTORS:
            todo = [e for e in controls if (e.id, method) not in existing]
            if not todo:
                continue
            if base is None:
                base = prepared_store.load(dataset, cfg, db.settings)
                if base is None or base.pipeline is None or base.report["config_hash"] != cfg.config_hash():
                    sys.exit(f"Missing original prepared split for {controls[0].id}")
            start = time.perf_counter()
            prep = selected_data(base, method)
            selection_s = time.perf_counter() - start
            prepared_store.save(prep, dataset, prep.pipeline.cfg, db.settings)
            for control in todo:
                fit_arm(db, dataset, prep, control, selection_s)
            del prep
    print("Matched feature ablations complete.")


if __name__ == "__main__":
    main()

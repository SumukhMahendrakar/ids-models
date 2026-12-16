"""Synthetic paired controls. No training files from the research archive are used here."""
import csv
import io
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from app.core.store import Experiment
from app.data.preprocessing import PreparedData, PreprocessingConfig, PreprocessingPipeline
from app.services.ablations import (SELECTORS, compatible, complete_blocks, contrasts, observations,
                                    operating_point, selector_options, summary)
from scripts.run_ablations import selected_data


@pytest.mark.parametrize("method", SELECTORS)
def test_features_fit_training_only(method):
    cfg = PreprocessingConfig(imbalance="class_weight")
    rng = np.random.default_rng(40)
    frame = pd.DataFrame(rng.normal(size=(150, 8)), columns=list("abcdefgh"))
    y = (frame.a > 0).to_numpy(dtype=int)
    pipe = PreprocessingPipeline(cfg).fit(frame[:100], y[:100])
    x = pipe.transform(frame)
    cat = np.where(y == 0, "Benign", "Attack")
    original = PreparedData(x[:100], y[:100], x[100:125], y[100:125], x[125:], y[125:],
                            cat[100:125], cat[125:], ["Benign", "Malicious"], pipe, None, {})
    a = selected_data(original, method)
    b = selected_data(replace(original, X_val=x[100:125] * -10, X_test=x[125:] + 100,
                              y_val=1 - y[100:125], y_test=1 - y[125:]), method)
    assert pipe.cfg.selection == "none"
    assert a.pipeline.feature_names_out_ == b.pipeline.feature_names_out_
    np.testing.assert_array_equal(a.X_train, b.X_train)
    np.testing.assert_allclose(a.X_test, a.pipeline.transform(frame[125:]), atol=1e-6)
    assert a.X_test.shape[1] == (8 if method == "correlation" else 4)


def add_block(db, seed):
    baseline = Experiment(dataset_id=1, model_name="xgboost", seed=seed, status="completed",
                          config={"preprocessing": {"seed": seed, "task": "binary", "selection": "none"}},
                          metrics={"n": 1200, "n_benign": 1000, "n_malicious": 200, "val": {"fpr": .1},
                                   "model_info": {"params": {"max_depth": 3}}, "fpr": .1, "recall": .8,
                                   "precision": .8, "f1": .8, "fixed_fpr": {t: {
                                       "threshold": .9, "reliable": True, "val_fpr": float(t),
                                       "test_fpr": .015, "test_tpr": .4, "test_precision": .8}
                                       for t in ("0.01", "0.001")}},
                          meta={"prepared_data_key": str(seed), "dataset": {"sha256": "abc", "name": "Study"},
                                "preprocessing_report": {"pipeline": {"n_encoded": 8, "n_selected": 8}}})
    db.add_experiment(baseline)
    for method in SELECTORS:
        arm = deepcopy(baseline)
        arm.id = baseline.id + "-" + method
        arm.experiment_type = "ablation"
        arm.config["control_id"] = baseline.id
        arm.config["preprocessing"].update(selector_options(method, 8))
        arm.meta["control_data_key"] = str(seed)
        arm.meta["preprocessing_report"]["pipeline"]["n_selected"] = 4
        arm.metrics["f1"] -= .1
        db.add_experiment(arm)
    return baseline, arm


def test_mismatches_do_not_get_pooled(client):
    db = client.app.state.store
    control, arm = add_block(db, 42)
    assert compatible(control, arm)
    for attr, changes in [("meta", {"dataset": {"sha256": "other"}}), ("meta", {"control_data_key": "wrong"}),
                          ("metrics", {"model_info": {"params": {"max_depth": 7}}}), ("metrics", {"n": 500})]:
        bad = deepcopy(arm)
        getattr(bad, attr).update(changes)
        assert not compatible(control, bad)
    db.delete_experiment(arm.id)
    assert complete_blocks(db) == {}
    assert client.get("/api/research/ablations/observations").status_code == 404


def test_threshold_ablation_and_exports(client):
    db = client.app.state.store
    for seed in (1, 2, 42):
        add_block(db, seed)
    rows = list(observations(complete_blocks(db)))
    assert len(rows) == 54
    tests = contrasts(rows)
    assert len(tests) == 9
    assert all(t["n"] == 3 and t["p_holm"] >= t["p"] for t in tests)
    assert tests[0]["mean_delta"] == pytest.approx(-.085)
    url = "/api/research/ablations"
    response = client.get(url).json()
    assert response["tests"] == tests and response["studies"] == summary(rows)
    study, = response["studies"]
    assert study["seeds"] == [1, 2, 42] and len(study["cells"]) == 18
    assert study["cells"][1]["f1"] == pytest.approx(2 * .8 * .4 / 1.2)
    for name, size in (("observations", 54), ("tests", 9)):
        body = client.get(url + "/" + name).content.decode("utf-8-sig")
        assert len(list(csv.DictReader(io.StringIO(body)))) == size
    assert client.get("/api/research/reports/pdf?kind=ablation").content.startswith(b"%PDF")
    filtered = client.get("/api/research/reports/csv?kind=ablation").content.decode("utf-8-sig")
    assert len(list(csv.DictReader(io.StringIO(filtered)))) == 15


def test_missing_threshold_never_imputed(client):
    db = client.app.state.store
    _, arm = add_block(db, 1)
    add_block(db, 42)
    op = arm.metrics["fixed_fpr"]["0.001"]
    op.update(test_tpr=0.0, test_precision=None)
    assert operating_point(arm.metrics, "0.001")["f1"] == 0.0
    op.update(reliable=False, reason="too few negatives")
    assert operating_point(arm.metrics, "0.001")["f1"] is None
    assert summary(list(observations(complete_blocks(db))))[0]["seeds"] == [42]

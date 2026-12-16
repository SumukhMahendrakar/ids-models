"""Phase 5: benign-only anomaly detectors, leave-one-attack-class-out (LOACO) and cross-dataset evaluation.
Synthetic, schema-faithful data for software testing only."""
import hashlib
import io
import json
import time
from dataclasses import replace

import numpy as np
import pytest

from app.core.config import Settings
from app.data.dataset_mapping import CIC
from app.data.preprocessing import PreprocessingConfig, prepare_experiment
from app.evaluation.metrics import binary_metrics, score_distribution, unseen_report
from app.models.anomaly_detection.registry import ANOMALY_SPECS, AnomalyRunConfig
from app.training.anomaly_trainer import train_and_evaluate_anomaly
from app.training.trainer import load_model, score_rows
from tests.conftest import csv_bytes
from tests.synth import synthetic_cic, synthetic_unsw

DETECTORS = list(ANOMALY_SPECS)


def _prep(withheld=(), task="binary", df=None):
    return prepare_experiment(synthetic_cic(2000) if df is None else df, CIC,
                              PreprocessingConfig(task=task, on_unmapped="drop", withheld_categories=list(withheld)))


@pytest.fixture(scope="module")
def prep_b():
    return _prep()


def _anom(model, prep, tmp, eid="a", **kw):
    return train_and_evaluate_anomaly(AnomalyRunConfig(model=model, n_jobs=1, **kw), prep, 3, eid, Settings(data_dir=tmp), "key")


# ---------------------------------------------------------------- LOACO split
def test_withheld_category_is_absent_from_train_and_val_and_wholly_in_test():
    full, lo = _prep(), _prep(["PortScan"])
    total = sum(full.report["category_counts"][s].get("PortScan", 0) for s in ("train", "val", "test"))
    assert total > 0
    assert "PortScan" not in lo.report["category_counts"]["train"] and "PortScan" not in lo.report["category_counts"]["val"]
    assert "PortScan" not in set(lo.cat_val)
    assert (lo.cat_test == "PortScan").sum() == total == lo.report["loaco"]["withheld_rows_in_test"]
    assert lo.report["leakage_audit"]["withheld_rows_in_train_or_val"] == 0
    # nothing else moved: the other test rows are exactly the closed-set test rows
    assert len(lo.y_test) - total == len(full.y_test) - full.report["category_counts"]["test"]["PortScan"]


def test_preprocessing_fit_ignores_withheld_rows():
    df = synthetic_cic(2000)
    a = _prep(["DDoS"], df=df.copy())
    bad = df.copy()
    num = [c for c in bad.columns if c != " Label" and bad[c].dtype.kind in "if"]
    bad.loc[bad[" Label"] == "DDoS", num] = bad.loc[bad[" Label"] == "DDoS", num] * 1000 + 7   # corrupt ONLY withheld rows
    b = _prep(["DDoS"], df=bad)
    assert np.array_equal(a.pipeline.scaler_.mean_, b.pipeline.scaler_.mean_)
    assert np.array_equal(a.pipeline.imp_num_.statistics_, b.pipeline.imp_num_.statistics_)
    assert np.array_equal(a.X_train, b.X_train) and np.array_equal(a.X_val, b.X_val)
    assert not np.array_equal(a.X_test, b.X_test)


def test_withheld_validation_and_backward_compatible_hash():
    with pytest.raises(ValueError):
        PreprocessingConfig(withheld_categories=["Benign"])
    with pytest.raises(ValueError, match="not present"):
        _prep(["Worms"])
    d = PreprocessingConfig().model_dump()
    d.pop("withheld_categories")
    assert PreprocessingConfig().config_hash() == hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]
    assert PreprocessingConfig(withheld_categories=["B", "A"]).withheld_categories == ["A", "B"]


def test_multiclass_loaco_keeps_withheld_class_out_of_training():
    p = _prep(["Botnet"], task="multiclass")
    bot = p.classes.index("Botnet")
    assert bot not in set(p.y_train.tolist()) and bot not in set(p.y_val.tolist()) and bot in set(p.y_test.tolist())


# ---------------------------------------------------------------- evaluation helpers
def test_unseen_report_hand_computed():
    cats = np.array(["Benign"] * 4 + ["DoS"] * 2 + ["X"] * 4)
    pred = np.array([0, 0, 0, 1, 1, 1, 1, 0, 0, 1])
    score = np.array([.1, .2, .3, .9, .8, .7, .95, .4, .2, .6])
    r = unseen_report(pred, score, cats, ["X"], {"0.01": {"threshold": 0.5, "reliable": True, "reason": None}, "0.001": {"threshold": None, "reason": "too few"}})
    d = r["default_threshold"]
    assert d["unseen_detection_rate"] == 0.5 and d["known_attack_recall"] == 1.0 and d["benign_fpr"] == 0.25
    assert r["at_fixed_fpr"]["0.01"]["unseen_detection_rate"] == 0.5 and r["at_fixed_fpr"]["0.001"]["unseen_detection_rate"] is None
    assert r["n_unseen"] == 4 and r["high_variance"] and "high-variance" in r["note"]


def test_score_distribution_is_per_category_fraction_on_shared_bins():
    rng = np.random.default_rng(0)
    s = np.r_[rng.normal(0, 1, 5000), rng.normal(4, 1, 50)]
    c = np.r_[["Benign"] * 5000, ["DoS"] * 50]
    d = score_distribution(s, c, {"default": 0.5, "fpr_0.01": None})
    assert len(d["edges"]) == 41 and d["thresholds"] == {"default": 0.5}
    for v in d["by_category"].values():
        assert abs(sum(v["fraction"]) - 1) < 1e-4
    assert d["by_category"]["DoS"]["median"] > d["by_category"]["Benign"]["median"]


# ---------------------------------------------------------------- anomaly detectors
@pytest.mark.parametrize("model", DETECTORS)
def test_detector_trains_and_reports_same_schema_as_supervised(model, prep_b, tmp_path):
    r = _anom(model, prep_b, tmp_path, eid=model)
    assert {"headline", "val", "fixed_fpr", "per_category", "curves", "timing", "model_info", "artifact_path"} <= set(r)
    assert r["model_info"]["unsupervised"] and r["model_info"]["threshold"] is not None and r["tuning"] is None
    assert r["headline"]["roc_auc"] > 0.6                                    # separates synthetic attacks from benign
    assert r["model_info"]["train_rows_used"] == int((prep_b.y_train == 0).sum()) or r["model_info"]["train_cap"]


@pytest.mark.parametrize("model", DETECTORS)
def test_detector_never_sees_attack_rows(model, prep_b, tmp_path):
    a = _anom(model, prep_b, tmp_path, eid="x1")
    X = prep_b.X_train.copy()
    X[prep_b.y_train == 1] = 1e6                                             # destroy every attack row of the training split
    b = _anom(model, replace(prep_b, X_train=X), tmp_path, eid="x2")
    assert a["model_info"]["threshold"] == b["model_info"]["threshold"] and a["headline"] == b["headline"]


@pytest.mark.parametrize("model", DETECTORS)
def test_threshold_is_percentile_of_benign_validation_score(model, prep_b, tmp_path):
    r = _anom(model, prep_b, tmp_path, threshold_percentile=95.0)
    m = r["_runtime"]["model"]
    assert r["model_info"]["threshold"] == pytest.approx(np.percentile(m.anomaly_score(prep_b.X_val[prep_b.y_val == 0]), 95.0))


def test_detector_rejects_multiclass_and_saved_model_reproduces(prep_b, tmp_path):
    with pytest.raises(ValueError, match="binary"):
        _anom("isolation_forest", _prep(task="multiclass"), tmp_path)
    r = _anom("isolation_forest", prep_b, tmp_path, eid="save")
    saved = load_model(r["artifact_path"])
    pred, _ = score_rows(saved["model"], prep_b.X_test, np.arange(2), 2, ANOMALY_SPECS["isolation_forest"], "binary", 0)
    h = binary_metrics(prep_b.y_test, pred)
    assert (h["tp"], h["fp"], h["tn"], h["fn"]) == tuple(r["headline"][k] for k in ("tp", "fp", "tn", "fn"))


# ---------------------------------------------------------------- API
def _up(client, df, name):
    return client.post("/api/datasets", files={"file": (f"{name}.csv", io.BytesIO(csv_bytes(df)), "text/csv")}, data={"name": name}).json()["id"]


def _wait(client, ids, t=120):
    end = time.time() + t
    while time.time() < end:
        rows = [client.get(f"/api/experiments/{i}").json() for i in ids]
        if all(r["status"] in ("completed", "failed", "cancelled") for r in rows):
            return rows
        time.sleep(0.05)
    raise AssertionError("timed out")


def _body(**kw):
    return {"models": ["decision_tree", "isolation_forest"], "tuning": {"method": "none"}, "preprocessing": {"on_unmapped": "drop", "seed": 5}, **kw}


def test_catalog_and_categories(client):
    assert {a["key"] for a in client.get("/api/models/catalog").json()["anomaly"]} == set(DETECTORS)
    ds = _up(client, synthetic_cic(1500), "cic")
    cats = {c["name"]: c for c in client.get(f"/api/zeroday/categories?dataset_id={ds}").json()["categories"]}
    assert "Benign" not in cats and {"DDoS", "PortScan", "Heartbleed"} <= set(cats) and cats["Heartbleed"]["rare"] and not cats["DDoS"]["rare"]


def test_loaco_batch_matrix_reproduce_and_dashboard(client):
    ds = _up(client, synthetic_cic(1800), "cic")
    r = client.post("/api/zeroday/loaco", json=_body(dataset_id=ds, folds=[["PortScan"], ["DDoS"]]))
    assert r.status_code == 201, r.text
    rows = _wait(client, [e["id"] for e in r.json()["experiments"]])
    assert len(rows) == 4 and all(x["status"] == "completed" for x in rows), [x["error"] for x in rows]
    for x in rows:
        u = x["metrics"]["unseen"]
        w = u["withheld"][0]
        assert x["type"] == "loaco" and x["metrics"]["unseen_detection_rate"] == x["metrics"]["per_category"][w]["flagged_rate"]
        assert x["meta"]["preprocessing_report"]["loaco"]["withheld"] == [w] and "score_distribution" in x["metrics"]
    g = client.get(f"/api/zeroday/groups/{r.json()['group_id']}").json()
    assert g["columns"] == ["PortScan", "DDoS"] and set(g["models"]) == {"decision_tree", "isolation_forest"}
    assert all(v is not None for v in g["mean_unseen_detection_rate"].values())
    assert client.get("/api/zeroday/groups").json()[0]["completed"] == 4
    assert client.get("/api/experiments/summary").json()["unseen_detection_rate"] is not None
    rep = client.post(f"/api/experiments/{rows[0]['id']}/reproduce").json()
    again = _wait(client, [rep["id"]])[0]
    assert again["type"] == "loaco" and again["metrics"]["unseen"] == rows[0]["metrics"]["unseen"]


def test_loaco_and_closed_set_validation(client):
    ds = _up(client, synthetic_cic(1200), "cic")
    assert client.post("/api/zeroday/loaco", json=_body(dataset_id=ds, folds=[["Nope"]])).status_code == 422
    assert client.post("/api/zeroday/loaco", json=_body(dataset_id=ds, preprocessing={"task": "multiclass", "on_unmapped": "drop"})).status_code == 422
    closed = client.post("/api/experiments", json=_body(dataset_id=ds, preprocessing={"withheld_categories": ["DDoS"], "on_unmapped": "drop"}))
    assert closed.status_code == 422
    ok = client.post("/api/experiments", json=_body(dataset_id=ds))                    # anomaly detector in a closed-set run
    rows = _wait(client, [e["id"] for e in ok.json()])
    assert rows[1]["family"] == "anomaly" and rows[1]["status"] == "completed" and rows[1]["metrics"]["model_info"]["unsupervised"]


def test_cross_dataset_both_directions(client):
    a, b = _up(client, synthetic_cic(1800), "cic"), _up(client, synthetic_unsw(1800), "unsw")
    r = client.post("/api/zeroday/cross", json=_body(train_dataset_id=a, test_dataset_id=b))
    assert r.status_code == 201, r.text
    feats = r.json()["common_features"]
    assert "proto_tcp" not in feats and "duration_s" in feats                   # CIC sample has no protocol column
    rows = _wait(client, [e["id"] for e in r.json()["experiments"]])
    assert all(x["status"] == "completed" for x in rows), [x["error"] for x in rows]
    for x in rows:
        c = x["metrics"]["cross"]
        assert c["features"] == feats and c["test_dataset"]["id"] != x["dataset_id"]
        assert c["drop"]["f1"] == pytest.approx(c["in_dataset"]["f1"] - c["cross_dataset"]["f1"])
        assert "Benign" in c["per_family"] and abs(sum(v["n"] for v in c["per_category"].values()) - c["test_rows"]) == 0
    g = client.get(f"/api/zeroday/groups/{r.json()['group_id']}").json()
    assert g["type"] == "cross_dataset" and len(g["columns"]) == 2


def test_cross_dataset_learns_nothing_from_the_test_dataset(client):
    a = _up(client, synthetic_cic(1500), "cic")
    b1, b2 = _up(client, synthetic_unsw(1500, seed=1), "u1"), _up(client, synthetic_unsw(1500, seed=9), "u2")
    out = []
    for b in (b1, b2):
        r = client.post("/api/zeroday/cross", json=_body(train_dataset_id=a, test_dataset_id=b, both_directions=False, models=["decision_tree"]))
        out.append(_wait(client, [e["id"] for e in r.json()["experiments"]])[0])
    assert out[0]["metrics"]["cross"]["in_dataset"] == out[1]["metrics"]["cross"]["in_dataset"]          # A-side identical
    assert out[0]["metrics"]["model_info"]["params"] == out[1]["metrics"]["model_info"]["params"]
    assert out[0]["metrics"]["cross"]["cross_dataset"] != out[1]["metrics"]["cross"]["cross_dataset"]


def test_cross_dataset_validation(client):
    a = _up(client, synthetic_cic(1200), "cic")
    assert client.post("/api/zeroday/cross", json=_body(train_dataset_id=a, test_dataset_id=a)).status_code == 422
    import pandas as pd
    g = _up(client, pd.DataFrame({"f1": np.arange(1200.0), "f2": np.arange(1200.0) % 7, "label": ["benign", "evil"] * 600}), "generic")
    assert client.post("/api/zeroday/cross", json=_body(train_dataset_id=a, test_dataset_id=g)).status_code == 422

"""Presentation-site backend: start-up status, live demo, results summary, read-only viewer, serving the built frontend."""
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import PROJECT_DIR, Settings
from app.main import create_app
from tests.synth import synthetic_cic
from tests.test_phase5 import _body, _up, _wait


def _ready(client, t=30):
    end = time.time() + t
    while time.time() < end:
        s = client.get("/api/site/status").json()
        if s["state"] != "starting":
            return s
        time.sleep(0.05)
    raise AssertionError("demo never finished loading")


@pytest.fixture()
def trained(client):
    ds = _up(client, synthetic_cic(1800), "cic")
    r = client.post("/api/experiments", json=_body(dataset_id=ds, models=["decision_tree", "logistic_regression", "isolation_forest"]))
    rows = _wait(client, [e["id"] for e in r.json()])
    assert all(x["status"] == "completed" for x in rows), [x["error"] for x in rows]
    client.post("/api/site/reload")
    return ds, rows


def test_status_without_models_is_ready_and_says_so(client):
    s = _ready(client)
    assert s["state"] == "ready" and s["datasets"] == [] and "No completed" in s["message"]
    assert client.post("/api/site/demo", json={"dataset_id": 1}).status_code == 404


def test_demo_scores_a_test_row_with_every_model(trained, client):
    ds, rows = trained
    s = _ready(client)
    (d,) = s["datasets"]
    assert d["dataset_id"] == ds and {m["key"] for m in d["models"]} == {"decision_tree", "logistic_regression", "isolation_forest"}
    out = client.post("/api/site/demo", json={"dataset_id": ds, "seed": 3}).json()
    assert 0 <= out["index"] < d["test_rows"] and len(out["predictions"]) == 3
    by = {p["key"]: p for p in out["predictions"]}
    for k, row in ((r["model"], r) for r in rows):
        p = by[k]
        assert p["experiment_id"] == row["id"]
        assert p["verdict"]["default"] == (p["score"] >= p["thresholds"]["default"])          # verdict follows the stored rule
        assert p["test_metrics"]["f1"] == row["metrics"]["f1"]                                    # numbers come from the record
        fx = row["metrics"]["fixed_fpr"]["0.01"]["threshold"]
        assert p["thresholds"]["fpr1"] == fx and (p["verdict"]["fpr1"] is None) == (fx is None)
    assert by["isolation_forest"]["score_kind"].startswith("anomaly") and by["logistic_regression"]["score_kind"].startswith("probability")
    assert {f["name"] for f in out["features"]}                                                  # readable values recovered
    # same row again = same scores (deterministic), and a category filter only returns that category
    again = client.post("/api/site/demo", json={"dataset_id": ds, "index": out["index"]}).json()
    assert [p["score"] for p in again["predictions"]] == [p["score"] for p in out["predictions"]]
    for _ in range(5):
        assert client.post("/api/site/demo", json={"dataset_id": ds, "category": "PortScan"}).json()["true_category"] == "PortScan"


def test_demo_edge_cases(trained, client):
    ds, _ = trained
    s = _ready(client)
    n = s["datasets"][0]["test_rows"]
    assert client.post("/api/site/demo", json={"dataset_id": ds, "index": n}).status_code == 422          # one past the end
    assert client.post("/api/site/demo", json={"dataset_id": ds, "index": -1}).status_code == 422
    assert client.post("/api/site/demo", json={"dataset_id": ds, "category": "Nope"}).status_code == 422
    assert client.post("/api/site/demo", json={"dataset_id": 999}).status_code == 404
    assert client.post("/api/site/demo", json={}).status_code == 422


def test_results_summary_matches_records(trained, client):
    ds, rows = trained
    r = client.get("/api/site/results").json()
    (d,) = r["datasets"]
    assert d["dataset_id"] == ds and d["loaco"] is None and r["cross"] is None
    rec = {x["model"]: x for x in rows}
    for m in d["models"]:
        assert m["f1"] == rec[m["key"]]["metrics"]["f1"] and m["fpr"] == rec[m["key"]]["metrics"]["fpr"]
        assert m["tpr_at_1pct_fpr"] == rec[m["key"]]["metrics"]["fixed_fpr"]["0.01"]["test_tpr"]
    assert r["counts"]["experiments_completed"] == 3


def test_read_only_viewer_never_writes(tmp_path, trained, client):
    viewer = create_app(Settings(data_dir=client.tmp_path, read_only=True))
    with TestClient(viewer) as v:
        assert v.get("/api/experiments").json() and v.get("/api/health").json()["read_only"] is True
        assert v.post("/api/experiments", json={}).status_code == 403
        assert v.delete(f"/api/experiments/{v.get('/api/experiments').json()[0]['id']}").status_code == 403
        assert _ready(v)["state"] == "ready" and v.post("/api/site/demo", json={"dataset_id": trained[0]}).status_code == 200
        with pytest.raises(PermissionError):
            viewer.state.store.save_dataset(viewer.state.store.datasets()[0])


def test_importing_main_does_not_build_the_app():
    import importlib
    import app.main as m
    importlib.reload(m)
    assert "app" not in vars(m)                     # only `uvicorn app.main:app` creates it (touches results/)


@pytest.mark.skipif(not (PROJECT_DIR / "frontend" / "dist" / "index.html").exists(), reason="frontend not built")
def test_built_frontend_is_served_with_correct_types(client):
    html = client.get("/")
    assert html.status_code == 200 and html.headers["content-type"].startswith("text/html")
    js = next(p for p in (PROJECT_DIR / "frontend" / "dist" / "assets").glob("*.js"))
    r = client.get(f"/assets/{js.name}")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/javascript") and "immutable" in r.headers["cache-control"]
    assert client.get("/results/deep/link").headers["content-type"].startswith("text/html")             # SPA fallback
    assert client.get("/api/does-not-exist").status_code == 404
    assert client.get("/../backend/app/main.py").headers["content-type"].startswith("text/html")        # no path escape


def test_readable_feature_recovery_inverts_the_pipeline():
    from app.data.dataset_mapping import CIC
    from app.data.preprocessing import PreprocessingConfig, prepare_experiment
    from app.services.demo import _readable
    df = synthetic_cic(1500)
    prep = prepare_experiment(df.copy(), CIC, PreprocessingConfig(on_unmapped="drop", log_transform=True))
    vals, names = _readable(prep.pipeline, prep.X_test)
    assert vals is not None and len(names) == len(prep.pipeline.num_cols_) + len(prep.pipeline.cat_cols_)
    col = prep.pipeline.num_cols_[0]
    rec = np.asarray(vals[:, names.index(col)], dtype=float)
    assert np.isin(np.round(rec), np.round(df[col.strip()] if col.strip() in df else df[" " + col.strip()])).mean() > 0.95


def test_fresh_clone_without_cache_uses_the_committed_sample(trained, client):
    import shutil
    ds, _ = trained
    full = _ready(client)["datasets"][0]
    assert full["sampled"] is False and list((client.tmp_path / "results" / "demo").glob("*.npz"))
    shutil.rmtree(client.tmp_path / "cache")                       # what a clone of the repository has: no cache/
    client.post("/api/site/reload")
    s = _ready(client)["datasets"][0]
    assert s["sampled"] is True and 0 < s["test_rows"] <= full["test_rows"]
    assert set(s["categories"]) == set(full["categories"])          # every category kept
    out = client.post("/api/site/demo", json={"dataset_id": ds, "category": "DDoS"}).json()
    assert out["true_category"] == "DDoS" and len(out["predictions"]) == 3

import io
import json
import sqlite3
import threading
import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.store import Experiment, Store
from app.data.dataset_mapping import CIC
from app.data.frame_cache import ensure_parquet, get_frame
from app.data.preprocessing import PreparedData, PreprocessingConfig, class_aware_sample, prepare_experiment
from app.evaluation.metrics import binary_metrics, detection_at_fpr, multiclass_metrics, threshold_for_fpr
from app.experiments import experiment_manager as em
from app.main import create_app
from app.models.traditional.registry import SPECS
from app.services.job_runner import JobRunner
from app.training.hyperparameter_tuning import Cancelled, TuningConfig, run_search
from app.training.trainer import RunConfig, load_model, score_rows, train_and_evaluate
from tests.conftest import csv_bytes
from tests.synth import synthetic_cic

ALL7 = ["decision_tree", "logistic_regression", "random_forest", "xgboost", "lightgbm", "knn", "svm"]


@pytest.fixture(scope="module")
def prep_bin():
    return prepare_experiment(synthetic_cic(2500), CIC, PreprocessingConfig(task="binary", on_unmapped="drop"))


@pytest.fixture(scope="module")
def prep_multi():
    return prepare_experiment(synthetic_cic(2500), CIC, PreprocessingConfig(task="multiclass", on_unmapped="drop"))


def _run(model, prep, tmp_path, **kw):
    kw.setdefault("tuning", TuningConfig(method="none"))
    return train_and_evaluate(RunConfig(model=model, n_jobs=1, **kw), prep, 1, f"t_{model}", Settings(data_dir=tmp_path), "key")


# ---------------------------------------------------------------- metrics
def test_binary_metrics_known_values():
    y, p = np.array([0, 0, 0, 0, 1, 1, 1, 1]), np.array([0, 0, 0, 1, 1, 1, 0, 0])
    m = binary_metrics(y, p, np.array([.1, .2, .3, .6, .9, .8, .4, .2]))
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (2, 1, 3, 2)
    assert m["fpr"] == pytest.approx(0.25) and m["recall"] == pytest.approx(0.5) and m["specificity"] == pytest.approx(0.75)
    assert m["precision"] == pytest.approx(2 / 3) and m["f1"] == pytest.approx(4 / 7) and m["fnr"] == pytest.approx(0.5)
    assert m["roc_auc"] is not None and 0 <= m["pr_auc"] <= 1


def test_multiclass_metrics_averaging_and_confusion():
    m = multiclass_metrics(np.array([0, 0, 1, 1, 2, 2]), np.array([0, 1, 1, 1, 2, 0]), ["A", "B", "C"])
    assert m["per_class"]["B"]["precision"] == pytest.approx(2 / 3) and m["per_class"]["C"]["recall"] == pytest.approx(0.5)
    assert m["confusion_matrix"][0] == [1, 1, 0] and m["accuracy"] == pytest.approx(4 / 6)
    assert m["macro_f1"] == pytest.approx(np.mean([m["per_class"][c]["f1"] for c in "ABC"]))


def test_fixed_fpr_threshold_comes_from_validation_only():
    r = np.random.default_rng(0)
    yv = np.r_[np.zeros(20000), np.ones(2000)].astype(int); sv = np.r_[r.normal(0, 1, 20000), r.normal(3, 1, 2000)]
    yt = yv.copy(); st = np.r_[r.normal(0, 1, 20000), r.normal(3, 1, 2000)]
    a = detection_at_fpr(yv, sv, yt, st, 0.01)
    b = detection_at_fpr(yv, sv, yt, st + 5.0, 0.01)           # change ONLY the test scores
    assert a["threshold"] == b["threshold"] and a["val_fpr"] <= 0.01 and a["reliable"]
    assert abs(a["test_fpr"] - 0.01) < 0.004                    # validation threshold transfers to fresh data
    assert b["test_fpr"] > a["test_fpr"]                        # ...and is not silently re-tuned on test


def test_unreliable_operating_point_is_reported_not_fabricated():
    y = np.r_[np.zeros(300), np.ones(100)].astype(int); s = np.r_[np.linspace(0, .6, 300), np.linspace(.4, 1, 100)]
    t = threshold_for_fpr(y, s, 0.001)
    assert t["reliable"] is False and "cannot be estimated reliably" in t["reason"]


# ---------------------------------------------------------------- sampling + caches
def test_class_aware_sample_keeps_rare_whole_and_ratio():
    df = pd.DataFrame({"c": ["a"] * 80000 + ["b"] * 19950 + ["rare"] * 50})
    s = class_aware_sample(df, "c", 10000, seed=3)
    vc = s["c"].value_counts()
    assert vc["rare"] == 50 and 9500 < len(s) < 10500
    assert vc["a"] / vc["b"] == pytest.approx(80000 / 19950, rel=0.02)          # natural prior preserved
    assert class_aware_sample(df, "c", 10000, seed=3).index.equals(s.index)     # deterministic
    assert len(class_aware_sample(df, "c", 10**9, 1)) == len(df)


def test_parquet_cache_built_once_and_matches_csv(tmp_path):
    csv = tmp_path / "d.csv"; df = synthetic_cic(1200); df.to_csv(csv, index=False)
    out = tmp_path / "c" / "d.parquet"
    ensure_parquet(csv, out, chunk_rows=500)
    m1 = out.stat().st_mtime_ns
    ensure_parquet(csv, out, chunk_rows=500)
    assert out.stat().st_mtime_ns == m1                                         # idempotent
    back = pd.read_parquet(out)
    assert list(back.columns) == [c.strip() for c in df.columns] and len(back) == len(df)
    assert back["Label"].tolist() == df[" Label"].tolist()
    assert np.isinf(back["Flow Bytes/s"]).sum() == 1 and back["Flow Duration"].dtype == "float64"
    assert not list((tmp_path / "c").glob("*.part"))


def test_prepared_store_hit_miss_and_incomplete(client):
    from app.data.prepared_store import _paths, get_or_prepare
    r = client.post("/api/datasets", files={"file": ("a.csv", io.BytesIO(csv_bytes(synthetic_cic(1500))), "text/csv")}, data={"name": "a"})
    st = client.app.state.settings
    d = client.app.state.store.dataset(r.json()["id"]); prof = d.profile()
    cfg = PreprocessingConfig(on_unmapped="drop", seed=5)
    p1, c1 = get_or_prepare(d, CIC, cfg, st, prof.get("binary_column"))
    p2, c2 = get_or_prepare(d, CIC, cfg, st, prof.get("binary_column"))
    assert (c1, c2) == (False, True) and np.array_equal(p1.X_train, p2.X_train) and np.array_equal(p1.y_test, p2.y_test)
    assert p2.class_weight == p1.class_weight and p2.pipeline is not None
    _, c3 = get_or_prepare(d, CIC, PreprocessingConfig(on_unmapped="drop", seed=6), st, prof.get("binary_column"))
    assert c3 is False                                                          # different seed = different key
    (_paths(st, d, cfg)[0] / "COMPLETE").unlink()
    _, c4 = get_or_prepare(d, CIC, cfg, st, prof.get("binary_column"))
    assert c4 is False                                                          # half-written cache is never trusted


# ---------------------------------------------------------------- the seven algorithms
@pytest.mark.parametrize("model", ALL7)
def test_every_traditional_model_trains_evaluates_and_saves(model, prep_bin, tmp_path):
    r = _run(model, prep_bin, tmp_path)
    h = r["headline"]
    assert h["accuracy"] > 0.85 and h["f1"] > 0.8 and 0 <= h["fpr"] < 0.2 and h["roc_auc"] > 0.9
    t = r["timing"]
    assert t["train_s"] >= 0 and t["latency_ms_single"] > 0 and t["throughput_samples_per_s"] > 0 and t["peak_rss_mb"] > 0
    assert r["model_info"]["size_mb"] > 0 and set(r["fixed_fpr"]) == {"0.001", "0.01"} and r["curves"]["roc"]["fpr"]
    # prediction consistency: the SAVED model reproduces the stored result exactly
    art = load_model(r["artifact_path"])
    spec = SPECS[model]
    Xte = prep_bin.X_test
    pred, score = score_rows(art["model"], Xte, art["present_classes"], 2, spec, "binary", 0)
    again = binary_metrics(prep_bin.y_test, pred, score)
    assert (again["tp"], again["fp"], again["tn"], again["fn"]) == (h["tp"], h["fp"], h["tn"], h["fn"])


@pytest.mark.parametrize("model", ["decision_tree", "logistic_regression", "xgboost", "lightgbm", "random_forest", "svm", "knn"])
def test_multiclass_runs_report_per_class_and_binary_view(model, prep_multi, tmp_path):
    r = _run(model, prep_multi, tmp_path)
    mc = r["multiclass"]
    assert set(mc["per_class"]) == set(prep_multi.classes) and mc["macro_f1"] > 0.5 and np.array(mc["confusion_matrix"]).shape == (len(prep_multi.classes),) * 2
    assert r["headline"]["fpr"] is not None and "Benign" in r["per_category"]


def test_class_absent_from_training_split_does_not_break_boosting(tmp_path):
    r = np.random.default_rng(0); n = 600
    y = r.integers(0, 2, n) * 2                                  # labels {0, 2}: class 1 never appears in train
    X = r.normal(size=(n, 5)) + y[:, None]
    prep = PreparedData(X[:400], y[:400], X[400:500], y[400:500], X[500:], y[500:], np.array(["x"] * 100), np.array(["x"] * 100),
                        ["Benign", "Missing", "Attack"], None, {}, {}, {"task": "multiclass"})
    for m in ("xgboost", "lightgbm", "decision_tree"):
        res = _run(m, prep, tmp_path)
        assert res["multiclass"]["per_class"]["Missing"]["support"] == 0 and res["multiclass"]["accuracy"] > 0.8


def test_scale_caps_are_applied_and_recorded(tmp_path):
    prep_bin = prepare_experiment(synthetic_cic(8000), CIC, PreprocessingConfig(task="binary", on_unmapped="drop"))   # test split 1600 > cap
    r = _run("svm", prep_bin, tmp_path, train_cap=1500, eval_cap=1000)
    mi = r["model_info"]
    assert mi["train_rows_used"] <= 1600 and mi["train_rows_total"] == len(prep_bin.y_train)
    assert mi["eval_rows"]["test"] < mi["eval_rows"]["test_total"] and mi["train_cap"] == 1500
    r2 = _run("svm", prep_bin, tmp_path, train_cap=1500, no_caps=True)
    assert r2["model_info"]["train_rows_used"] == len(prep_bin.y_train)          # no_caps really means full data
    assert SPECS["svm"].train_cap and SPECS["knn"].train_cap and SPECS["lightgbm"].train_cap is None


# ---------------------------------------------------------------- tuning
def _factory(spec, seed=1):
    return lambda over: spec.build({**spec.defaults, **over}, None, seed, 1)


@pytest.mark.parametrize("method", ["random", "grid"])
def test_tuning_budget_progress_and_best_params(method, prep_bin):
    spec, seen = SPECS["decision_tree"], []
    cfg = TuningConfig(method=method, n_iter=4, cv=2)
    res = run_search(spec, _factory(spec), prep_bin.X_train, prep_bin.y_train, None, cfg, 1, "binary", progress=lambda f, m: seen.append(f))
    assert res["n_candidates"] == (4 if method == "random" else 6) and res["n_fits"] == res["n_candidates"] * 2
    assert seen == sorted(seen) and seen[-1] == pytest.approx(1.0) and len(res["top"]) >= 1
    assert set(res["best_params"]) <= set(spec.random_space) | set(spec.grid_space)


def test_equal_random_budget_across_models(prep_bin):
    counts = {m: run_search(SPECS[m], _factory(SPECS[m]), prep_bin.X_train[:800], prep_bin.y_train[:800], None,
                            TuningConfig(n_iter=3, cv=2), 1, "binary")["n_candidates"] for m in ("decision_tree", "logistic_regression", "xgboost")}
    assert set(counts.values()) == {3}


def test_tuning_is_cancellable_and_scoring_adapts_to_task(prep_bin, prep_multi):
    spec = SPECS["decision_tree"]
    with pytest.raises(Cancelled):
        run_search(spec, _factory(spec), prep_bin.X_train, prep_bin.y_train, None, TuningConfig(n_iter=5, cv=2), 1, "binary", cancel=lambda: True)
    r = run_search(spec, _factory(spec), prep_multi.X_train, prep_multi.y_train, None, TuningConfig(scoring="f1", n_iter=2, cv=2), 1, "multiclass")
    assert r["scoring"] == "f1_macro"                         # 'f1' is invalid for multiclass; falls back explicitly


def test_tuning_uses_only_training_rows_and_caps_rows(prep_bin):
    spec = SPECS["svm"]
    r = run_search(spec, _factory(spec), prep_bin.X_train, prep_bin.y_train, None, TuningConfig(n_iter=2, cv=2, tuning_rows=100000), 1, "binary")
    assert r["tuning_rows"] <= min(spec.tune_cap, len(prep_bin.y_train)) + 5


def test_tuning_cache_reused(prep_bin, tmp_path):
    cfg = dict(tuning=TuningConfig(method="random", n_iter=3, cv=2))
    a = _run("decision_tree", prep_bin, tmp_path, **cfg)
    b = _run("decision_tree", prep_bin, tmp_path, **cfg)
    assert a["tuning"]["from_cache"] is False and b["tuning"]["from_cache"] is True
    assert a["tuning"]["best_params"] == b["tuning"]["best_params"]
    c = _run("decision_tree", prep_bin, tmp_path, tuning=TuningConfig(method="random", n_iter=3, cv=2, use_cache=False))
    assert c["tuning"]["from_cache"] is False


# ---------------------------------------------------------------- job runner + manager
@pytest.fixture()
def runner_env(tmp_path):
    s = Settings(data_dir=tmp_path); f = Store(s); r = JobRunner(f, s)
    yield s, f, r
    r.shutdown()


def _mk(f, name="x"):
    return em.create_experiment(f, name=name, experiment_type="closed_set", dataset_id=1, model="decision_tree", seed=1, config={}).id


def _wait(f, eid, states, t=15):
    end = time.time() + t
    while time.time() < end:
        e = f.experiment(eid)
        if e.status in states:
            return e
        time.sleep(0.05)
    raise AssertionError(f"{eid} never reached {states}")


def test_runner_success_failure_and_logs(runner_env):
    s, f, r = runner_env
    a, b = _mk(f), _mk(f)
    r.submit(a, lambda ctx: (ctx.log("info", "hello"), {"metrics": {"f1": 0.5}})[1])
    r.submit(b, lambda ctx: (_ for _ in ()).throw(ValueError("boom")))
    ea, eb = _wait(f, a, {"completed"}), _wait(f, b, {"failed"})
    assert ea.metrics == {"f1": 0.5} and ea.progress == 1.0 and ea.duration_s is not None
    assert "ValueError: boom" in eb.error
    assert any(l["msg"] == "hello" for l in em.read_logs(s, a)["lines"]) and any(l["level"] == "ERROR" for l in em.read_logs(s, b)["lines"])


def test_runner_cancel_running_and_queued(runner_env):
    s, f, r = runner_env
    gate, running = threading.Event(), threading.Event()
    def slow(ctx):
        running.set()
        while not ctx.cancelled():
            time.sleep(0.02)
        raise Cancelled()
    first, second = _mk(f), _mk(f)
    r.submit(first, slow); r.submit(second, lambda ctx: {"metrics": {}})   # max_workers=1: second waits behind first
    assert running.wait(5)
    assert r.cancel(second) and r.cancel(first)
    assert _wait(f, first, {"cancelled"}).status == "cancelled"
    assert _wait(f, second, {"cancelled"}).stage.startswith("cancelled")
    assert r.cancel("nope") is False


def test_progress_is_throttled_and_persisted(runner_env):
    s, f, r = runner_env
    eid = _mk(f)
    def job(ctx):
        for i in range(100):
            ctx.progress("work", i / 100)
        ctx.progress("final stage", 0.99)
        e = f.experiment(eid)
        assert e.stage == "final stage" and e.progress == pytest.approx(0.99)
        return {}
    r.submit(eid, job)
    assert _wait(f, eid, {"completed", "failed"}).status == "completed"


def test_restart_marks_leftover_jobs_interrupted_and_keeps_completed(tmp_path):
    s = Settings(data_dir=tmp_path); f = Store(s)
    a, b = _mk(f), _mk(f)
    em.update(f, a, status="running"); em.update(f, b, status="completed", metrics={"f1": 0.9})
    with TestClient(create_app(s)) as c:
        got = {e["id"]: e for e in c.get("/api/experiments").json()}
    assert got[a]["status"] == "interrupted" and "restarted" in got[a]["error"] and got[b]["status"] == "completed"
    assert got[b]["headline"]["f1"] == 0.9


def test_records_are_plain_files_with_relative_paths(tmp_path):
    """Results live in readable JSON files whose paths are relative, so a cloned project folder works elsewhere."""
    s = Settings(data_dir=tmp_path); f = Store(s)
    eid = _mk(f)
    em.update(f, eid, status="completed", metrics={"f1": 0.9}, artifact_path=str(s.models_dir / f"{eid}.joblib"))
    raw = json.loads((tmp_path / "results" / "experiments" / f"{eid}.json").read_text())
    assert raw["status"] == "completed" and raw["metrics"] == {"f1": 0.9} and raw["artifact_path"] == f"results/models/{eid}.joblib"
    assert "f1" in (tmp_path / "results" / "summary.csv").read_text().splitlines()[0]
    (tmp_path / "results" / "experiments" / "broken.json").write_text("{not json")   # a damaged file never stops the app
    again = Store(s).experiment(eid)
    assert again.metrics == {"f1": 0.9} and again.artifact_path == str(tmp_path / "results" / "models" / f"{eid}.joblib")


def test_old_sqlite_database_migrates_to_files(tmp_path):
    import subprocess, sys
    from pathlib import Path
    old = tmp_path / "old"; (old / "experiments").mkdir(parents=True)
    c = sqlite3.connect(old / "experiments" / "ids_platform.db")
    c.execute("CREATE TABLE datasets (id INTEGER PRIMARY KEY, name TEXT, version INTEGER, source TEXT, description TEXT, original_filename TEXT, stored_path TEXT, sha256 TEXT, size_bytes INTEGER, n_rows INTEGER, n_cols INTEGER, label_column TEXT, status TEXT, profile_json TEXT, created_at TEXT)")
    c.execute("CREATE TABLE experiments (id VARCHAR(36) PRIMARY KEY, name VARCHAR(200), experiment_type VARCHAR(40), status VARCHAR(20), dataset_id INTEGER, model_name VARCHAR(80), seed INTEGER, config_json TEXT, metrics_json TEXT, created_at DATETIME, updated_at DATETIME)")
    c.execute("INSERT INTO experiments VALUES ('old','legacy','closed_set','completed',1,'rf',1,'{}','{\"f1\":0.9}','2026-01-01','2026-01-01')"); c.commit(); c.close()
    new = tmp_path / "new"
    script = Path(__file__).resolve().parents[1] / "scripts" / "migrate_sqlite_to_files.py"
    subprocess.run([sys.executable, str(script), "--old", str(old), "--apply"], check=True, env={**__import__("os").environ, "IDS_DATA_DIR": str(new)})
    e = Store(Settings(data_dir=new)).experiment("old")
    assert e.name == "legacy" and e.metrics == {"f1": 0.9} and e.progress == 0


# ---------------------------------------------------------------- API end to end
def _api_ds(client, n=2000):
    r = client.post("/api/datasets", files={"file": ("c.csv", io.BytesIO(csv_bytes(synthetic_cic(n))), "text/csv")}, data={"name": "cic"})
    assert r.status_code == 201
    return r.json()["id"]


def _api_wait(client, ids, t=90):
    end = time.time() + t
    while time.time() < end:
        rows = [client.get(f"/api/experiments/{i}").json() for i in ids]
        if all(r["status"] in ("completed", "failed", "cancelled") for r in rows):
            return rows
        time.sleep(0.2)
    raise AssertionError("experiments did not finish")


def test_catalog_lists_all_seven_with_scale_policy(client):
    cat = client.get("/api/models/catalog").json()
    assert {a["key"] for a in cat["algorithms"]} == set(ALL7)
    by = {a["key"]: a for a in cat["algorithms"]}
    assert by["svm"]["train_cap"] and by["knn"]["eval_cap"] and by["lightgbm"]["train_cap"] is None
    assert [b["key"] for b in cat["data_budgets"]] == ["quick", "standard", "full"] and cat["data_budgets"][2]["max_rows"] is None
    assert client.get("/api/models/hardware").json()["cpu_logical"] >= 1


def test_run_batch_compare_reproduce_export_delete(client):
    ds = _api_ds(client)
    body = {"dataset_id": ds, "models": ["decision_tree", "logistic_regression"], "tuning": {"method": "random", "n_iter": 2, "cv": 2},
            "preprocessing": {"task": "binary", "on_unmapped": "drop", "seed": 3, "selection": "mutual_info", "n_features": 8}}
    r = client.post("/api/experiments", json=body)
    assert r.status_code == 201 and [e["status"] for e in r.json()] == ["queued", "queued"]
    ids = [e["id"] for e in r.json()]
    a, b = _api_wait(client, ids)
    assert a["status"] == b["status"] == "completed", (a["error"], b["error"])
    assert a["headline"]["f1"] > 0.8 and a["metrics"]["timing"]["train_s"] >= 0 and a["metrics"]["tuning"]["best_params"]
    assert a["meta"]["prepared_from_cache"] is False and b["meta"]["prepared_from_cache"] is True      # shared matrices
    assert a["meta"]["hardware"]["cpu_logical"] >= 1 and a["meta"]["dataset"]["sha256"] and a["config"]["preprocessing"]["seed"] == 3
    assert a["meta"]["preprocessing_report"]["leakage_audit"]["val_test_rows_seen_during_fit"] == 0
    from pathlib import Path
    assert Path(a["artifact_path"]).exists()
    logs = client.get(f"/api/experiments/{a['id']}/logs").json()
    assert any("completed" in l["msg"] for l in logs["lines"]) and client.get(f"/api/experiments/{a['id']}/logs?after={logs['next']}").json()["lines"] == []

    cmp = client.get(f"/api/experiments/compare?ids={a['id']},{b['id']}").json()
    assert {c["model"] for c in cmp} == {"decision_tree", "logistic_regression"} and cmp[0]["summary"]["train_s"] is not None
    s = client.get("/api/experiments/summary").json()
    assert s["experiments_completed"] == 2 and s["best_model"]["f1"] == max(a["headline"]["f1"], b["headline"]["f1"]) and s["models_trained"] == 2

    rep = client.post(f"/api/experiments/{a['id']}/reproduce")
    assert rep.status_code == 201 and rep.json()["parent_id"] == a["id"]
    (again,) = _api_wait(client, [rep.json()["id"]])
    assert again["status"] == "completed" and again["metrics"]["tuning"]["from_cache"] is False
    assert again["headline"]["f1"] == pytest.approx(a["headline"]["f1"]) and again["headline"]["fpr"] == pytest.approx(a["headline"]["fpr"])

    ex = client.get(f"/api/experiments/{a['id']}/export")
    assert "attachment" in ex.headers["content-disposition"] and ex.json()["id"] == a["id"]
    assert client.delete(f"/api/experiments/{b['id']}").status_code == 204
    assert client.get(f"/api/experiments/{b['id']}").status_code == 404 and not Path(b["artifact_path"]).exists()


def test_multiclass_experiment_over_api(client):
    ds = _api_ds(client)
    r = client.post("/api/experiments", json={"dataset_id": ds, "models": ["lightgbm"], "tuning": {"method": "none"},
                                              "preprocessing": {"task": "multiclass", "on_unmapped": "drop"}})
    (e,) = _api_wait(client, [r.json()[0]["id"]])
    assert e["status"] == "completed" and e["metrics"]["multiclass"]["macro_f1"] > 0.5 and "DDoS" in e["metrics"]["multiclass"]["per_class"]


def test_api_validation_and_state_errors(client):
    ds = _api_ds(client)
    assert client.post("/api/experiments", json={"dataset_id": ds, "models": ["nope"]}).status_code == 422
    assert client.post("/api/experiments", json={"dataset_id": 999, "models": ["svm"]}).status_code == 404
    assert client.post("/api/experiments", json={"dataset_id": ds, "models": []}).status_code == 422
    assert client.post("/api/experiments", json={"dataset_id": ds, "models": ["svm"], "preprocessing": {"test_size": 0.45, "val_size": 0.4}}).status_code == 422
    r = client.post("/api/experiments", json={"dataset_id": ds, "models": ["decision_tree"], "tuning": {"method": "none"}, "preprocessing": {"on_unmapped": "drop"}})
    (e,) = _api_wait(client, [r.json()[0]["id"]])
    assert client.post(f"/api/experiments/{e['id']}/cancel").status_code == 409
    assert client.get("/api/experiments/zzz").status_code == 404


def test_failed_experiment_is_recorded_with_reason(client):
    df = synthetic_cic(1500); df.loc[0, " Label"] = "Mystery"
    r = client.post("/api/datasets", files={"file": ("m.csv", io.BytesIO(csv_bytes(df)), "text/csv")}, data={"name": "m"})
    out = client.post("/api/experiments", json={"dataset_id": r.json()["id"], "models": ["decision_tree"], "tuning": {"method": "none"}})  # on_unmapped=error
    (e,) = _api_wait(client, [out.json()[0]["id"]])
    assert e["status"] == "failed" and "Mystery" in e["error"]


def test_best_fpr_ignores_models_that_detect_nothing(client):
    st = client.app.state.store
    st.add_experiment(Experiment(name="lazy", status="completed", model_name="a", metrics={"f1": 0.1, "fpr": 0.0, "recall": 0.0}))
    st.add_experiment(Experiment(name="real", status="completed", model_name="b", metrics={"f1": 0.9, "fpr": 0.02, "recall": 0.95}))
    s = client.get("/api/experiments/summary").json()
    assert s["best_fpr"] == 0.02 and s["best_fpr_model"] == "b" and s["best_model"]["name"] == "b"


def test_ram_estimate_scales_with_rows_and_flags_fit(client):
    ds = _api_ds(client)
    a = client.get(f"/api/models/estimate?dataset_id={ds}").json()
    b = client.get(f"/api/models/estimate?dataset_id={ds}&max_rows=1000").json()
    assert a["rows_total"] == 2000 and b["rows_used"] == 1000 and 0 < b["estimated_peak_ram_gb"] <= a["estimated_peak_ram_gb"]
    assert a["fits"] is True and client.get("/api/models/estimate?dataset_id=99").status_code == 404


def test_deleting_a_dataset_removes_its_large_caches_but_keeps_experiments(client):
    ds = _api_ds(client)
    r = client.post("/api/experiments", json={"dataset_id": ds, "models": ["decision_tree"], "tuning": {"method": "none"}, "preprocessing": {"on_unmapped": "drop"}})
    (e,) = _api_wait(client, [r.json()[0]["id"]])
    art = client.app.state.settings.artifacts_dir
    assert list((art / "cache").glob(f"ds{ds}_*")) and list((art / "prepared").glob(f"ds{ds}_*"))
    assert client.delete(f"/api/datasets/{ds}").status_code == 204
    assert not list((art / "cache").glob(f"ds{ds}_*")) and not list((art / "prepared").glob(f"ds{ds}_*"))
    assert list(client.app.state.settings.pipelines_dir.glob(f"ds{ds}_*"))   # fitted pipeline is a result: kept with the model
    assert client.get(f"/api/experiments/{e['id']}").json()["status"] == "completed"       # results are kept

"""Small synthetic records for testing the archive, comparisons and downloads."""
import csv
import io
import json
import os

import pytest

from app.core.store import Dataset, Experiment, Store
from app.services.benchmark import benchmark


def completed(db, kind="hybrid", **kw):
    return db.add_experiment(Experiment(experiment_type=kind, status="completed", **kw))


def hybrid(db):
    return completed(db, model_name="hybrid", dataset_id=1, family="hybrid", seed=42,
                     config={"base_type": "loaco", "preprocessing": {"task": "binary", "withheld_categories": ["Botnet"]},
                             "supervised": {"model": "xgboost"}, "anomaly": {"model": "autoencoder"}},
                     metrics={"f1": .71, "headline_variant": "rule_based@0.01", "unseen_detection_rate": .15})


def test_direct_completion_refreshes_summary(client):
    db = client.app.state.store
    first = db.add_experiment(Experiment())
    db.update_experiment(first.id, status="completed")
    db.add_experiment(Experiment())
    h = hybrid(db)

    def rows():
        with (db.root / "summary.csv").open(newline="") as f:
            return list(csv.DictReader(f))

    assert [r["experiment_id"] for r in rows()] == [first.id, h.id]
    assert rows()[-1]["withheld"] == "Botnet" and rows()[-1]["unseen_detection_rate"] == "0.15"
    db.delete_experiment(h.id)
    replacement = hybrid(db)
    assert [r["experiment_id"] for r in rows()] == [first.id, replacement.id]
    assert Store(db.settings).experiment(replacement.id).metrics["f1"] == .71


@pytest.mark.skipif(os.name != "nt", reason="Windows file sharing")
def test_transient_file_lock(client, monkeypatch):
    db = client.app.state.store
    replace, attempts = os.replace, []

    def retry_once(src, dst):
        attempts.append(dst)
        if len(attempts) == 1:
            raise PermissionError("reader still has file open")
        return replace(src, dst)

    monkeypatch.setattr(os, "replace", retry_once)
    h = hybrid(db)
    assert attempts[0] == attempts[1]
    assert Store(db.settings).experiment(h.id).status == "completed"


def test_hybrid_record_is_analysis(client):
    db = client.app.state.store
    db.add_dataset(Dataset(name="Synthetic"))
    h = hybrid(db)
    assert client.get("/api/research/hybrids").json() == [
        {"dataset": "Synthetic v1", "id": h.id, "protocol": "loaco", "seed": 42,
         "target": "Synthetic v1", "withheld": "Botnet"}]
    url = "/api/experiments/" + h.id
    assert client.get(url).json()["metrics"] == h.metrics
    assert client.post(url + "/reproduce").status_code == 409
    assert client.get("/api/experiments/summary").json()["models_trained"] == 0
    assert len(db.experiments()) == 1


def tree(db, seed, model, value, key=None, tuning=8, sha="abc", reliable=True):
    return completed(db, "closed_set", seed=seed, model_name=model, dataset_id=1,
                     config={"preprocessing": {"task": "binary", "seed": seed},
                             "run": {"model": model, "tuning": {"n_iter": tuning, "use_cache": seed == 42}}},
                     meta={"dataset": {"sha256": sha}, "prepared_data_key": key or str(seed)},
                     metrics={"f1": value, "fpr": .02, "n": 50, "fixed_fpr": {"0.01": {
                         "test_tpr": .82, "reliable": reliable}}}, artifact_path="tree.joblib")


def test_pairing_drops_mismatched_repeats_and_deduplicates(client):
    db = client.app.state.store
    for seed in (42, 1, 2, 3, 4, 5):
        tree(db, seed, "xgboost", .7)
    tree(db, 42, "lightgbm", .72)
    tree(db, 1, "lightgbm", .75, reliable=False)
    newest = tree(db, 1, "xgboost", .8)
    tree(db, 2, "lightgbm", .95, key="other")
    tree(db, 3, "lightgbm", .95, tuning=12)
    tree(db, 4, "lightgbm", .95, sha="changed")
    result, = client.get("/api/research/benchmark").json()
    assert [r["seed"] for r in result["rows"]] == [1, 42]
    assert result["rows"][0]["a"]["id"] == newest.id
    stats = result["metrics"]
    assert stats["f1"]["a"]["mean"] == .75
    assert stats["f1"]["test"]["p_holm"] >= stats["f1"]["test"]["p"]
    assert stats["fpr"]["test"]["p"] == 1
    assert stats["tpr_1pct"]["a"]["n"] == 1
    assert stats["tpr_1pct"]["test"] is None


def test_saved_outputs_are_bound_to_exact_runs(client):
    db = client.app.state.store
    a = tree(db, 42, "xgboost", .82)
    b = tree(db, 42, "lightgbm", .78)
    (db.root / "mcnemar.json").write_text(json.dumps([{"a": a.id, "b": b.id, "p": .15}]))
    (db.root / "tree_shap.json").write_text(json.dumps([{"id": a.id}]))
    assert benchmark(db)[0]["rows"][0]["mcnemar"]["p_holm"] == .15
    assert client.get("/api/research/explanations").json() == [{"id": a.id}]
    tree(db, 42, "xgboost", .71)
    assert benchmark(db)[0]["rows"][0]["mcnemar"] is None
    assert client.get("/api/research/explanations").json() == []


def test_reports_use_target_scores_and_only_completed_runs(client):
    db = client.app.state.store
    db.add_dataset(Dataset(name=" =untrusted"))
    db.add_dataset(Dataset(name="Target"))
    db.add_experiment(Experiment())
    h = hybrid(db)
    cross = completed(db, "cross_dataset", dataset_id=1, config={"test_dataset_id": 2},
                      metrics={"f1": .89, "cross": {"cross_dataset": {"f1": .23, "fpr": .31}}})
    completed(db, "cross_dataset", dataset_id=1, config={"test_dataset_id": 2}, metrics={"f1": .91})
    hc = completed(db, dataset_id=1, config={"base_type": "cross_dataset", "test_dataset_id": 2}, metrics={"f1": .13})
    url = "/api/research/reports"
    assert client.get(url).json() == {"hybrid": 2, "cross_dataset": 2}
    r = client.get(url + "/csv")
    assert "attachment" in r.headers["content-disposition"]
    rows = {r["experiment_id"]: r for r in csv.DictReader(io.StringIO(r.content.decode("utf-8-sig")))}
    assert len(rows) == 4 and rows[h.id]["train_dataset"].startswith("'")
    assert rows[cross.id]["test_dataset"] == "Target v1" and rows[cross.id]["f1"] == "0.23"
    assert rows[hc.id]["f1"] == "0.13" and sum(not row["f1"] for row in rows.values()) == 1
    assert rows[h.id]["operating_point"] == "rule_based@0.01"
    assert len(client.get(url + "/csv?kind=hybrid").text.splitlines()) == 3
    pdf = client.get(url + "/pdf")
    assert pdf.headers["content-type"] == "application/pdf" and pdf.content.startswith(b"%PDF-")
    assert client.get(url + "/pdf?kind=loaco").status_code == 404
    assert client.get(url + "/csv?kind=unknown").status_code == 422


def test_reproduction_restores_missing_upload_without_new_dataset(client, upload):
    first = upload().json()
    db = client.app.state.store
    from pathlib import Path
    Path(db.dataset(first["id"]).stored_path).unlink()
    assert not client.get("/api/datasets").json()[0]["file_available"]
    restored = upload(filename="renamed.csv").json()
    assert restored["id"] == first["id"] and restored["file_available"]
    assert len(db.datasets()) == 1
    assert client.get(f"/api/datasets/{first['id']}/preview").status_code == 200
    assert upload(filename="renamed.csv").status_code == 409

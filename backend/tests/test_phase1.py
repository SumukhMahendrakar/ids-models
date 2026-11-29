import io

import numpy as np
import pandas as pd

from app.core.config import Settings
from app.data.dataset_mapping import detect_label_columns
from app.data.ingestion import sanitize_filename
from app.data.validation import profile_csv
from app.main import create_app
from fastapi.testclient import TestClient
from tests.conftest import csv_bytes, synthetic_cic_like


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_label_detection_unsw_prefers_category():
    d = detect_label_columns(["id", "dur", "attack_cat", "label"])
    assert d == {"label_column": "attack_cat", "binary_column": "label"}
    assert detect_label_columns(["a", " Label"])["label_column"] == " Label"


def test_sanitize_blocks_traversal():
    assert sanitize_filename("../../etc/passwd") == "passwd"


def test_profile_counts(tmp_path):
    p = tmp_path / "x.csv"
    p.write_bytes(csv_bytes(synthetic_cic_like()))
    prof = profile_csv(p, chunk_rows=100)  # force multiple chunks to exercise aggregation
    assert prof["n_rows"] == 302 and prof["label_column"] == "Label"
    assert prof["inf_total"] == 1 and prof["missing_total"] == 1
    assert prof["duplicates"] >= 2
    assert "Const" in prof["constant_features"]
    cols = {c["name"]: c for c in prof["columns"]}
    assert cols["Flow Duration"]["negative"] == 1 and cols["Protocol"]["kind"] == "categorical"
    assert sum(prof["class_distribution"].values()) == 302
    assert any("whitespace" in w for w in prof["warnings"])


def test_upload_list_detail_preview(upload, client):
    r = upload(name="CIC-IDS2017-sample", source="synthetic")
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["version"] == 1 and body["n_rows"] == 302 and body["label_column"] == "Label"
    did = body["id"]
    assert len(client.get("/api/datasets").json()) == 1
    detail = client.get(f"/api/datasets/{did}").json()
    assert detail["profile"]["class_distribution"]["BENIGN"] > 0
    prev = client.get(f"/api/datasets/{did}/preview?rows=5").json()
    assert prev["columns"][0] == "Flow Duration" and len(prev["rows"]) == 5
    bytes_col = prev["columns"].index("Flow Bytes/s")
    assert prev["rows"][0][bytes_col] is None and prev["rows"][1][bytes_col] is None  # inf and NaN -> null


def test_duplicate_upload_rejected_and_versioning(upload):
    assert upload(name="d").status_code == 201
    assert upload(name="d").status_code == 409            # identical content
    other = synthetic_cic_like(seed=1)
    r = upload(other, name="d")                           # same name, new content -> v2
    assert r.status_code == 201 and r.json()["version"] == 2


def test_bad_uploads(client, upload):
    assert upload(filename="x.exe").status_code == 422
    r = client.post("/api/datasets", files={"file": ("e.csv", io.BytesIO(b""), "text/csv")})
    assert r.status_code == 422
    r = client.post("/api/datasets", files={"file": ("h.csv", io.BytesIO(b"a,b\n"), "text/csv")})
    assert r.status_code == 422                           # header only
    assert list((client.tmp_path / "datasets").glob("*.csv")) == []  # failed files are not kept


def test_delete_and_404(upload, client):
    did = upload().json()["id"]
    assert client.delete(f"/api/datasets/{did}").status_code == 204
    assert client.get(f"/api/datasets/{did}").status_code == 404


def test_persistence_across_restart(tmp_path):
    s = Settings(data_dir=tmp_path)
    with TestClient(create_app(s)) as c1:
        c1.post("/api/datasets", files={"file": ("a.csv", io.BytesIO(csv_bytes(synthetic_cic_like())), "text/csv")})
    with TestClient(create_app(s)) as c2:
        assert len(c2.get("/api/datasets").json()) == 1


def test_summary_empty_has_no_fabricated_values(client, upload):
    upload()
    s = client.get("/api/experiments/summary").json()
    assert s["datasets_loaded"] == 1 and s["experiments_completed"] == 0
    assert s["best_model"] is None and s["best_fpr"] is None and s["unseen_detection_rate"] is None


def test_summary_derives_from_persisted_rows(client):
    import json
    from app.core.database import Experiment
    sf = client.app.state.session_factory
    with sf() as db:
        db.add(Experiment(name="e1", experiment_type="closed_set", status="completed", model_name="rf",
                          metrics_json=json.dumps({"f1": 0.9, "fpr": 0.02, "recall": 0.95})))
        db.add(Experiment(name="e2", experiment_type="closed_set", status="completed", model_name="xgb",
                          metrics_json=json.dumps({"f1": 0.95, "fpr": 0.01, "recall": 0.97})))
        db.commit()
    s = client.get("/api/experiments/summary").json()
    assert s["best_model"]["name"] == "xgb" and s["best_fpr"] == 0.01 and s["models_trained"] == 2

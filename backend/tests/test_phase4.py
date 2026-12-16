import io
import json
import time
from dataclasses import replace

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from app.core.config import Settings
from app.data.dataset_mapping import CIC
from app.data.preprocessing import PreparedData, PreprocessingConfig, prepare_experiment
from app.evaluation.metrics import binary_metrics
from app.models.deep_learning.architectures import build_model, count_params
from app.models.deep_learning.config import DeepConfig, DeepRunConfig
from app.models.deep_learning.registry import DEEP_SPECS, build_config, sample_params
from app.training.checkpoint_manager import CheckpointManager, CheckpointMismatch, checkpoint_dir
from app.training.deep_trainer import (compute_feature_order, epoch_indices, load_deep_model, resolve_device, train_and_evaluate_deep)
from app.training.hyperparameter_tuning import Cancelled, TuningConfig
from tests.conftest import csv_bytes
from tests.synth import synthetic_cic

ARCHS = list(DEEP_SPECS)
SUPERVISED = [a for a in ARCHS if a != "autoencoder"]


@pytest.fixture(scope="module")
def prep_b():
    return prepare_experiment(synthetic_cic(2000), CIC, PreprocessingConfig(task="binary", on_unmapped="drop"))


@pytest.fixture(scope="module")
def prep_m():
    return prepare_experiment(synthetic_cic(2000), CIC, PreprocessingConfig(task="multiclass", on_unmapped="drop"))


def _run(arch, prep, tmp, eid=None, seed=1, resume=False, cancel=None, progress=None, tuning=None, **params):
    p = {"epochs": 3, "batch_size": 128, "rows_per_epoch": None, **params}
    run = DeepRunConfig(model=arch, params=p, tuning=tuning or TuningConfig(method="none"), n_jobs=1)
    return train_and_evaluate_deep(run, prep, seed, eid or f"{arch}-{seed}-{len(str(p))}", Settings(data_dir=tmp), "key",
                                   cancel=cancel, progress=progress, resume=resume)


# ---------------------------------------------------------------- architectures + config
@pytest.mark.parametrize("F", [3, 5, 13, 67])
@pytest.mark.parametrize("arch", ARCHS)
def test_architectures_handle_awkward_feature_counts(arch, F):
    m = build_model(build_config(arch), F, 2).eval()
    out = m(torch.randn(16, F))
    assert out.shape == ((16, F) if arch == "autoencoder" else (16, 2)) and torch.isfinite(out).all() and count_params(m) > 0


def test_recurrent_models_pad_features_into_chunks():
    m = build_model(build_config("lstm", {"seq_chunk": 8}), 13, 2)
    assert m.pad == 3 and (13 + m.pad) // 8 == 2                       # 13 features -> 2 steps of 8 (3 zeros of padding)
    assert build_model(build_config("gru", {"seq_chunk": 1}), 13, 2).pad == 0   # one feature per step


def test_config_validation_and_defaults():
    for bad in ({"optimizer": "foo"}, {"epochs": 0}, {"hidden_dims": []}, {"hidden_dims": [64, -1]}, {"dropout": 1.0}, {"lr": 0}):
        with pytest.raises(ValidationError):
            build_config("mlp", bad)
    with pytest.raises(ValidationError):
        build_config("cnn1d", {"conv_channels": []})
    assert build_config("mlp", {"lr": 0.01}).lr == 0.01 and build_config("autoencoder").threshold_percentile == 99.0
    assert set(DEEP_SPECS) == {"mlp", "cnn1d", "lstm", "gru", "cnn_lstm", "autoencoder"}
    assert [a for a in ARCHS if DEEP_SPECS[a].unsupervised] == ["autoencoder"]


def test_search_space_samples_are_valid_for_every_architecture():
    rng = np.random.default_rng(0)
    for a in ARCHS:
        for _ in range(10):
            build_config(a, sample_params(a, rng))                       # must validate


# ---------------------------------------------------------------- training
@pytest.mark.parametrize("opt,sched", [("adam", "plateau"), ("adamw", "cosine"), ("sgd", "step"), ("rmsprop", "none")])
def test_optimizer_and_scheduler_choices_all_train(opt, sched, prep_b, tmp_path):
    r = _run("mlp", prep_b, tmp_path, optimizer=opt, scheduler=sched, epochs=2, lr=0.01)
    assert r["convergence"]["epochs_run"] == 2 and r["headline"]["accuracy"] > 0.7


@pytest.mark.parametrize("arch", ARCHS)
def test_every_architecture_trains_and_reports_same_schema_as_traditional(arch, prep_b, tmp_path):
    r = _run(arch, prep_b, tmp_path, epochs=4)
    h = r["headline"]
    if arch == "autoencoder":   # a 99th-percentile threshold on ~120 benign validation rows is conservative by design: judge it by AUC
        assert h["roc_auc"] > 0.85 and 0 <= h["fpr"] < 0.1
    else:
        assert h["f1"] > 0.85 and h["roc_auc"] > 0.9 and 0 <= h["fpr"] < 0.2
    assert set(r["fixed_fpr"]) == {"0.001", "0.01"} and r["curves"]["roc"]["fpr"] and "Benign" in r["per_category"]
    hist = r["history"]
    assert [e["epoch"] for e in hist] == list(range(1, len(hist) + 1)) and all(np.isfinite(e["train_loss"]) and np.isfinite(e["val_loss"]) for e in hist)
    if arch != "autoencoder":
        assert hist[-1]["train_loss"] < hist[0]["train_loss"] and hist[-1]["val_f1"] is not None
    t, mi = r["timing"], r["model_info"]
    assert t["train_s"] > 0 and t["latency_ms_single"] > 0 and t["throughput_samples_per_s"] > 0
    gpu = torch.cuda.is_available()        # device 'auto' uses the GPU when present (Phase 5: tested on an RTX 4060 too)
    assert mi["device"].startswith("cuda" if gpu else "cpu") and ((t["gpu_peak_mb"] or 0) > 0 if gpu else t["gpu_peak_mb"] is None)
    assert mi["n_parameters"] > 0 and mi["size_mb"] > 0 and r["artifact_path"].endswith(".pt")


@pytest.mark.parametrize("arch", ["mlp", "cnn1d", "gru"])
def test_multiclass_deep_models_report_per_class(arch, prep_m, tmp_path):
    r = _run(arch, prep_m, tmp_path, epochs=4)
    mc = r["multiclass"]
    assert set(mc["per_class"]) == set(prep_m.classes) and mc["macro_f1"] > 0.5 and r["headline"]["fpr"] is not None


def test_equal_seed_is_deterministic_and_different_seed_differs(prep_b, tmp_path):
    a, b, c = (_run("mlp", prep_b, tmp_path, eid=e, seed=s) for e, s in (("d1", 3), ("d2", 3), ("d3", 4)))
    assert [e["val_loss"] for e in a["history"]] == pytest.approx([e["val_loss"] for e in b["history"]], abs=1e-7)
    assert a["headline"]["f1"] == b["headline"]["f1"]
    assert [e["val_loss"] for e in a["history"]] != pytest.approx([e["val_loss"] for e in c["history"]], abs=1e-7)


def test_class_absent_from_training_split(tmp_path):
    r = np.random.default_rng(0); n = 800
    y = r.integers(0, 2, n) * 2
    X = (r.normal(size=(n, 6)) + y[:, None]).astype("float32")
    prep = PreparedData(X[:500], y[:500], X[500:650], y[500:650], X[650:], y[650:], np.array(["x"] * 150), np.array(["x"] * 150),
                        ["Benign", "Missing", "Attack"], None, {}, {}, {"task": "multiclass"})
    res = _run("mlp", prep, tmp_path, epochs=6)
    assert res["multiclass"]["per_class"]["Missing"]["support"] == 0 and res["multiclass"]["accuracy"] > 0.8


# ---------------------------------------------------------------- early stopping, scheduling
def test_early_stopping_restores_best_weights(prep_b, tmp_path):
    r = _run("mlp", prep_b, tmp_path, eid="es", epochs=30, patience=2, min_delta=10.0)        # only epoch 1 can 'improve'
    c = r["convergence"]
    assert c["stopped_early"] and c["epochs_run"] == 3 and c["best_epoch"] == 1 and c["max_epochs"] == 30
    best = CheckpointManager(checkpoint_dir(Settings(data_dir=tmp_path), "es")).load_best()
    final = load_deep_model(r["artifact_path"]).module.state_dict()
    assert best["epoch"] == 1 and all(torch.equal(final[k], v) for k, v in best["state_dict"].items())   # final == best, not last


def test_learning_rate_schedulers_change_lr(prep_b, tmp_path):
    p = _run("mlp", prep_b, tmp_path, eid="sp", epochs=6, patience=20, min_delta=10.0, scheduler="plateau", lr_patience=1, lr_factor=0.5)
    lrs = [e["lr"] for e in p["history"]]
    assert lrs == sorted(lrs, reverse=True) and lrs[-1] < lrs[0]
    c = _run("mlp", prep_b, tmp_path, eid="sc", epochs=6, patience=20, scheduler="cosine")
    cl = [e["lr"] for e in c["history"]]
    assert cl[0] > cl[-1] and cl == sorted(cl, reverse=True)
    s = _run("mlp", prep_b, tmp_path, eid="ss", epochs=6, patience=20, scheduler="step", step_size=2, lr_factor=0.1)
    sl = [e["lr"] for e in s["history"]]
    assert sl[0] == sl[1] and sl[2] == pytest.approx(sl[0] * 0.1) and sl[4] == pytest.approx(sl[0] * 0.01)
    assert {e["lr"] for e in _run("mlp", prep_b, tmp_path, eid="sn", epochs=3, scheduler="none")["history"]} == {1e-3}


def test_rows_per_epoch_cycles_through_every_row_once():
    n, rpe = 1000, 300
    chunks = [epoch_indices(n, rpe, e, seed=5) for e in range(4)]
    allr = np.concatenate(chunks)
    assert sorted(allr.tolist()) == list(range(n)) and [len(c) for c in chunks] == [300, 300, 300, 100]
    assert not np.array_equal(np.concatenate([epoch_indices(n, rpe, e, 5) for e in range(4, 8)]), allr)   # next cycle reshuffles
    assert np.array_equal(epoch_indices(n, rpe, 2, 5), chunks[2])                                           # stateless = resumable
    assert sorted(epoch_indices(n, None, 0, 5).tolist()) == list(range(n)) and len(epoch_indices(n, 5000, 0, 5)) == n


# ---------------------------------------------------------------- checkpointing and resume (spec 6 / directive 8)
def _cancel_after(n_epochs):
    flag = {"n": 0}
    def progress(stage, frac):
        if f"epoch {n_epochs}/" in stage:
            flag["n"] = n_epochs
    return (lambda: flag["n"] >= n_epochs), progress


def test_resume_after_interruption_is_exact(prep_b, tmp_path):
    kw = dict(epochs=6, patience=20, scheduler="plateau", dropout=0.3)            # dropout => RNG state must be restored too
    straight = _run("mlp", prep_b, tmp_path / "a", eid="x", **kw)
    cancel, progress = _cancel_after(3)
    with pytest.raises(Cancelled):
        _run("mlp", prep_b, tmp_path / "b", eid="x", cancel=cancel, progress=progress, **kw)
    mgr = CheckpointManager(checkpoint_dir(Settings(data_dir=tmp_path / "b"), "x"))
    assert mgr.last_epoch() == 3                                                    # epoch 3 was safely written before stopping
    resumed = _run("mlp", prep_b, tmp_path / "b", eid="x", resume=True, **kw)
    assert resumed["convergence"]["resumed_from_epoch"] == 3 and [e["epoch"] for e in resumed["history"]] == [1, 2, 3, 4, 5, 6]
    assert [e["val_loss"] for e in resumed["history"]] == pytest.approx([e["val_loss"] for e in straight["history"]], abs=1e-6)
    assert [e["train_loss"] for e in resumed["history"]] == pytest.approx([e["train_loss"] for e in straight["history"]], abs=1e-6)
    assert resumed["headline"]["f1"] == straight["headline"]["f1"] and resumed["headline"]["fpr"] == straight["headline"]["fpr"]


def test_resume_rejects_changed_configuration_and_fresh_run_clears_old_checkpoint(prep_b, tmp_path):
    cancel, progress = _cancel_after(2)
    with pytest.raises(Cancelled):
        _run("mlp", prep_b, tmp_path, eid="m", cancel=cancel, progress=progress, epochs=5, lr=1e-3)
    with pytest.raises(CheckpointMismatch):
        _run("mlp", prep_b, tmp_path, eid="m", resume=True, epochs=5, lr=5e-3)
    mgr = CheckpointManager(checkpoint_dir(Settings(data_dir=tmp_path), "m"))
    assert mgr.exists()
    r = _run("mlp", prep_b, tmp_path, eid="m", resume=False, epochs=2)              # fresh start: must not inherit epochs 1-2
    assert r["convergence"]["resumed_from_epoch"] is None and r["convergence"]["epochs_run"] == 2


def test_resume_of_a_finished_checkpoint_skips_training(prep_b, tmp_path):
    a = _run("mlp", prep_b, tmp_path, eid="f", epochs=3)
    b = _run("mlp", prep_b, tmp_path, eid="f", epochs=3, resume=True)               # e.g. the job died during evaluation
    assert b["convergence"]["epochs_run"] == 3 and b["headline"]["f1"] == a["headline"]["f1"]


def test_cancel_inside_an_epoch_stops_without_corrupting_checkpoints(prep_b, tmp_path):
    with pytest.raises(Cancelled):
        _run("mlp", prep_b, tmp_path, eid="c", cancel=lambda: True, epochs=3)
    assert CheckpointManager(checkpoint_dir(Settings(data_dir=tmp_path), "c")).last_epoch() is None   # no epoch finished, nothing half-written
    assert not list(checkpoint_dir(Settings(data_dir=tmp_path), "c").glob("*.tmp"))


# ---------------------------------------------------------------- feature ordering (documented, leakage-safe)
def test_feature_order_ranks_informative_features_first_and_only_uses_train():
    r = np.random.default_rng(0)
    X = r.normal(size=(3000, 12)).astype("float32"); y = (X[:, 7] + 0.1 * r.normal(size=3000) > 0).astype(int)
    cfg = build_config("lstm")
    order = compute_feature_order(X, y, cfg, seed=1)
    assert sorted(order.tolist()) == list(range(12)) and order[0] == 7
    assert np.array_equal(order, compute_feature_order(X.copy(), y.copy(), cfg, seed=1))                 # deterministic
    assert np.array_equal(compute_feature_order(X, y, build_config("lstm", {"feature_order": "pipeline"}), 1), np.arange(12))
    assert np.array_equal(compute_feature_order(X, y, build_config("mlp", {"feature_order": "mi_desc"}), 1), np.arange(12))   # irrelevant for MLP


def test_corrupting_the_test_split_changes_nothing_that_was_learned(prep_b, tmp_path):
    corrupted = replace(prep_b, X_test=np.random.default_rng(0).normal(0, 1e4, prep_b.X_test.shape).astype("float32"))
    a = _run("gru", prep_b, tmp_path / "a", eid="g", epochs=3)
    b = _run("gru", corrupted, tmp_path / "b", eid="g", epochs=3)
    assert [e["val_loss"] for e in a["history"]] == [e["val_loss"] for e in b["history"]]
    ma, mb = load_deep_model(a["artifact_path"]), load_deep_model(b["artifact_path"])
    assert np.array_equal(ma.order, mb.order) and all(torch.equal(p, q) for p, q in zip(ma.module.parameters(), mb.module.parameters()))
    assert a["headline"]["f1"] != b["headline"]["f1"] or a["headline"]["fpr"] != b["headline"]["fpr"]    # test really was different


# ---------------------------------------------------------------- autoencoder = benign-only anomaly detector
def test_autoencoder_trains_on_benign_rows_only(prep_b, tmp_path):
    y = prep_b.y_train
    Xg = prep_b.X_train.copy()
    Xg[y == 1] = np.random.default_rng(1).normal(0, 1e3, Xg[y == 1].shape).astype("float32")   # destroy ATTACK rows only
    a = _run("autoencoder", prep_b, tmp_path / "a", eid="ae", epochs=4)
    b = _run("autoencoder", replace(prep_b, X_train=Xg), tmp_path / "b", eid="ae", epochs=4)
    assert a["model_info"]["train_rows_used"] == int((y == 0).sum())                              # only benign rows were used
    assert [e["train_loss"] for e in a["history"]] == [e["train_loss"] for e in b["history"]]    # attack rows had zero influence
    assert [e["val_loss"] for e in a["history"]] == [e["val_loss"] for e in b["history"]]
    assert a["model_info"]["unsupervised"] and a["headline"]["roc_auc"] > 0.85


def test_autoencoder_threshold_is_a_percentile_of_benign_validation_error(prep_b, tmp_path):
    r = _run("autoencoder", prep_b, tmp_path, epochs=4, threshold_percentile=95.0)
    m = load_deep_model(r["artifact_path"])
    errs = m.anomaly_score(prep_b.X_val[prep_b.y_val == 0])
    assert m.threshold == pytest.approx(float(np.percentile(errs, 95.0)), rel=1e-5)
    assert (errs > m.threshold).mean() <= 0.07                                      # ~5% of benign validation flagged by construction
    assert m.anomaly_score(prep_b.X_test[prep_b.y_test == 1]).mean() > m.anomaly_score(prep_b.X_test[prep_b.y_test == 0]).mean()
    assert "95.0th percentile" in r["model_info"]["threshold_rule"]


def test_autoencoder_rejects_multiclass(prep_m, tmp_path):
    with pytest.raises(ValueError, match="binary"):
        _run("autoencoder", prep_m, tmp_path)


# ---------------------------------------------------------------- persistence + devices
@pytest.mark.parametrize("arch", ["mlp", "gru", "cnn_lstm", "autoencoder"])
def test_saved_model_reproduces_stored_metrics(arch, prep_b, tmp_path):
    r = _run(arch, prep_b, tmp_path, epochs=3)
    m = load_deep_model(r["artifact_path"])
    if arch == "autoencoder":
        s = m.decision_function(prep_b.X_test); pred = (s >= 0).astype(int)
    else:
        s = m.predict_proba(prep_b.X_test)[:, 1]; pred = (s >= 0.5).astype(int)
    again, h = binary_metrics(prep_b.y_test, pred, s), r["headline"]
    assert (again["tp"], again["fp"], again["tn"], again["fn"]) == (h["tp"], h["fp"], h["tn"], h["fn"])


def test_device_resolution(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto").type == "cpu" and resolve_device("cpu").type == "cpu"
    with pytest.raises(ValueError, match="no CUDA GPU"):
        resolve_device("cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto").type == "cuda"


def test_mixed_precision_flag_is_harmless_on_cpu(prep_b, tmp_path):
    assert _run("mlp", prep_b, tmp_path, amp=True, epochs=2)["history"]


# ---------------------------------------------------------------- tuning
def test_deep_random_search_picks_best_applies_it_and_caches(prep_b, tmp_path):
    tun = TuningConfig(method="random", n_iter=3, trial_epochs=1, tuning_rows=1500)
    a = _run("mlp", prep_b, tmp_path, eid="t1", tuning=tun)
    t = a["tuning"]
    assert t["n_candidates"] == 3 and t["scoring"] == "holdout_f1" and t["from_cache"] is False and len(t["top"]) == 3
    assert t["best_cv_score"] == max(x["mean_score"] for x in t["top"]) and a["model_info"]["params"]["lr"] == t["best_params"]["lr"]
    b = _run("mlp", prep_b, tmp_path, eid="t2", tuning=tun)
    assert b["tuning"]["from_cache"] is True and b["tuning"]["best_params"] == t["best_params"]
    ae = _run("autoencoder", prep_b, tmp_path, eid="t3", tuning=TuningConfig(method="random", n_iter=2, trial_epochs=1, tuning_rows=1500))
    assert ae["tuning"]["scoring"] == "holdout_roc_auc" and ae["tuning"]["best_cv_score"] > 0.5


def test_deep_grid_search_refused_and_tuning_cancellable(prep_b, tmp_path):
    with pytest.raises(ValueError, match="Grid search"):
        _run("mlp", prep_b, tmp_path, tuning=TuningConfig(method="grid"))
    with pytest.raises(Cancelled):
        _run("mlp", prep_b, tmp_path, tuning=TuningConfig(method="random", n_iter=3, trial_epochs=1), cancel=lambda: True)


# ---------------------------------------------------------------- API end to end
def _ds(client, n=1800):
    r = client.post("/api/datasets", files={"file": ("c.csv", io.BytesIO(csv_bytes(synthetic_cic(n))), "text/csv")}, data={"name": "cic"})
    return r.json()["id"]


def _wait(client, ids, states=("completed", "failed", "cancelled"), t=120):
    end = time.time() + t
    while time.time() < end:
        rows = [client.get(f"/api/experiments/{i}").json() for i in ids]
        if all(r["status"] in states for r in rows):
            return rows
        time.sleep(0.05)
    raise AssertionError("timed out")


def _body(ds, models, **kw):
    return {"dataset_id": ds, "models": models, "tuning": {"method": "none"}, "preprocessing": {"on_unmapped": "drop", "seed": 2},
            "params": {m: {"epochs": 3, "batch_size": 128, "rows_per_epoch": None} for m in models if m not in ("decision_tree",)}, **kw}


def test_catalog_lists_deep_models_and_devices(client):
    cat = client.get("/api/models/catalog").json()
    assert cat["deep_available"] is True and "cpu" in cat["devices"] and {d["key"] for d in cat["deep"]} == set(ARCHS)
    ae = next(d for d in cat["deep"] if d["key"] == "autoencoder")
    assert ae["unsupervised"] and "latent_dim" in ae["defaults"] and "hidden_dims" in next(d for d in cat["deep"] if d["key"] == "mlp")["defaults"]
    assert client.get("/api/models/hardware").json()["torch"]


def test_mixed_family_batch_runs_and_deep_results_have_curves(client):
    ds = _ds(client)
    r = client.post("/api/experiments", json=_body(ds, ["decision_tree", "mlp", "autoencoder"]))
    assert r.status_code == 201 and [e["family"] for e in r.json()] == ["traditional", "deep", "deep"]
    rows = _wait(client, [e["id"] for e in r.json()])
    assert all(x["status"] == "completed" for x in rows), [x["error"] for x in rows]
    dt, mlp, ae = rows
    assert "history" not in dt["metrics"] and len(mlp["metrics"]["history"]) == 3 and mlp["metrics"]["convergence"]["epochs_run"] == 3
    assert mlp["meta"]["prepared_from_cache"] is True and dt["meta"]["prepared_from_cache"] is False     # one shared prepared dataset
    assert ae["metrics"]["model_info"]["unsupervised"] and ae["metrics"]["model_info"]["threshold"] > 0 and mlp["resumable"] is False
    lst = client.get("/api/experiments").json()
    assert next(x for x in lst if x["id"] == mlp["id"])["summary"]["epochs_run"] == 3


def test_api_rejects_bad_deep_requests(client, monkeypatch):
    ds = _ds(client)
    assert client.post("/api/experiments", json=_body(ds, ["autoencoder"], preprocessing={"task": "multiclass", "on_unmapped": "drop"})).status_code == 422
    assert client.post("/api/experiments", json={**_body(ds, ["mlp"]), "tuning": {"method": "grid"}}).status_code == 422
    bad = client.post("/api/experiments", json={**_body(ds, ["mlp"]), "params": {"mlp": {"optimizer": "foo"}}})
    assert bad.status_code == 422 and "optimizer" in bad.text
    import app.api.experiments as api_exp
    monkeypatch.setattr(api_exp, "torch_info", lambda: {"deep_available": False})
    no = client.post("/api/experiments", json=_body(ds, ["mlp"]))
    assert no.status_code == 422 and "PyTorch" in no.text
    assert client.post("/api/experiments", json=_body(ds, ["decision_tree"])).status_code == 201     # traditional unaffected


def test_cancel_then_resume_over_api_continues_from_checkpoint(client):
    ds = _ds(client)
    body = _body(ds, ["mlp"]); body["params"]["mlp"] = {"epochs": 120, "patience": 120, "batch_size": 256, "rows_per_epoch": None, "scheduler": "none"}
    (e,) = client.post("/api/experiments", json=body).json()
    eid = e["id"]
    end = time.time() + 60
    while time.time() < end:                                                    # wait until a few epochs are on disk, then cancel
        lines = client.get(f"/api/experiments/{eid}/logs").json()["lines"]
        if any("epoch 4/" in l["msg"] for l in lines):
            break
        time.sleep(0.02)
    assert client.post(f"/api/experiments/{eid}/cancel").status_code == 200
    (c,) = _wait(client, [eid], states=("cancelled", "completed"))
    assert c["status"] == "cancelled" and c["resumable"] is True
    assert client.post(f"/api/experiments/{eid}/resume").status_code == 200
    (d,) = _wait(client, [eid])
    assert d["status"] == "completed" and d["resumable"] is False
    conv, hist = d["metrics"]["convergence"], d["metrics"]["history"]
    assert conv["resumed_from_epoch"] >= 4 and [h["epoch"] for h in hist] == list(range(1, len(hist) + 1)) and conv["epochs_run"] == len(hist) == 120
    assert any("resuming from checkpoint" in l["msg"] for l in client.get(f"/api/experiments/{eid}/logs").json()["lines"])


def test_resume_guards_and_checkpoint_cleanup_on_delete(client):
    ds = _ds(client)
    ids = [e["id"] for e in client.post("/api/experiments", json=_body(ds, ["mlp", "decision_tree"])).json()]
    mlp, dt = _wait(client, ids)
    assert client.post(f"/api/experiments/{mlp['id']}/resume").status_code == 409        # completed: nothing to resume
    assert client.post(f"/api/experiments/{dt['id']}/resume").status_code == 409         # traditional: no checkpoints
    assert client.post("/api/experiments/nope/resume").status_code == 404
    art = client.app.state.settings.artifacts_dir / "checkpoints" / mlp["id"]
    assert (art / "last.pt").exists() and (art / "best.pt").exists()
    assert client.delete(f"/api/experiments/{mlp['id']}").status_code == 204 and not art.exists()


def test_reproduce_deep_experiment_gives_identical_metrics(client):
    ds = _ds(client)
    (e,) = client.post("/api/experiments", json=_body(ds, ["gru"])).json()
    (a,) = _wait(client, [e["id"]])
    rep = client.post(f"/api/experiments/{a['id']}/reproduce")
    assert rep.status_code == 201 and rep.json()["parent_id"] == a["id"] and rep.json()["family"] == "deep"
    (b,) = _wait(client, [rep.json()["id"]])
    assert b["status"] == "completed" and b["headline"]["f1"] == pytest.approx(a["headline"]["f1"]) and b["headline"]["fpr"] == pytest.approx(a["headline"]["fpr"])
    assert [h["val_loss"] for h in b["metrics"]["history"]] == pytest.approx([h["val_loss"] for h in a["metrics"]["history"]], abs=1e-6)


def test_deep_tuning_over_api(client):
    ds = _ds(client)
    body = _body(ds, ["mlp"]); body["tuning"] = {"method": "random", "n_iter": 2, "trial_epochs": 1, "tuning_rows": 1500}
    (a,) = _wait(client, [client.post("/api/experiments", json=body).json()[0]["id"]])
    assert a["status"] == "completed" and a["metrics"]["tuning"]["n_candidates"] == 2 and a["metrics"]["tuning"]["scoring"] == "holdout_f1"

"""Phase 6 hybrid fusion: decision states, validation-only calibration, no test leakage."""
import numpy as np
import pytest

from app.experiments.hybrid import evaluate_pair
from app.models.hybrid.fusion import ABLATIONS, STRATEGIES, BenignPercentile, Params, alerts, calibrate, states


def _synthetic(seed=0, n=20_000):
    """Benign, a known attack (supervised sees it: high p), an unseen attack (low p, but anomalous)."""
    r = np.random.default_rng(seed)
    cat = r.choice(["Benign", "Known", "Unseen"], size=n, p=[0.8, 0.15, 0.05])
    p = np.where(cat == "Known", r.beta(8, 1, n), r.beta(1, 30, n))           # supervised attack probability
    a = np.where(cat == "Unseen", r.normal(3, 1, n), r.normal(0, 1, n)) - 2.3  # anomaly score minus own threshold
    return p, a, (cat != "Benign").astype(int), cat


def test_benign_percentile():
    b = BenignPercentile(np.array([1.0, 2.0, 3.0, 4.0]))
    assert b(np.array([0.5, 2.0, 2.5, 9.0])).tolist() == [0.0, 0.25, 0.5, 1.0]


def test_rule_based_states():
    p = Params(s=0.9, lo=0.5, a=0.8, a_hi=0.95)
    qs = np.array([0.1, 0.95, 0.6, 0.1, 0.6])
    qa = np.array([0.1, 0.1, 0.85, 0.99, 0.1])
    assert states("rule_based", qs, qa, p).tolist() == [0, 1, 2, 3, 0]   # benign, malicious, suspicious, unknown, benign
    assert states("escalation", qs, qa, p).tolist() == [0, 1, 2, 0, 0]   # no override for confident-benign rows
    assert states("override", qs, qa, p).tolist() == [0, 1, 0, 3, 0]


@pytest.mark.parametrize("strategy", STRATEGIES + ABLATIONS)
@pytest.mark.parametrize("target", [0.01, 0.001])
def test_calibration_respects_budget_on_validation(strategy, target):
    p, a, y, _ = _synthetic()
    qs, qa = BenignPercentile(p[y == 0])(p), BenignPercentile(a[y == 0])(a)
    params, fpr = calibrate(strategy, qs, qa, y, target)
    assert fpr <= target + 1e-12
    assert fpr == pytest.approx(alerts(strategy, qs[y == 0], qa[y == 0], params).mean())


def test_hybrid_catches_unseen_that_supervised_misses():
    p, a, y, cat = _synthetic(1)
    pt, at, yt, ct = _synthetic(2)
    v = evaluate_pair(p, pt, a, at, y, yt, ct, 0.5, 0.0, ["Unseen"])
    hyb, sup = v["rule_based@0.01"]["unseen"], v["supervised_only@0.01"]["unseen"]
    assert hyb["unseen_detection_rate"] > sup["unseen_detection_rate"] + 0.3
    assert v["rule_based@0.01"]["test"]["fpr"] < 0.02
    assert v["rule_based@0.01"]["states_by_category"]["Unseen"]["unknown"] > 0


def test_calibration_never_looks_at_test():
    p, a, y, _ = _synthetic(3)
    pt, at, yt, ct = _synthetic(4)
    clean = evaluate_pair(p, pt, a, at, y, yt, ct, 0.5, 0.0, [])
    r = np.random.default_rng(9)                                  # corrupt the test split completely
    bad = evaluate_pair(p, r.random(len(pt)), a, r.normal(size=len(at)), y, r.integers(0, 2, len(yt)), ct, 0.5, 0.0, [])
    for k in clean:
        assert clean[k]["params"] == bad[k]["params"] and clean[k]["val_fpr"] == bad[k]["val_fpr"]


def test_cross_hybrid_uses_exact_target_cache_and_times_target_rows(client, monkeypatch):
    from app.core.store import Dataset, Experiment
    from app.experiments import hybrid

    db = client.app.state.store
    db.add_dataset(Dataset(name="Source"))
    db.add_dataset(Dataset(name="Target", sha256="bbbbbbbb"))
    cache = db.settings.artifacts_dir
    p, a, y, cat = _synthetic(n=600)
    x = np.column_stack([p, a])
    for kind in ("closed_set", "cross_dataset"):
        folder = cache / "prepared" / kind
        folder.mkdir(parents=True)
        (folder / "COMPLETE").touch()
        np.savez(folder / "arrays.npz", X_val=x, y_val=y, X_test=x, y_test=y, cat_test=cat)
        for model in ("xgboost", "autoencoder"):
            db.add_experiment(Experiment(experiment_type=kind, status="completed", model_name=model, seed=42,
                                         dataset_id=1, artifact_path="fixture", meta={"prepared_data_key": kind},
                                         config={"preprocessing": {"task": "binary"}, "test_dataset_id": 2}))
    monkeypatch.setattr(hybrid, "_cuda", lambda: False)
    monkeypatch.setattr(hybrid, "hardware_info", lambda: {})
    monkeypatch.setattr(hybrid, "raw_scorer", lambda e, device: lambda data: data[:, int(e.model_name == "autoencoder")])
    (cache / "cross").mkdir()
    for sha, n in [("aaaaaaaa", 10), ("bbbbbbbb", 123)]:
        np.savez(cache / "cross" / f"cross_dataset__ds2_{sha}.npz", X=x[:n], y=y[:n], cat=cat[:n])
    base, transfer = hybrid.run_all(db, db.settings)
    assert transfer.config["test_dataset_id"] == 2
    assert transfer.metrics["latency"]["rows"] == 123
    assert transfer.metrics["latency"]["total_s"] >= 0
    assert len(transfer.metrics["variants"]) == 18
    for key, variant in transfer.metrics["variants"].items():
        assert variant["params"] == base.metrics["variants"][key]["params"]
        assert sum(sum(r.values()) for r in variant["states_by_category"].values()) == 123

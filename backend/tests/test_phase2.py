import io

import numpy as np
import pandas as pd
import pytest

from app.data.common_features import ALL_FEATURE_NAMES, build_common_frame, compatibility
from app.data.dataset_mapping import (BENIGN, CAT_COL, CIC, UNSW, UnmappedLabelError, attach_labels, detect_family,
                                      family_of)
from app.data.preprocessing import (PreprocessingConfig, PreprocessingPipeline, apply_imbalance, clean_frame,
                                    feature_columns, make_splits, prepare_experiment)
from tests.conftest import csv_bytes
from tests.synth import synthetic_cic, synthetic_unsw


# ---------------------------------------------------------------- label standardisation
def test_cic_mapping_keeps_originals_and_handles_mojibake():
    df = synthetic_cic()
    out, unmapped = attach_labels(df, CIC, " Label", None)
    assert not unmapped
    assert (out[" Label"] == df[" Label"]).all()                     # original column untouched
    assert set(out[CAT_COL]) == {"Benign", "DDoS", "PortScan", "WebAttack", "Botnet", "Heartbleed"}
    assert (out["__binary__"] == (out[CAT_COL] != BENIGN)).all()


def test_dos_subtypes_share_category_but_ddos_is_distinct():
    assert {CIC.map_raw(x) for x in ["DoS Hulk", "DoS GoldenEye", "DoS slowloris", "DoS Slowhttptest"]} == {"DoS"}
    assert CIC.map_raw("DDoS") == "DDoS"          # not silently merged with DoS
    assert CIC.map_raw("Web Attack \u2013 Brute Force") == "WebAttack" != CIC.map_raw("FTP-Patator")


def test_unmapped_labels_error_or_drop_never_guess():
    df = synthetic_cic().copy()
    df.loc[0, " Label"] = "SomethingNew"
    with pytest.raises(UnmappedLabelError) as e:
        attach_labels(df, CIC, " Label", None)
    assert e.value.unmapped == {"SomethingNew": 1}
    out, dropped = attach_labels(df, CIC, " Label", None, on_unmapped="drop")
    assert dropped == {"SomethingNew": 1} and len(out) == len(df) - 1


def test_unsw_blank_attack_cat_needs_binary_zero_to_be_benign():
    df = synthetic_unsw(blank_normal=True)
    out, unmapped = attach_labels(df, UNSW, "attack_cat", "label")
    assert not unmapped and (out[CAT_COL] == "Benign").sum() == (df["label"] == 0).sum()
    df2 = df.copy(); df2.loc[df2["label"] == 1, "attack_cat"] = np.nan   # blank but malicious -> ambiguous
    with pytest.raises(UnmappedLabelError):
        attach_labels(df2, UNSW, "attack_cat", "label")
    assert UNSW.map_raw("Backdoors") == UNSW.map_raw("Backdoor") == "Backdoor"


def test_family_detection_and_cross_dataset_families():
    assert detect_family(list(synthetic_cic().columns)).family == "cic_ids2017"
    assert detect_family(list(synthetic_unsw().columns)).family == "unsw_nb15"
    assert detect_family(["a", "b", "class"]).family == "generic"
    assert family_of("DDoS", "cic_ids2017") == family_of("DoS", "unsw_nb15") == "DoS_DDoS"
    assert family_of("PortScan", "cic_ids2017") == family_of("Reconnaissance", "unsw_nb15") == "Reconnaissance"
    assert family_of("Botnet", "cic_ids2017") is None and family_of("Fuzzers", "unsw_nb15") is None


# ---------------------------------------------------------------- stateless cleaning
def test_clean_inf_negative_duplicates_conflicts():
    df, _ = attach_labels(synthetic_cic(), CIC, " Label", None)
    cfg = PreprocessingConfig()
    feats = feature_columns(df, cfg, " Label", None)
    assert " Destination Port" not in feats and " Label" not in feats      # ports/labels excluded
    df.loc[10, " Total Fwd Packets"] = -5                                   # invalid negative
    df = pd.concat([df, df.iloc[[20, 21]]], ignore_index=True)              # 2 exact duplicates
    c = df.iloc[[30]].copy(); c[CAT_COL] = "DDoS" if c[CAT_COL].iloc[0] != "DDoS" else "Benign"
    df = pd.concat([df, c], ignore_index=True)                              # same features, different label
    out, st = clean_frame(df, feats, cfg)
    assert st["inf_replaced"] >= 1 and st["negative_invalid_replaced"] >= 1
    assert st["duplicates_removed"] >= 2 and st["conflicting_feature_vectors"] >= 1
    assert np.isinf(out[feats].select_dtypes("number").to_numpy(dtype=float)).sum() == 0
    assert (out[" Init_Win_bytes_forward"] == -1).any()                     # legitimate sentinel kept


# ---------------------------------------------------------------- splitting
def test_splits_reproducible_disjoint_stratified():
    y = pd.Series(synthetic_cic()[" Label"].to_numpy())
    cfg = PreprocessingConfig(seed=7)
    a, b = make_splits(y, cfg), make_splits(y, cfg)
    assert all((x == z).all() for x, z in zip(a[:3], b[:3]))
    tr, va, te, _ = a
    assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
    assert len(tr) + len(va) + len(te) == len(y)
    assert abs(len(te) / len(y) - cfg.test_size) < 0.01
    assert not all((x == z).all() for x, z in zip(a[:3], make_splits(y, PreprocessingConfig(seed=8))[:3]))
    p = lambda i: (y.iloc[i] == "BENIGN").mean()
    assert abs(p(tr) - p(te)) < 0.03                                         # stratification


def test_rare_class_pooled_with_warning():
    y = pd.Series(["a"] * 100 + ["b"] * 100 + ["rare"] * 2)
    *_, warn = make_splits(y, PreprocessingConfig())
    assert any("pooled" in w or "stratification" in w for w in warn)


# ---------------------------------------------------------------- LEAKAGE (mandatory research requirement)
def _fit_state(prep):
    p = prep.pipeline
    return dict(mean=None if p.scaler_ is None else p.scaler_.mean_.copy(), imp=p.imp_num_.statistics_.copy(),
                keep=p.keep_idx_.copy(), const=list(p.constant_dropped_), names=list(p.feature_names_out_))


@pytest.mark.parametrize("selection", ["none", "variance", "correlation", "mutual_info", "rfe", "pca"])
def test_corrupting_test_split_changes_nothing_that_was_fitted(selection):
    df = synthetic_cic(1500)
    cfg = PreprocessingConfig(selection=selection, n_features=5, dedupe=False, imbalance="smote", seed=3, on_unmapped="drop")
    base = prepare_experiment(df, CIC, cfg)
    feats = feature_columns(df, cfg, " Label", None)
    df2 = df.copy()
    te = base.split_indices["test"]            # positions == original row positions (no rows dropped/sampled)
    assert base.report["cleaning"]["rows_in"] == len(df)
    rng = np.random.default_rng(0)
    num = [c for c in feats if pd.api.types.is_numeric_dtype(df2[c])]
    df2[num] = df2[num].astype('float64')
    df2.loc[df2.index[te], num] = rng.normal(0, 1e6, (len(te), len(num)))   # garbage only in the TEST rows
    again = prepare_experiment(df2, CIC, cfg)
    s1, s2 = _fit_state(base), _fit_state(again)
    for k in s1:
        assert np.array_equal(np.asarray(s1[k]), np.asarray(s2[k])), f"{selection}: fitted '{k}' depends on test data"
    assert np.array_equal(base.X_train, again.X_train)                       # incl. SMOTE output
    assert np.array_equal(base.X_val, again.X_val)
    assert not np.array_equal(base.X_test, again.X_test)                     # test really was different


def test_scaler_and_imputer_use_training_statistics_only():
    df = synthetic_cic(1500)
    cfg = PreprocessingConfig(dedupe=False, imbalance="none", on_unmapped="drop")
    prep = prepare_experiment(df, CIC, cfg)
    lab, _ = attach_labels(df, CIC, " Label", None, on_unmapped="drop")
    feats = feature_columns(lab, cfg, " Label", None)
    cleaned, _ = clean_frame(lab[feats + [CAT_COL]], feats, cfg)
    num = prep.pipeline.num_cols_
    train = cleaned[num].iloc[prep.split_indices["train"]].to_numpy(dtype=float)
    # independent recomputation: imputer medians come from TRAIN rows only
    assert np.allclose(prep.pipeline.imp_num_.statistics_, np.nanmedian(train, axis=0))
    full_median = np.nanmedian(cleaned[num].to_numpy(dtype=float), axis=0)
    assert not np.allclose(prep.pipeline.imp_num_.statistics_, full_median)      # would match if fitted on all data
    # train is centred by its own statistics; held-out data is generally not exactly centred
    assert np.abs(prep.X_train.mean(0)).max() < 1e-3
    assert np.abs(prep.X_test.mean(0)).max() > 1e-3
    assert prep.report["leakage_audit"]["val_test_rows_seen_during_fit"] == 0
    assert prep.pipeline.n_train_rows_ == len(prep.split_indices["train"])


def test_resampling_touches_training_only():
    df = synthetic_cic(1500)
    common = dict(dedupe=False, on_unmapped="drop", seed=5)
    none = prepare_experiment(df, CIC, PreprocessingConfig(imbalance="none", **common))
    for strat in ["random_over", "smote", "random_under"]:
        p = prepare_experiment(df, CIC, PreprocessingConfig(imbalance=strat, **common))
        assert np.array_equal(p.y_test, none.y_test) and np.array_equal(p.X_test, none.X_test)
        assert np.array_equal(p.y_val, none.y_val)
        counts = np.bincount(p.y_train)
        assert counts[0] == counts[1], f"{strat} should balance the binary training set"
    sm = prepare_experiment(df, CIC, PreprocessingConfig(imbalance="smote", **common))
    assert sm.report["split_sizes"]["train_after_resampling"] > sm.report["split_sizes"]["train_before_resampling"]


# ---------------------------------------------------------------- transformers / selection / imbalance
def test_constant_and_near_constant_features_dropped_from_train():
    X = pd.DataFrame({"const": 1.0, "near": [0.0] * 998 + [1.0, 1.0], "ok": np.arange(1000, dtype=float)})
    y = np.array([0, 1] * 500)
    p = PreprocessingPipeline(PreprocessingConfig()).fit(X, y)
    assert p.constant_dropped_ == ["const"]
    p2 = PreprocessingPipeline(PreprocessingConfig(near_constant_threshold=0.99)).fit(X, y)
    assert set(p2.constant_dropped_) == {"const", "near"}


def test_unseen_category_and_missing_column_do_not_crash_transform():
    X = pd.DataFrame({"a": np.arange(100.0), "c": ["x", "y"] * 50})
    p = PreprocessingPipeline(PreprocessingConfig()).fit(X, np.array([0, 1] * 50))
    Xt = pd.DataFrame({"a": [1.0, np.inf], "c": ["NEW", "x"]})              # unseen category, inf
    assert np.isfinite(p.transform(Xt)).all()
    assert p.transform(Xt.drop(columns=["c"])).shape[1] == p.transform(Xt).shape[1]  # missing column -> imputed


@pytest.mark.parametrize("sel,k,expect", [("variance", 4, 4), ("mutual_info", 5, 5), ("rfe", 5, 5), ("pca", 3, 3)])
def test_feature_selection_methods_output_size(sel, k, expect):
    cfg = PreprocessingConfig(selection=sel, n_features=k, dedupe=False, on_unmapped="drop", imbalance="none", feature_space="common")
    prep = prepare_experiment(synthetic_cic(1200), CIC, cfg)
    assert prep.X_train.shape[1] == expect == len(prep.pipeline.feature_names_out_)


def test_correlation_filter_drops_redundant_features():
    cfg = PreprocessingConfig(selection="correlation", correlation_threshold=0.9, dedupe=False, on_unmapped="drop",
                              imbalance="none", feature_space="common")
    prep = prepare_experiment(synthetic_cic(1500), CIC, cfg)
    assert prep.report["pipeline"]["n_selected"] < prep.report["pipeline"]["n_encoded"]


def test_imbalance_strategies_direct():
    X = np.random.default_rng(0).normal(size=(300, 4)); y = np.array([0] * 250 + [1] * 45 + [2] * 5)
    _, _, cw, _ = apply_imbalance(X, y, PreprocessingConfig(imbalance="class_weight"))
    assert cw[2] > cw[1] > cw[0]
    for s in ("random_over", "smote"):
        _, y2, _, _ = apply_imbalance(X, y, PreprocessingConfig(imbalance=s))
        assert set(np.bincount(y2)) == {250}
    _, y3, _, _ = apply_imbalance(X, y, PreprocessingConfig(imbalance="random_under"))
    assert set(np.bincount(y3)) == {5}
    y4 = np.array([0] * 250 + [1] * 49 + [2] * 1)
    _, _, _, info = apply_imbalance(X, y4, PreprocessingConfig(imbalance="smote"))
    assert "fallback" in info["strategy"] and info["warnings"]               # explicit, not silent
    big_y = np.array([0] * 600 + [1] * 50 + [2] * 50)                         # would oversample to 1,800 rows
    with pytest.raises(ValueError, match="Oversampling would create"):
        apply_imbalance(np.zeros((700, 4)), big_y, PreprocessingConfig(imbalance="random_over", max_resampled_rows=1000))


# ---------------------------------------------------------------- common feature space (cross-dataset mapping)
def test_common_features_units_and_derivations():
    cic = pd.DataFrame({" Flow Duration": [2_000_000, 0], " Total Fwd Packets": [10, 4], " Total Backward Packets": [5, 0],
                        "Total Length of Fwd Packets": [1000, 400], " Total Length of Bwd Packets": [500, 0],
                        " Fwd Packet Length Mean": [100, 100], " Bwd Packet Length Mean": [100, 0],
                        " Fwd IAT Mean": [5000, 1], " Bwd IAT Mean": [8000, 0]})
    f, rep = build_common_frame(cic, "cic_ids2017")
    assert f["duration_s"].tolist() == [2.0, 0.0]                           # microseconds -> seconds
    assert f["fwd_iat_mean_ms"].tolist() == [5.0, 0.001]                    # microseconds -> milliseconds
    assert f["pkts_per_s"].iloc[0] == pytest.approx(7.5) and np.isfinite(f["pkts_per_s"]).all()  # zero duration safe
    unsw = pd.DataFrame({"dur": [2.0], "spkts": [10], "dpkts": [5], "sbytes": [1000], "dbytes": [500], "smean": [100],
                         "dmean": [100], "sinpkt": [5.0], "dinpkt": [8.0]})
    g, _ = build_common_frame(unsw, "unsw_nb15")
    assert list(g.columns) == list(f.columns)                               # identical feature definitions
    assert g.iloc[0].to_dict() == pytest.approx(f.iloc[0].to_dict())        # same physical flow -> same vector
    assert "proto_tcp" in rep["missing"]
    with pytest.raises(ValueError):
        build_common_frame(cic, "generic")


def test_compatibility_reports_missing_and_intersection():
    c = compatibility(list(synthetic_cic().columns), "cic_ids2017", list(synthetic_unsw().columns), "unsw_nb15")
    assert "proto_tcp" not in c["common_features"] and "proto_tcp" in c["missing_a"]       # CIC sample lacks Protocol
    assert set(c["common_features"]) <= set(ALL_FEATURE_NAMES) and len(c["common_features"]) >= 10
    c2 = compatibility(list(synthetic_cic(with_protocol=True).columns), "cic_ids2017", list(synthetic_unsw().columns), "unsw_nb15")
    assert "proto_tcp" in c2["common_features"]
    assert compatibility(["x"], "cic_ids2017", ["y"], "unsw_nb15")["warnings"]


def test_cross_dataset_pipelines_share_identical_feature_names():
    comp = compatibility(list(synthetic_cic().columns), "cic_ids2017", list(synthetic_unsw().columns), "unsw_nb15")
    cfg = PreprocessingConfig(feature_space="common", common_feature_subset=comp["common_features"], on_unmapped="drop")
    a = prepare_experiment(synthetic_cic(), CIC, cfg)
    b = prepare_experiment(synthetic_unsw(), UNSW, cfg)
    assert a.pipeline.columns_in_ == b.pipeline.columns_in_ == comp["common_features"]
    # train-on-A / apply-to-B works with A's fitted pipeline and keeps the dimensionality
    unsw_common, _ = build_common_frame(synthetic_unsw(), "unsw_nb15")
    assert a.pipeline.transform(unsw_common).shape[1] == a.X_train.shape[1]


# ---------------------------------------------------------------- acceptance: both datasets, reproducible
@pytest.mark.parametrize("make,adapter,task", [(synthetic_cic, CIC, "binary"), (synthetic_cic, CIC, "multiclass"),
                                               (synthetic_unsw, UNSW, "binary"), (synthetic_unsw, UNSW, "multiclass")])
def test_each_dataset_is_processed_reproducibly(make, adapter, task):
    cfg = PreprocessingConfig(task=task, selection="mutual_info", n_features=6, imbalance="smote", seed=11, on_unmapped="drop")
    a, b = prepare_experiment(make(), adapter, cfg), prepare_experiment(make(), adapter, cfg)
    assert np.array_equal(a.X_train, b.X_train) and np.array_equal(a.y_test, b.y_test)
    assert a.report["config_hash"] == b.report["config_hash"]
    assert np.isfinite(a.X_train).all() and np.isfinite(a.X_test).all()
    assert len(a.classes) == (2 if task == "binary" else a.y_train.max() + 1) or task == "multiclass"
    c = prepare_experiment(make(), adapter, PreprocessingConfig(**{**cfg.model_dump(), "seed": 12}))
    assert not np.array_equal(a.y_test, c.y_test) or not np.array_equal(a.X_test, c.X_test)


def test_max_rows_keeps_rare_classes():
    cfg = PreprocessingConfig(max_rows=1000, task="multiclass", on_unmapped="drop", imbalance="none")
    prep = prepare_experiment(synthetic_cic(3000), CIC, cfg)
    total = sum(sum(v.values()) for v in prep.report["category_counts"].values())
    assert total <= 1000 + 5 and "Heartbleed" in sum((list(v) for v in prep.report["category_counts"].values()), [])


# ---------------------------------------------------------------- API
def _up(client, df, name):
    r = client.post("/api/datasets", files={"file": (f"{name}.csv", io.BytesIO(csv_bytes(df)), "text/csv")}, data={"name": name})
    assert r.status_code == 201, r.text
    return r.json()


def test_api_mapping_family_and_override(client):
    d = _up(client, synthetic_cic(), "cic")
    assert d["family"] == "cic_ids2017"
    m = client.get(f"/api/datasets/{d['id']}/mapping").json()
    by_raw = {r["raw"]: r["standard"] for r in m["table"]}
    assert by_raw["BENIGN"] == "Benign" and by_raw["Heartbleed"] == "Heartbleed" and not m["unmapped"]
    assert any(v == "WebAttack" for v in by_raw.values())
    assert client.put(f"/api/datasets/{d['id']}/family", json={"family": "nope"}).status_code == 422
    assert client.put(f"/api/datasets/{d['id']}/family", json={"family": "generic"}).status_code == 200
    assert client.get(f"/api/datasets/{d['id']}").json()["family"] == "generic"


def test_api_preprocess_persists_report_and_artifact(client):
    d = _up(client, synthetic_unsw(), "unsw")
    cfg = {"task": "multiclass", "selection": "mutual_info", "n_features": 5, "imbalance": "smote", "seed": 9}
    r = client.post(f"/api/datasets/{d['id']}/preprocess", json=cfg)
    assert r.status_code == 200, r.text
    rep = r.json()["report"]
    assert rep["leakage_audit"]["val_test_rows_seen_during_fit"] == 0 and rep["pipeline"]["n_selected"] == 5
    assert list((client.tmp_path / "results" / "pipelines").glob("*.joblib"))
    assert client.get(f"/api/datasets/{d['id']}/preprocess").json()["config_hash"] == r.json()["config_hash"]
    assert client.get(f"/api/datasets/{d['id']}").json()["preprocessing"]["config_hash"] == r.json()["config_hash"]
    assert client.post(f"/api/datasets/{d['id']}/preprocess", json={"test_size": 0.45, "val_size": 0.4}).status_code == 422


def test_api_unmapped_label_is_422_not_silent(client):
    df = synthetic_cic(); df.loc[0, " Label"] = "Mystery"
    d = _up(client, df, "bad")
    r = client.post(f"/api/datasets/{d['id']}/preprocess", json={})
    assert r.status_code == 422 and "Mystery" in r.text
    assert client.post(f"/api/datasets/{d['id']}/preprocess", json={"on_unmapped": "drop"}).status_code == 200


def test_api_analysis_and_compatibility(client):
    a, b = _up(client, synthetic_cic(), "cic"), _up(client, synthetic_unsw(), "unsw")
    an = client.get(f"/api/datasets/{a['id']}/analysis?sample_rows=2000").json()
    assert an["n_features"] > 3 and "scope_note" in an and len(an["correlation_heatmap"]["features"]) > 1
    assert an["mutual_information"][0]["mi"] >= an["mutual_information"][-1]["mi"]
    c = client.get(f"/api/datasets/compatibility?a={a['id']}&b={b['id']}")
    assert c.status_code == 200 and len(c.json()["common_features"]) >= 10 and c.json()["label_mapping"]["families"]
    g = _up(client, pd.DataFrame({"x": range(20), "class": ["normal", "bad"] * 10}), "gen")
    assert client.get(f"/api/datasets/compatibility?a={a['id']}&b={g['id']}").status_code == 422


def test_load_frame_sampling_keeps_rare_classes(tmp_path):
    from app.data.ingestion import load_frame
    df = synthetic_cic(6000)                      # 3 Heartbleed rows
    p = tmp_path / "c.csv"; df.to_csv(p, index=False)
    out = load_frame(p, len(df), max_rows=1000, seed=1, keep_labels={"Heartbleed"}, label_col="Label", chunk_rows=2000)
    assert (out["Label"] == "Heartbleed").sum() == 3                     # rare class fully retained
    assert 700 < len(out) < 1400 and list(out.columns)[0] == "Destination Port"   # headers trimmed
    assert out.select_dtypes("float32").shape[1] > 0                     # memory downcast applied

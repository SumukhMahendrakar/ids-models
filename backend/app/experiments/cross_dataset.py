"""Cross-dataset evaluation (spec section 8): train on dataset A, test on dataset B.

  * Only the documented common feature space is used (`data/common_features.py`), restricted to the features BOTH datasets
    can build, with explicit unit conversion. Nothing is concatenated by column position or name coincidence.
  * Everything learned (preprocessing, model, thresholds) comes from dataset A. Dataset B only receives stateless cleaning
    and A's fitted transform: no statistic of B is ever computed for fitting.
  * The task is binary (Benign vs Malicious): the two taxonomies differ. Per-family rates use the documented, approximate
    cross-dataset family map; attack categories without a counterpart still count as Malicious.
  * The result reports the in-dataset (A test split) metrics next to the cross-dataset (B) metrics and the drop.
Results are indicative: the two datasets come from different testbeds and flow meters.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from app.core.config import Settings
from app.data.common_features import build_common_frame
from app.data.dataset_mapping import BIN_COL, CAT_COL, attach_labels, family_of
from app.data.frame_cache import get_frame
from app.data.preprocessing import PreprocessingConfig, clean_frame, class_aware_sample
from app.evaluation.metrics import binary_metrics, score_distribution
from app.experiments.closed_set import prepare
from app.experiments.common import Run, base_meta, base_metrics, check_cancel, default_threshold, fit_evaluate, load_dataset
from app.services.job_runner import RunContext
from app.training.trainer import score_rows

DROP_KEYS = ("f1", "recall", "precision", "fpr", "roc_auc", "pr_auc")


def target_matrix(ctx: RunContext, test_id: int, pipe, pre: PreprocessingConfig, settings: Settings, train_key: str):
    """Dataset B as a matrix in A's fitted feature space. Cached per (A's prepared key, B's content)."""
    dB, profB, adB = load_dataset(ctx, test_id)
    cache = settings.artifacts_dir / "cross" / f"{train_key}__ds{dB.id}_{dB.sha256[:8]}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return dB, adB, z["X"], z["y"], z["cat"], json.loads(str(z["report"]))
    ctx.progress(f"preparing test dataset {dB.name}", 0.80)
    df = get_frame(dB, settings, pre.max_rows, pre.seed)
    df, unmapped = attach_labels(df, adB, dB.label_column, profB.get("binary_column"), pre.on_unmapped, copy=False)
    cf, crep = build_common_frame(df, adB.family)
    feats = [c for c in (pre.common_feature_subset or list(cf.columns)) if c in cf.columns]
    missing = [c for c in pipe.columns_in_ if c not in cf.columns]
    if missing:
        raise ValueError(f"Test dataset cannot build common features {missing} used by the trained model")
    base = pd.concat([cf[feats], df[[CAT_COL, BIN_COL]]], axis=1)
    del df
    base, cstats = clean_frame(base, feats, pre, copy=False)        # stateless only: nothing is fitted on B
    X = pipe.transform(base[feats])
    y, cat = base[BIN_COL].to_numpy(dtype=int), base[CAT_COL].to_numpy().astype(str)
    rep = {"dataset": {"id": dB.id, "name": dB.name, "version": dB.version, "family": adB.family, "n_rows": dB.n_rows},
           "rows": int(len(y)), "cleaning": cstats, "unmapped_dropped": unmapped, "features": feats}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, X=X, y=y, cat=cat, report=np.array(json.dumps(rep, default=str)))
    return dB, adB, X, y, cat, rep


def run_cross(ctx: RunContext, train_id: int, test_id: int, pre_cfg: PreprocessingConfig, run: Run, resume: bool = False) -> dict:
    if pre_cfg.task != "binary" or pre_cfg.feature_space != "common":
        raise ValueError("Cross-dataset evaluation needs task='binary' and feature_space='common'")
    d, _, adA, prep, cached, key, art_pre = prepare(ctx, train_id, pre_cfg)
    res = fit_evaluate(ctx, run, prep, pre_cfg.seed, ctx.settings, key, art_pre, resume)
    check_cancel(ctx)
    dB, adB, XB, yB, catB, brep = target_matrix(ctx, test_id, prep.pipeline, pre_cfg, ctx.settings, key)

    rt = res["_runtime"]
    cap = res["model_info"]["eval_rows"].get("eval_cap")
    if cap and cap < len(yB):                                            # same evaluation cap as in-dataset scoring
        idx = class_aware_sample(pd.DataFrame({"c": catB}), "c", cap, pre_cfg.seed).index.to_numpy()
        XB, yB, catB = XB[idx], yB[idx], catB[idx]
    ctx.progress(f"scoring {len(yB):,} rows of {dB.name}", 0.90)
    pred, score = score_rows(rt["model"], XB, rt["present"], 2, rt["spec"], "binary", 0)
    cross = binary_metrics(yB, pred, score)
    fixed = {}
    for t, op in res["fixed_fpr"].items():                               # thresholds from A's VALIDATION split
        thr = op.get("threshold")
        mm = binary_metrics(yB, (score >= thr).astype(int)) if thr is not None else None
        fixed[t] = {"threshold": thr, "reliable": op.get("reliable"), "test_tpr": mm and mm["recall"], "test_fpr": mm and mm["fpr"]}
    per_cat = {c: {"n": int((catB == c).sum()), "flagged_rate": float(pred[catB == c].mean()),
                   "family": family_of(c, adB.family) or ("Benign" if c == "Benign" else "no counterpart")} for c in np.unique(catB)}
    fams: dict[str, dict] = {}
    for c, v in per_cat.items():
        f = fams.setdefault(v["family"], {"n": 0, "flagged": 0.0})
        f["n"] += v["n"]; f["flagged"] += v["flagged_rate"] * v["n"]
    per_family = {f: {"n": v["n"], "flagged_rate": v["flagged"] / v["n"]} for f, v in fams.items()}
    inside = res["headline"]
    drop = {k: (None if inside.get(k) is None or cross.get(k) is None else inside[k] - cross[k]) for k in DROP_KEYS}

    m = base_metrics(res, "binary")
    m["cross"] = {"train_dataset": {"id": d.id, "name": d.name, "family": adA.family}, "test_dataset": brep["dataset"],
                  "test_rows": int(len(yB)), "features": brep["features"], "in_dataset": {k: inside.get(k) for k in DROP_KEYS},
                  "cross_dataset": cross, "drop": drop, "fixed_fpr": fixed, "per_category": per_cat, "per_family": per_family,
                  "score_distribution": score_distribution(score, catB, {"default": default_threshold(res, "binary")}),
                  "note": "Indicative: different testbeds and flow meters. Families marked approximate in the documented map."}
    f = lambda x: "n/a" if x is None else f"{x:.4f}"
    ctx.log("info", f"in-dataset F1 {f(inside['f1'])} -> on {dB.name} F1 {f(cross['f1'])} (TPR {f(cross['recall'])}, FPR {f(cross['fpr'])})")
    meta = base_meta(prep, key, cached, d) | {"cross_test_dataset": brep}
    return {"metrics": m, "meta": meta, "artifact_path": res["artifact_path"]}

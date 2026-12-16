"""Write the result tables of README.md from the files in results/ (nothing is typed by hand).

    python backend/scripts/readme_results.py          # rewrite the blocks in README.md
    python backend/scripts/readme_results.py --check  # exit 1 if README.md is out of date

Every table sits between <!-- results:NAME --> and <!-- /results:NAME --> markers. The numbers come from the same summary
the website uses (GET /api/site/results). Values are never rounded in a model's favour: scores where higher is better
are cut (truncated), false-alarm rates, times and sizes are rounded up.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api import site  # noqa: E402
from app.core.config import Settings  # noqa: E402
from app.core.store import Store  # noqa: E402

README = Path(__file__).resolve().parents[2] / "README.md"
FAMILY = {"traditional": "Classic ML", "deep": "Deep learning", "anomaly": "Anomaly detection"}
SHORT = {"random_forest": "Random Forest", "xgboost": "XGBoost", "lightgbm": "LightGBM", "svm": "SVM (RBF)", "knn": "k-NN",
         "decision_tree": "Decision Tree", "logistic_regression": "Logistic Regression", "mlp": "MLP", "cnn1d": "1D-CNN",
         "lstm": "LSTM", "gru": "GRU", "cnn_lstm": "CNN-LSTM", "autoencoder": "Autoencoder", "isolation_forest": "Isolation Forest",
         "one_class_svm": "One-Class SVM"}


def name(key: str) -> str:
    return SHORT.get(key, site.ALL_MODELS.get(key, ("", key))[1])


# ---------------------------------------------------------------- number formatting (never in the model's favour)
def _cut(x: float, d: int, up: bool) -> float:
    f = 10 ** d
    return (math.ceil(x * f - 1e-9) if up else math.floor(x * f + 1e-9)) / f


def score(x, d=3):            # higher is better -> truncate
    return "–" if x is None else f"{_cut(x, d, False):.{d}f}"


def pct(x, d=1):              # a detection rate in percent, higher is better -> truncate
    return "–" if x is None else f"{_cut(x * 100, d, False):.{d}f}%"


def pct_low(x, d=2):          # a false-alarm rate, lower is better -> round up
    return "–" if x is None else f"{_cut(x * 100, d, True):.{d}f}%"


def up(x, d=2):               # time, size: lower is better -> round up
    return "–" if x is None else f"{_cut(x, d, True):,.{d}f}"


def n(x):
    return "–" if x is None else f"{int(x):,}"


def table(head: list[str], rows: list[list[str]], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(head) - 1)
    sep = ["---:" if a == "r" else ":---" for a in align]
    return "\n".join("| " + " | ".join(r) + " |" for r in [head, sep, *rows])


def bold_best(rows: list[dict], cols: dict[str, tuple]) -> dict[tuple[int, str], bool]:
    """(row index, column) -> True where the value AS DISPLAYED is the best of its column (ties are all bold).
    cols maps column -> (formatter, higher_is_better)."""
    best = {}
    for c, (fmt, hi) in cols.items():
        vals = [(float(fmt(r[c]).rstrip("%").replace(",", "")), i) for i, r in enumerate(rows) if r.get(c) is not None]
        if vals:
            target = (max if hi else min)(v for v, _ in vals)
            for v, i in vals:
                if v == target:
                    best[(i, c)] = True
    return best


def b(text: str, on: bool) -> str:
    return f"**{text}**" if on and text != "–" else text


def tuning_time(db: Store, m: dict) -> str:
    if m["tuning"] == "none":
        return "none"
    e = db.experiment(m["experiment_id"])
    if ((e.metrics or {}).get("tuning") or {}).get("from_cache"):
        return "reused¹"
    return up(m["tuning_s"], 1)


# ---------------------------------------------------------------- blocks
def blocks(res: dict, db: Store) -> dict[str, str]:
    out: dict[str, str] = {}
    sets = {d["dataset_id"]: d for d in res["datasets"]}
    short = {1: "unsw", 3: "cic"}

    # headline numbers for Part 1
    lines = []
    for d in res["datasets"]:
        sup = [m for m in d["models"] if m["family"] != "anomaly" and m["key"] != "autoencoder"]
        f1 = max(d["models"], key=lambda m: m["f1"] or -1)
        at1 = max((m for m in d["models"] if m["tpr_at_1pct_fpr"] is not None), key=lambda m: m["tpr_at_1pct_fpr"])
        fprs = [m["fpr"] for m in sup if m["fpr"] is not None]
        lines.append(f"| {d['name']} | **{score(f1['f1'], 4)}** ({name(f1['key'])}) | **{pct(at1['tpr_at_1pct_fpr'], 2)}** ({name(at1['key'])}) "
                     f"| {pct_low(min(fprs))} to {pct_low(max(fprs))} |")
    out["headline"] = ("| Dataset | Best overall score (F1) | Attacks caught when only 1 in 100 normal flows may raise an alarm "
                       "| False alarms at the models' own default settings |\n|:---|---:|---:|---:|\n" + "\n".join(lines))

    lo = []
    for d in res["datasets"]:
        g = d.get("loaco")
        if not g:
            continue
        mean = {k: v for k, v in g["mean_unseen_detection_rate"].items() if v is not None}
        if mean:
            k = max(mean, key=mean.get)
            lo.append(f"| {d['name']} | **{pct(mean[k], 2)}** ({name(k)}) | {len(g['columns'])} attack types, one hidden at a time |")
    out["headline_unseen"] = ("| Dataset | Never-seen attacks still caught (best average) | How it was tested |\n|:---|---:|:---|\n"
                              + "\n".join(lo)) if lo else "_The never-seen-attack experiments are still running._"

    # datasets
    rows = []
    for d in res["datasets"]:
        s = d["split_sizes"] or {}
        kept = sum(s.get(k) or 0 for k in ("train_before_resampling", "val", "test"))
        rep = (db.experiment(d["models"][0]["experiment_id"]).meta or {}).get("preprocessing_report") or {}
        cl, pl = rep.get("cleaning") or {}, rep.get("pipeline") or {}
        rows.append([d["name"], n(d["n_rows"]), "all" if d["row_budget"] is None else n(d["row_budget"]),
                     n(cl.get("duplicates_removed")), n(kept), n(pl.get("n_encoded")),
                     n(s.get("train_before_resampling")), n(s.get("val")), n(s.get("test")), str(d["seed"])])
    out["datasets"] = table(["Dataset", "Rows in file", "Row budget", "Duplicates removed", "After cleaning", "Features",
                             "Train", "Validation", "Test", "Seed"], rows)

    # full closed-set tables + performance
    for ds_id, d in sets.items():
        key = short.get(ds_id, f"ds{ds_id}")
        ms = d["models"]
        hi = {"f1": (score, True), "precision": (score, True), "recall": (score, True), "fpr": (pct_low, False),
              "tpr_at_1pct_fpr": (pct, True), "tpr_at_0.1pct_fpr": (pct, True), "roc_auc": (score, True), "pr_auc": (score, True)}
        best = bold_best(ms, hi)
        full_test = (d["split_sizes"] or {}).get("test")
        capped = {m["key"] for m in ms if m["test_rows"] and full_test and m["test_rows"] < full_test}
        rows = [[name(m["key"]) + ("²" if m["key"] in capped else ""), FAMILY.get(m["family"], m["family"]),
                 b(score(m["f1"]), best.get((i, "f1"))), b(score(m["precision"]), best.get((i, "precision"))),
                 b(score(m["recall"]), best.get((i, "recall"))), b(pct_low(m["fpr"]), best.get((i, "fpr"))),
                 b(pct(m["tpr_at_1pct_fpr"]), best.get((i, "tpr_at_1pct_fpr"))),
                 b(pct(m["tpr_at_0.1pct_fpr"]), best.get((i, "tpr_at_0.1pct_fpr"))),
                 b(score(m["roc_auc"]), best.get((i, "roc_auc"))), b(score(m["pr_auc"]), best.get((i, "pr_auc")))]
                for i, m in enumerate(ms)]
        out[f"closed_{key}"] = table(["Model", "Family", "F1", "Precision", "Recall", "False alarms (default)",
                                      "Recall @ 1% FPR", "Recall @ 0.1% FPR", "ROC-AUC", "PR-AUC"], rows, "ll" + "r" * 8) + (
            "\n\n² Scored on a fixed-seed, class-aware sample of "
            + " / ".join(sorted({n(m["test_rows"]) for m in ms if m["key"] in capped}))
            + f" of the {n(full_test)} test rows, because its prediction cost grows with the data (see Limitations)."
            if capped else "")
        perf = [[name(m["key"]), m["device"] or "cpu", n(m["train_rows"]), up(m["train_s"], 1), tuning_time(db, m), up(m["latency_ms_single"], 3),
                 n(m["throughput"]), up(m["size_mb"], 2), n(m["n_parameters"])] for m in ms]
        out[f"perf_{key}"] = table(["Model", "Device", "Training rows", "Training (s)", "Tuning (s)", "One flow (ms)", "Flows / s (batch)",
                                    "Size (MB)", "Parameters"], perf, "ll" + "r" * 7) + (
            "\n\n¹ The search result of an earlier identical run was reused, so no tuning time was spent in this run."
            if any(r[4] == "reused¹" for r in perf) else "")

        g = d.get("loaco")
        if g:
            cols = g["columns"]
            models = sorted(g["models"], key=lambda k: -(g["mean_unseen_detection_rate"].get(k) or -1))
            rows = []
            for k in models:
                cells = []
                for c in cols:
                    cell = g["cells"][k].get(c) or {}
                    v = cell.get("unseen_detection_rate")
                    cells.append(("…" if cell.get("status") != "completed" else pct(v, 0)) + ("*" if cell.get("high_variance") else ""))
                rows.append([name(k), *cells, f"**{pct(g['mean_unseen_detection_rate'].get(k))}**"
                             if g["mean_unseen_detection_rate"].get(k) is not None else "…"])
            out[f"loaco_{key}"] = table(["Model", *cols, "Mean"], rows)

    # cross-dataset
    c = res.get("cross")
    if c:
        rows = []
        for k in c["models"]:
            for col in c["columns"]:
                cell = c["cells"][k].get(col) or {}
                if cell.get("status") != "completed":
                    rows.append([name(k), c["column_labels"][col], "…", "…", "…", "…"])
                    continue
                ind, cr = cell.get("in_dataset") or {}, cell.get("cross_dataset") or {}
                rows.append([name(k), c["column_labels"][col], score(ind.get("f1")), score(cr.get("f1")),
                             pct(cr.get("recall")), pct_low(cr.get("fpr"))])
        out["cross"] = table(["Model", "Trained on → tested on", "F1 on its own test set", "F1 on the other dataset",
                              "Attacks caught (other)", "False alarms (other)"], rows, "ll" + "r" * 4)
    else:
        out["cross"] = "_The cross-dataset runs are still running._"

    # hardware of the recorded runs
    e = next(iter(db.experiments(status="completed", types=["closed_set"])), None)
    hw = ((e.meta or {}).get("hardware") or {}) if e else {}
    if hw:
        out["hardware"] = (f"{hw.get('gpu') or 'no GPU'}; {hw.get('cpu_physical')} CPU cores ({hw.get('cpu_logical')} threads); "
                           f"{hw.get('ram_gb')} GB RAM; {hw.get('platform')}; Python {hw.get('python')}, PyTorch {hw.get('torch')}, "
                           + ", ".join(f"{k} {v}" for k, v in (hw.get("libs") or {}).items()) + ".")
    # Paired results use the same match rules and unrounded observations as the Lab.
    from app.services.benchmark import benchmark
    repeat_rows = []
    for study in benchmark(db):
        paired = study["metrics"]["f1"]
        for side, model in (("a", "XGBoost"), ("b", "LightGBM")):
            f1 = paired[side]
            ci = f1["ci95"]
            repeat_rows.append([study["dataset"], model, str(f1["n"]), score(f1["mean"], 5), up(f1["std"], 5),
                                f"{score(ci[0], 5)} to {up(ci[1], 5)}" if ci else "–",
                                pct_low(study["metrics"]["fpr"][side]["mean"], 4)])
    out["repeats"] = table(["Dataset", "Model", "Paired seeds", "Mean F1", "F1 SD", "95% t-interval", "Mean FPR"],
                           repeat_rows, "llrrrrr") if repeat_rows else "_No matched runs._"
    from app.services.ablations import complete_blocks, contrasts, observations, summary
    observations_all = list(observations(complete_blocks(db)))
    studies = summary(observations_all)
    if studies:
        features, calibration = [], []
        labels = {"none": "All features", "variance": "Variance", "correlation": "Correlation",
                  "mutual_info": "Mutual information", "rfe": "Recursive elimination", "pca": "PCA"}
        rules = {"default": "Default (0.5)", "0.01": "1% FPR", "0.001": "0.1% FPR"}
        for study in studies:
            cells = {(r["selection"], r["point"]): r for r in study["cells"]}
            dataset = study["dataset"].split(" ")[0]
            model = name(study["model"])
            for selector, label in labels.items():
                default, calibrated = cells[selector, "default"], cells[selector, "0.01"]
                features.append([dataset, model, label, f"{default['n_features']:.1f}",
                                 score(default["f1"], 5), up(default["f1_sd"], 5), pct_low(default["fpr"], 3),
                                 pct(calibrated["recall"], 3), pct_low(calibrated["fpr"], 3)])
            for point, label in rules.items():
                r = cells["none", point]
                calibration.append([dataset, model, label, pct_low(r["val_fpr"], 4), pct_low(r["fpr"], 4),
                                    pct(r["recall"], 3), score(r["f1"], 5)])
        out["feature_ablation"] = table(["Dataset", "Model", "Method", "Mean inputs", "Default F1", "F1 SD",
                                         "Default FPR", "Recall at 1% budget", "Test FPR at 1% budget"],
                                        features, "lllrrrrrr")
        out["threshold_ablation"] = table(["Dataset", "Model", "Rule", "Validation FPR", "Test FPR", "Test recall", "Test F1"],
                                          calibration, "lllrrrr")
        tests = contrasts(observations_all)
        counts = []
        for family, label in (("features", "Feature selection"), ("thresholds", "Calibration")):
            group = [t for t in tests if t["family"] == family and t["p_holm"] is not None]
            counts.append([label, n(len(group)), n(sum(t["significant"] for t in group)),
                           up(min((t["p_holm"] for t in group), default=None), 4)])
        out["ablation_tests"] = table(["Holm family", "Paired tests", "Adjusted p < 0.05", "Smallest adjusted p"], counts)
    # Elapsed worker time includes preparation or reading the cache.
    names = {d.id: d.name for d in db.datasets()}
    kinds = {"closed_set": "Closed set including repeats", "loaco": "Leave-one-attack-out", "cross_dataset": "Cross-dataset",
             "ablation": "Feature ablation fits"}
    agg: dict[tuple, list] = {}
    for e in db.experiments(status="completed"):
        if e.experiment_type in kinds:
            k = (list(kinds).index(e.experiment_type), kinds[e.experiment_type], names.get(e.dataset_id, str(e.dataset_id)))
            agg.setdefault(k, []).append(e.duration_s or 0.0)
    out["runtimes"] = table(["Experiment", "Trained on", "Runs", "Recorded compute time (min)"],
                            [[k[1], k[2], str(len(v)), up(sum(v) / 60, 1)] for k, v in sorted(agg.items())], "llrr")
    # Phase 6 hybrid and its ablation, at the same 1% false-alarm budget (validation-calibrated)
    from app.experiments.hybrid import summary as hybrid_summary
    labels = {"supervised_only@0.01": "{s} alone", "anomaly_only@0.01": "{a} alone", "rule_based@0.01": "**Hybrid, rule-based (ours)**",
              "escalation@0.01": "Hybrid, confidence escalation", "override@0.01": "Hybrid, anomaly override", "weighted@0.01": "Hybrid, weighted score"}
    cols = (("f1", lambda x: score(x, 4), True), ("recall", lambda x: pct(x, 2), True), ("fpr", pct_low, False),
            ("unseen", lambda x: pct(x, 2), True), ("unseen_fpr", pct_low, False), ("cross_f1", lambda x: score(x, 4), True), ("cross_fpr", pct_low, False))
    for ds, tag in short.items():
        h = hybrid_summary(db, ds)
        if not h:
            continue
        rows = h["rows"]
        best = bold_best(rows, {c: (f, hi) for c, f, hi in cols})
        body = [[labels[r["variant"]].format(s=name(h["supervised"]), a=name(h["anomaly"]))] + [b(f(r[c]), best.get((i, c), False)) for c, f, _ in cols]
                for i, r in enumerate(rows)]
        other = sets.get(h["cross_test_dataset_id"], {}).get("name", "the other dataset")
        lat = h["latency"]
        out[f"hybrid_{tag}"] = (table(["Detector", "F1", "Attacks caught", "False alarms", f"Unseen attacks caught (mean of {h['n_folds']} folds)",
                                       "False alarms (hidden-type runs)", f"F1 on {other}", f"False alarms on {other}"], body)
                                + (f"\n\nThe hybrid scores {n(lat['rows'])} test flows in {up(lat['total_s'], 2)} s "
                                   f"({up(lat['us_per_row'], 2)} µs per flow, batch, {lat['device'].upper()}), both models and the fusion included." if lat else ""))
    counts = res["counts"]
    out["counts"] = (f"{counts['experiments_completed']} completed runs of {counts['models']} models on "
                     f"{len(res['datasets'])} datasets" + (f" ({counts['experiments_active']} still running)" if counts["experiments_active"] else ""))
    return out


def render(text: str, new: dict[str, str]) -> tuple[str, list[str]]:
    missing = []

    def sub(m: re.Match) -> str:
        name = m.group(1)
        if name not in new:
            missing.append(name)
            return m.group(0)
        return f"<!-- results:{name} -->\n{new[name]}\n<!-- /results:{name} -->"
    return re.sub(r"<!-- results:([\w]+) -->.*?<!-- /results:\1 -->", sub, text, flags=re.S), missing


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    s = Settings(read_only=True)
    db = Store(s)
    res = site.results(db)
    text = README.read_text(encoding="utf-8")
    new, missing = render(text, blocks(res, db))
    if missing:
        print("no data for:", ", ".join(missing))
    if a.check:
        sys.exit(0 if new == text else 1)
    README.write_text(new, encoding="utf-8", newline="\n")
    print("README.md tables updated")


if __name__ == "__main__":
    main()

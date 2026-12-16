"""Leave-one-attack-class-out (LOACO) evaluation (spec section 8, 'unseen attack' testing).

For a withheld category C:
  * every row of C is excluded from training AND validation (preprocessing fit, tuning, early stopping, thresholds and
    calibration therefore never see C) - rows are never dropped at random, which would leave C visible in training;
  * all rows of C are placed in the test split, next to the normal test rows (benign + the other, known attacks);
  * the model is trained on benign + the remaining attacks and we measure how much of C it still flags.

Wording: this measures generalisation to attack categories withheld from training. It is not real zero-day detection.
"""
from __future__ import annotations

from app.data.preprocessing import PreprocessingConfig
from app.evaluation.metrics import unseen_report
from app.experiments.closed_set import prepare
from app.experiments.common import Run, base_meta, base_metrics, fit_evaluate
from app.services.job_runner import RunContext


def run_loaco(ctx: RunContext, dataset_id: int, pre_cfg: PreprocessingConfig, run: Run, resume: bool = False) -> dict:
    if not pre_cfg.withheld_categories:
        raise ValueError("A leave-one-attack-class-out experiment needs at least one withheld category")
    d, _, _, prep, cached, key, art_pre = prepare(ctx, dataset_id, pre_cfg)
    lo = prep.report["loaco"]
    ctx.log("info", f"withheld {lo['withheld']}: {lo['withheld_rows_total']:,} rows kept out of training/validation "
                    f"({lo['moved_from_train']:,} from train, {lo['moved_from_val']:,} from validation), all evaluated in test")
    res = fit_evaluate(ctx, run, prep, pre_cfg.seed, ctx.settings, key, art_pre, resume)
    sc = res["_runtime"]["scores"]
    rep = unseen_report(sc["test_pred"], sc["test"], sc["test_cat"], pre_cfg.withheld_categories, res["fixed_fpr"])
    m = base_metrics(res, pre_cfg.task)
    m["unseen"] = rep
    m["unseen_detection_rate"] = rep["default_threshold"]["unseen_detection_rate"]
    f = lambda x, p=2: "n/a" if x is None else f"{x:.{p}%}"
    ctx.log("info", f"unseen detection rate ({', '.join(lo['withheld'])}): {f(m['unseen_detection_rate'])} on {rep['n_unseen']:,} rows; "
                    f"benign FPR {f(rep['default_threshold']['benign_fpr'], 3)}" + (f"  [{rep['note']}]" if rep["note"] else ""))
    return {"metrics": m, "meta": base_meta(prep, key, cached, d), "artifact_path": res["artifact_path"]}

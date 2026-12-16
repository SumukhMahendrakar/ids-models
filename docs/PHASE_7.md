# Phase 7 progress

## Approved repeat budget

The small comparison covers XGBoost and LightGBM on UNSW-NB15 and CIC-IDS2017. Seeds 1 through 5
use the original closed-set batch settings alongside the existing seed 42 runs. Each tree led the
original F1 comparison on one dataset. This selection followed inspection of the original scores,
so the comparison is exploratory. No repeat budget went to LOACO, transfer, hybrid or the other models.

## Reading the evidence

- The Benchmarking page matches each model to its own baseline protocol, ignoring the seed and tuning cache
  flag. It retains the latest matching observation per model and seed. Both sides must share the prepared
  split and test count. Unreliable 1% operating points are left out of that metric on both sides.
- Test F1, false-positive rate and recall at the 1% validation budget have a mean, sample SD and 95%
  t-interval. Repeated train and test splits overlap. These statistics describe variation across the
  selected seeds and cannot establish deployment performance.
- Two-sided paired Wilcoxon tests use matched seed outcomes. Rank-biserial correlation is positive
  when XGBoost tends to have higher values. For FPR, higher is worse. Holm correction spans the
  metric-by-dataset comparisons.
- Exact McNemar tests use the default 0.5 probability threshold on each full cached test split. The script
  checks all four confusion counts against each saved run before writing results/mcnemar.json.
  Odds ratios compare XGBoost-only correct decisions to LightGBM-only correct decisions. A zero cell
  triggers a 0.5 correction for the odds ratio. A separate Holm family spans the dataset and seed pairs.
  Test results are linked by both experiment IDs.
- Explainability uses each library’s native TreeSHAP contributions with the saved seed 42 trees and the
  demo samples. The samples include up to 400 test rows per true category. Global and per-category
  scores average absolute contributions. The individual example is the first sampled test index in
  each category. The generation script checks that the signed contributions plus the bias recover
  each raw model margin. Features refer to encoded columns. Attribution cannot establish cause.

## Observations from the completed repeats

All six seed pairs were available on each dataset. None of the six Wilcoxon comparisons reached
the 5% level after Holm adjustment. Of the twelve full-split McNemar tests, two remained significant
after correction. On CIC-IDS2017, seed 1 favoured XGBoost and seed 4 favoured LightGBM. The evidence
does not establish a consistent winner across seeds. See the generated README table for the means
and intervals and the Lab for individual scores and adjusted p-values.

## Rebuild

See the README for exact commands. The raw test cache is needed to regenerate McNemar results.
TreeSHAP uses the saved demo arrays, fitted pipelines and trained trees. The read-only viewer uses
the saved JSON files for both analyses and filters out stale record IDs.

## Remaining work

The research question 7 feature-selection and calibration ablations still need a defined experiment
matrix and compute budget. Broader repeats would need their own budget. Keep the current seed 42
tables separate from the paired comparisons.

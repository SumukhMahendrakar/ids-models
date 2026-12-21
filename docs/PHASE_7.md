# Phase 7 completion report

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

## Research question 7

The ablations use the same two boosted trees and the same six closed-set seeds on both datasets.
The matrix contains 24 existing all-feature controls and 120 additional fitted trees. Each control
and its five variants share a prepared split, training labels, validation rows, test rows, class
weights and tree settings. Each control ID refers to the corresponding model, dataset and seed.
The tuned parameters came from the original training search and were frozen before changing inputs.
This design measures the cost or benefit of changing representation under fixed settings. It cannot
tell us how each method would perform after separate tuning.

### Feature selection

The runner reuses the original encoder and scaling fitted on the training partition. It fits a new
selector on the resulting training matrix for each split. Both models use the same projection.
The existing preprocessing engine implements the following methods.

- Variance ranks columns after min-max scaling a training copy.
- Correlation retains columns in encoded order, rejecting absolute correlations above 0.95 with
  retained columns. It uses up to 100,000 training rows.
- Mutual information ranks columns on up to 50,000 training rows.
- Recursive feature elimination uses a random forest on up to 30,000 training rows.
- PCA fits on up to 200,000 training rows and returns components instead of original columns.

All methods except correlation keep half the encoded width, rounded down. The full input widths
are 60 on UNSW-NB15 and 69 on CIC-IDS2017. The fixed-width variants have 30 and 34 inputs respectively.
The control keeps the full training representation after the baseline cleaning and encoding steps.

### Threshold calibration

For every fitted tree we compared its default 0.5 threshold with two validation-derived thresholds.
The existing evaluator selects the highest recall allowed by the validation FPR budget of 1% or 0.1%.
The test split supplies the reported FPR, precision, recall and F1 at each chosen threshold.
The operation changes only the decision threshold. Probability calibration is outside this study.
The 432 rows in results/ablation_observations.csv cover 144 models at three operating points.
Rows with unreliable thresholds retain a reason and omit the affected test metrics.

### Statistics

All inputs gave the highest mean default F1 in all four model and dataset comparisons. PCA had the
largest drop. On UNSW-NB15 the 1% budget reduced false alarms and recall. On CIC-IDS2017 it raised
both because the default false-alarm rate was already below 1%. No difference reached the 5% level
after Holm adjustment. These comparisons do not establish equivalence.

- For feature selection, compare default F1 for each method to the all-feature control on the same seed.
- For calibration, compare test FPR and recall at each validation budget to the default on all inputs.
- Report mean signed changes (variant minus control), sample SD, 95% t-intervals, rank-biserial effects
  and paired two-sided Wilcoxon tests. There are two separate Holm families, 20 tests for selection
  and 16 for calibration. See results/ablation_tests.csv. The comparisons are exploratory and the
  original seed splits overlap. Six pairs give little power after adjustment.
- The Benchmarking page also shows the other combinations descriptively. It restricts each comparison
  to complete seed blocks with reliable thresholds. A full set of methods must link to the same control.

### Reproduction and verification

With the server stopped, run the following from the root using the backend environment after reproducing
the controls. The README describes the required data. Use only trusted model files.

~~~sh
python backend/scripts/run_ablations.py
python backend/scripts/ablation_results.py --verify
python backend/scripts/readme_results.py
~~~

The first command reuses cached control matrices and skips completed variants. The second replays
each saved tree against the exact original validation and test rows, applying its fitted selector,
checking the threshold and test metrics, and exporting both CSVs. The third updates generated tables.
On a fresh clone the saved JSON is sufficient for both the Lab and the CSV consistency check with
`python backend/scripts/ablation_results.py --check`. The replay step needs the full control caches.

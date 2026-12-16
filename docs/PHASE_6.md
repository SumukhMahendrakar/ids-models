# Phase 6: hybrid supervised + anomaly detector

## What was built

- `backend/app/models/hybrid/fusion.py` contains the fusion logic:
  - a benign-percentile scale shared by both components;
  - four fusion strategies (rule-based with four decision states, weighted score, confidence escalation, anomaly
    override);
  - the two ablation baselines (supervised alone, anomaly alone);
  - validation-only calibration for a false-alarm budget.
- `backend/app/experiments/hybrid.py` evaluates the hybrid on every completed split, without retraining. Splits
  covered: the baseline split of each dataset and every leave-one-attack-out fold.
  - **Headline pair:** chosen per dataset from closed-set *validation* metrics: the supervised model with the best F1
    (XGBoost on UNSW-NB15, LightGBM on CIC-IDS2017) and the anomaly detector with the best ROC-AUC (the autoencoder
    on both).
  - **All pairs evaluated:** all 15 pairs (5 supervised × 3 anomaly detectors) are scored and stored in `pairs`.
  - **Records:** one record of type `hybrid` per split (18 in all), holding every variant, its test metrics, its
    unseen-attack block and the count of each decision state per true category.
  - **Variants:**
    - each strategy uncalibrated (each component keeps its own threshold);
    - each strategy calibrated at 1% and at 0.1% false alarms;
    - the same for the two ablation baselines.
- `backend/scripts/run_hybrid.py` runs it all (UNSW-NB15 about 25 s, CIC-IDS2017 about 100 s on the training laptop).
  It needs `cache/prepared`, so it only runs on the machine that trained.
- README: a new section "The hybrid detector (Phase 6)" with two generated tables (`hybrid_unsw`, `hybrid_cic` in
  `readme_results.py`).
- `backend/tests/test_hybrid.py` adds 16 tests: decision states, the budget kept on validation for every strategy and
  both budgets, the hybrid catching a synthetic unseen class that the supervised model misses, and a leakage test
  (a corrupted test split leaves every calibrated parameter unchanged). The suite has 204 passing tests.

## Design decisions

- **Budget split.** Validation never contains the withheld attack types. An optimiser that trades the two components
  off on validation would therefore always give the supervised model the whole budget, which defeats the purpose.
  Instead, each component gets half of the false-alarm budget a priori. The shares are then shrunk until the
  combined *validation* rate is within budget.
- **Headline variant.** The headline ("ours") is the rule-based strategy at 1%, fixed before the results were seen.
  It is the conceptual flow in the architecture document.
- **Wording.** Suspicious and unknown verdicts are reported as anomalous candidates, never as confirmed attacks.

## Results (from `results/`; see the README tables)

- **CIC-IDS2017.** At the same 1% budget the hybrid catches more unseen attack types than LightGBM alone, with fewer
  false alarms.
- **UNSW-NB15.** The autoencoder is weak, and the hybrid is slightly below XGBoost alone.

The honest conclusion is that the hybrid helps where the anomaly detector separates new attacks from normal traffic,
and not otherwise.

## Not done (next steps)

- **Cross-dataset hybrid:** needs the cross-dataset test arrays, which are built in `experiments/cross_dataset.py`
  rather than cached.
- **Hybrid Lab page** on the website, plus an API endpoint. The records are already served by `/api/experiments`, but
  the Lab's experiment detail view has not been checked with `hybrid` records.
- **Hybrid inference latency.**

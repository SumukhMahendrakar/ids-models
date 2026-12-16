

## Session 8: Phase 6, hybrid detector

| # | What | Why |
|---|---|---|
| 1 | `models/hybrid/fusion.py`: benign-percentile scale, 4 fusion strategies (rule-based with 4 decision states, weighted, escalation, override), supervised-only and anomaly-only ablations | Architecture document, section 5.4 |
| 2 | Calibration on validation only, the false-alarm budget split evenly between the components | Validation has no unseen attacks; an optimiser would always starve the anomaly detector |
| 3 | `experiments/hybrid.py` + `scripts/run_hybrid.py`: evaluates saved models on every baseline and LOACO split, no retraining, one `hybrid` record per split (18), all 15 pairs stored | Cheap (about 2 min total), and the pair is chosen on validation before the test split is read |
| 4 | README section with generated tables (`hybrid_unsw`, `hybrid_cic`) | CIC-IDS2017: more unseen attacks caught than the supervised model alone at the same budget; UNSW-NB15: not. Reported as is |
| 5 | 16 tests incl. a leakage test (a corrupted test split leaves calibration unchanged) | |

Tests: 204 passing. Not done: cross-dataset hybrid, website page, latency.

## Session 9 — Phase 6 closeout and Phases 7 and 8 in progress

The two transfer evaluations and batch latency measurements already existed. The old handoff had
omitted them. The Hybrid detector page and Training monitor now expose all twenty analyses, including
component ablations and decision counts. Transfer evaluation checks the target cache hash prefix.
The final direct insert used to leave the Botnet record out of summary.csv. Completed insertions now
refresh it. The 214 completed JSON IDs and CSV IDs match one for one.

The approved repeat budget covered XGBoost and LightGBM on both datasets for five extra seeds.
A transient Windows sharing failure during UNSW seed 3 interrupted one XGBoost attempt. Its failed
record and log were moved to the local cache. The store now retries transient replacement failures.
The retry succeeded. The archive contains all twenty additional trained runs and their artifacts.
The reproduction script now supports a model subset and a blocking local run. Missing dataset uploads
on a fresh clone are restored by matching the full file hash.

Benchmarking links six paired observations per dataset to their original records. All twelve full-split
rescoring checks reproduced the confusion counts. TreeSHAP sums were checked against all four baseline
tree margins on the committed samples. See PHASE_7.md for findings and remaining ablations.

The Reports page generates CSV and PDF downloads from completed records. The owners requested results
exports first. The full submission still needs its fifteen required sections. See PHASE_8.md.

Verification included 216 passing backend tests, the production frontend build, browser checks at
390 and 1380 pixels, both downloads, a rendered Botnet report page and the generated README check.

## Session 10 — Phase 7 complete

Ran five feature methods against 24 frozen tree controls on both datasets across six seeds. The
120 new fits and the controls yield 432 observations at three decision thresholds and 36 paired tests.
Benchmarking now shows both ablations. The README uses generated tables inside the collapsed section.
All 224 backend tests and the production frontend build passed. See PHASE_7.md for the protocol.

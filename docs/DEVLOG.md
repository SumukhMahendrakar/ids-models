

## Session 8: Phase 6, hybrid detector

| # | What | Why |
|---|---|---|
| 1 | `models/hybrid/fusion.py`: benign-percentile scale, 4 fusion strategies (rule-based with 4 decision states, weighted, escalation, override), supervised-only and anomaly-only ablations | Architecture document, section 5.4 |
| 2 | Calibration on validation only, the false-alarm budget split evenly between the components | Validation has no unseen attacks; an optimiser would always starve the anomaly detector |
| 3 | `experiments/hybrid.py` + `scripts/run_hybrid.py`: evaluates saved models on every baseline and LOACO split, no retraining, one `hybrid` record per split (18), all 15 pairs stored | Cheap (about 2 min total), and the pair is chosen on validation before the test split is read |
| 4 | README section with generated tables (`hybrid_unsw`, `hybrid_cic`) | CIC-IDS2017: more unseen attacks caught than the supervised model alone at the same budget; UNSW-NB15: not. Reported as is |
| 5 | 16 tests incl. a leakage test (a corrupted test split leaves calibration unchanged) | |

Tests: 204 passing. Not done: cross-dataset hybrid, website page, latency.


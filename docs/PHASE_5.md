# Phase 5: Zero-day evaluation and the presentation site

## What it adds
- **Anomaly detectors**: Isolation Forest and One-Class SVM next to the autoencoder. They are fitted on benign training rows
  only. The alarm threshold is a percentile of benign validation scores.
- **Leave-one-attack-class-out (LOACO)**: one batch is models × withheld categories. Withheld rows never reach train or
  validation; they are added to the test set. The split report records how many rows moved.
- **Cross-dataset**: train on A, test on B (and B → A) over the features both datasets share. Nothing is fitted on B.
- **Metrics**: unseen detection rate, known-attack recall and benign FPR, at the default threshold and at fixed FPR.
  Score distributions are stored as well. Fewer than 30 unseen rows are flagged as high variance.
- **Zero-day lab** (Research lab → Zero-day lab): start LOACO or cross-dataset batches, follow their progress, and read
  the per-category matrix.

## Presentation site
Pages: Home, Live demo, How it works, Results, Detailed results, About. The Research lab sits behind them.
Every number on these pages is read from `results/` through `GET /api/site/results`, or computed live:

| Endpoint | What |
|---|---|
| `GET /api/site/status` | `starting` / `ready` / `error`; which datasets and models the demo has loaded |
| `POST /api/site/demo` | scores one test-set flow (random, of a chosen category, or by index) with every baseline model |
| `GET /api/site/results` | per dataset: the baseline row of each model, the best LOACO batch, the cross-dataset batch, counts |
| `POST /api/site/reload` | reloads the demo models (it also reloads by itself when new baseline runs finish) |

The demo loads models once, in a background thread at start-up. A "baseline" is the completed closed-set binary
configuration with the most models; per model, the newest run is used. Each verdict uses the threshold stored with the
run: the model's default, or the threshold tuned on validation data for 1% FPR. Feature values are shown in their original units: the scaler and
log transform are inverted, and one-hot columns are decoded. Since `cache/` is not committed, a fresh clone scores rows from
`results/demo/` instead: up to 400 test rows of every category, saved by the machine that trained.

## Running
`run.bat` (Windows) or `./run.sh` (macOS/Linux). The first run sets up `backend/.venv`; after that the script starts the
server and opens the browser. The built frontend (`frontend/dist`) is committed, so Node is not needed to run the site.
A read-only viewer (`IDS_READ_ONLY=1`) can serve the site while another process trains. It refuses every write except
the demo, and re-reads `results/` when it changes.

## Tests
`backend/tests/test_phase5.py` covers anomaly detectors, LOACO leakage, the cross-dataset feature space and the API.
`backend/tests/test_site.py` covers:
- the demo matching the stored records
- edge cases (out-of-range index, unknown category, unknown dataset)
- the results summary
- the read-only viewer
- lazy app creation
- the content types of the built files
- recovery of readable feature values

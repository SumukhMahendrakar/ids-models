# Handoff: where the project stands and how to continue

Read this first if you are picking up the project (person or AI agent). It is updated at every milestone; the
**Last updated** line says when. The history of *why* things are the way they are is in [DEVLOG.md](DEVLOG.md); the
user-facing description is in [../README.md](../README.md).

**Last updated:** 2026-12-16, after Phase 6 (hybrid detector evaluated on all baseline and LOACO splits).

## 1. Ground rules (do not break these)

- **Work only on the `v2` branch of `SumukhMahendrakar/ids-models`.** `main` is a frozen backup of the original work.
  Never commit to `main`, never push to it, never open or merge a pull request into it. `v2` is the final project.
- On `v2`, the repository root holds the original files from `main`, unchanged; this platform lives in `ids-platform/`.
  Do not edit the root files.
- **No invented numbers.** Every number in the UI, the README and reports comes from `results/` or is computed live. If
  a value is missing, show a dash or say so; never estimate. README tables are generated
  (`backend/scripts/readme_results.py`), never typed by hand, and never rounded in a model's favour.
- **No leakage.** Anything that learns from data is fitted on the training split only; thresholds and model selection
  use validation only; the test split is touched only for the final score.
- **Wording:** "generalisation to attack categories withheld from training", never "detects real zero-days".
- No personal details (names, student IDs, emails) in the README unless the project owners ask.
- After each phase: completion report (`docs/PHASE_n.md`), DEVLOG entry, update this file, wait for the owners' approval
  before starting the next phase.

## 2. Status

| Phase | Content | Status |
|---|---|---|
| 1 | Foundation, API, dataset upload and profiling | done |
| 2 | Dataset engineering, leakage-safe preprocessing | done, checked on the real files |
| 3 | 7 traditional models, async runner, tuning, persistence | done |
| 4 | 6 deep architectures (incl. autoencoder), checkpoints | done |
| 5 | Anomaly detectors, leave-one-attack-out (LOACO), cross-dataset, Zero-day lab | done |
| — | Presentation site (Home, Live demo, How it works, Results, Detailed results, About), one-command run, README | done |
| 6 | Hybrid detector, fusion, calibration, ablation | done (see `PHASE_6.md`); cross-dataset hybrid and a website page still open |
| 7 | Repeated seeds and statistics, SHAP explanations, benchmarking page | **next, not started** |
| 8 | Integration, PDF and CSV reports, final validation | not started |

**Experiments:** 174 completed runs, none failed, all committed in `results/`:
- baselines: 15 models on UNSW-NB15 and on CIC-IDS2017;
- LOACO: 8 models × 9 attack types (UNSW-NB15) and × 7 attack types (CIC-IDS2017);
- cross-dataset: 8 models in both directions.

Plus 18 `hybrid` records (one per split; `scripts/run_hybrid.py`, no retraining). The batches are in `docs/experiments/`. For the numbers, read the README tables or `results/summary.csv`.

**Tests:** 204 passing (`cd backend && .venv\Scripts\python -m pytest -q`, about 1.5 minutes).

## 3. Project map

- **Run and develop:** see the README (`run.bat` / `run.sh`; frontend dev with `npm run dev` in `frontend/`, proxy to 8000).
- **Storage, no database:** `core/store.py` keeps one JSON file per dataset (`results/datasets/`) and per run
  (`results/experiments/`), written atomically, with paths relative to the project folder. Other folders:
  - `results/models/` and `results/pipelines/` hold the artifacts (committed);
  - `cache/` holds re-creatable data (gitignored);
  - `data/` holds the uploaded CSVs (gitignored).
- **Raw data:** in the repository root's `datasets/raw/` (gitignored). `datasets/manifest_raw.json` lists SHA-256 hashes.
  - CIC-IDS2017 (dataset 3) is the 8 MachineLearningCVE day files joined in file-name order, header kept once.
  - UNSW-NB15 (dataset 1) is the official training-set CSV.
  - Dataset 2 (the UNSW-NB15 testing set) is registered but unused.
  - `backend/scripts/reproduce.py` rebuilds and registers both datasets and queues every batch.
- **Experiment types:** `experiments/closed_set.py`, `loaco.py`, `cross_dataset.py`, all through `common.fit_evaluate`.
- **Trainers:** `training/trainer.py` (traditional), `deep_trainer.py`, `anomaly_trainer.py`. All three produce the same
  result schema: metrics, fixed-FPR thresholds, timing and model info.
- **Model registries:** `models/traditional/registry.py`, `models/deep_learning/`, `models/anomaly_detection/registry.py`.
  `models/hybrid/fusion.py` holds the fusion strategies; `experiments/hybrid.py` evaluates them on saved models.
- **Site backend:** `services/demo.py` (live demo; a "baseline" is the completed closed-set binary configuration with the
  most models, newest run per model) and `api/site.py` (summary for the charts).
- **Frontend:** `frontend/src/pages/*.tsx` (one file per page); all API calls in `src/api.ts`. The built site is
  committed in `frontend/dist`, so **rebuild it (`npm run build`) after any frontend change**.

Baseline configuration used for all results:
- binary task, seed 42, stratified 70/10/20 split;
- standard scaler, class weights, no feature selection;
- random-search tuning: 8 candidates, 3-fold CV, at most 100k rows; for deep models, 3 trial epochs;
- CIC-IDS2017 limited to a 1,000,000-row class-aware budget;
- LOACO and cross-dataset runs are untuned;
- Heartbleed (11 rows) is excluded from LOACO.

## 4. Gotchas learned the hard way

- **Never edit backend code while a training server is running.** Models are imported lazily, so a half-edited module
  breaks the queued runs. Stop the server first, or run a second read-only viewer (`IDS_READ_ONLY=1`, another port) to
  look at results.
- **GPU:** `pip install -r requirements.txt` gives CPU PyTorch. The training machine (RTX 4060 Laptop) uses
  `torch 2.11.0+cu128`, installed into `backend/.venv` by hand.
- **Windows:** `.gitattributes` keeps `run.bat` CRLF (labels break with LF) and `run.sh` LF.
  - In PowerShell 5.1, write commit messages to a file without a BOM (`[IO.File]::WriteAllText(..., UTF8Encoding($false))`)
    and use `git commit -F`. Commit `a0782a8` has a BOM in its subject; it is harmless and left alone.
- Saved models store their preprocessing path relative to the project (`experiments/common.portable_path`).
  `scripts/portable_artifacts.py` fixed the older files. Never let absolute machine paths into `results/`.
- `cache/` is not committed, so a fresh clone has no prepared test arrays. The demo falls back to `results/demo/*.npz`,
  which is written automatically by a non-read-only server when it loads a full split.
- After new runs, regenerate the README tables (`backend/scripts/readme_results.py`; `--check` exits 1 if they are out
  of date) and commit `results/` together with them.

## 5. Phase 6 (done) and what is left of it

See `PHASE_6.md`. In short:
- the hybrid is a supervised model plus the autoencoder;
- four fusion strategies, calibrated on validation with the false-alarm budget split evenly between the two parts;
- the headline variant is rule-based at 1%;
- the pair is chosen on closed-set validation.

**Results:** on CIC-IDS2017 the hybrid catches more unseen attack types than the supervised model alone at the same
budget; on UNSW-NB15 it does not. Report this honestly. The README tables are generated.

**Open items** (small, do them before or alongside Phase 7):
- hybrid on the cross-dataset directions;
- a Hybrid page on the website (the frontend has no view of `hybrid` records yet; check that the Lab's experiment
  detail view does not break on them);
- hybrid inference latency.

## 6. Next

- **Phase 7:** repeated runs over several seeds (store every run, not only averages). Then:
  - mean, standard deviation and confidence intervals;
  - Wilcoxon signed-rank and McNemar tests, effect sizes, multiple-comparison correction;
  - SHAP global, per-class and per-sample explanations, labelled as attribution, not cause;
  - the Benchmarking page;
  - research question 7: feature selection and calibration ablations (the preprocessing engine already supports
    variance, correlation, mutual information, RFE and PCA).

  Decide the seed budget with the owners first; 5 seeds of every experiment is most of a day of compute.
- **Phase 8:** PDF and CSV reports containing only recorded results, the "fifteen required report sections" from the
  original specification (the list is not in this repository: ask the owners), and a final validation pass.

## 7. Open decisions (ask the owners)

- License: none chosen. The README says "all rights reserved" until then. Check the college's policy first.
- Phase 7 scope: number of seeds and which models.
- Submission deadline, to plan Phases 6–8.
- The list of the fifteen report sections for Phase 8.

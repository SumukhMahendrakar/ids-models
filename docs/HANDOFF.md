# Handoff: where the project stands and how to continue

Read this first if you are picking up the project (person or AI agent). It is updated at every milestone; the
**Last updated** line says when. The history of *why* things are the way they are is in [DEVLOG.md](DEVLOG.md); the
user-facing description is in [../README.md](../README.md).

**Last updated:** 2026-12-16, Phase 7 complete, including the feature and threshold ablations. Phase 8 exports are available.

## 1. Ground rules (do not break these)

- **Work only on the `v2` branch of `SumukhMahendrakar/ids-models`.** `main` is a frozen backup of the original work.
  Never commit to `main`, never push to it, never open or merge a pull request into it. `v2` is the final project.
- The platform occupies the root of `v2`. The original code stays on `main`.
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
| 6 | Hybrid detector, fusion, calibration, ablation | done including transfer, batch timings, Hybrid Lab and monitor |
| 7 | Repeated seeds, statistics, TreeSHAP, benchmarking and ablations | done, see [PHASE_7.md](PHASE_7.md) |
| 8 | Integration, PDF and CSV reports, final validation | results exports ready, see [PHASE_8.md](PHASE_8.md) |

**Archive** — 334 completed records. All 334 IDs occur once in results/summary.csv.

- 314 trained runs include 30 original closed-set runs, 20 additional closed-set runs, 120 feature ablation
  runs, 128 LOACO fits (8 models on 9 UNSW and 7 CIC categories) and 16 cross-dataset runs.
- 20 hybrid evaluations reuse existing artifacts. These include 2 closed-set splits, 16 LOACO folds and
  both transfer directions. The CIC Botnet record d4fdf5ad is present in both CSV and JSON.
- The baseline and hybrid tables still use seed 42. The repeat study uses seeds 1, 2, 3, 4, 5 and 42.
- All 224 backend tests passed on Windows. The production site build includes the new Lab pages.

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

Original baseline configuration
- binary task, seed 42, stratified 70/10/20 split;
- standard scaler, class weights, no feature selection;
- random search with 8 candidates and up to 100k rows. Traditional models use 3-fold CV. Deep models
  use 3 trial epochs and a training holdout. The baseline autoencoder fits benign rows and uses labelled
  holdout ROC-AUC for selection. Isolation Forest and One-Class SVM skip tuning.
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

## 5. Phase 6 completion

See [PHASE_6.md](PHASE_6.md). The headline pair uses closed-set validation F1 and ROC-AUC with
rule-based fusion at a 1% validation false-alarm budget. The mean withheld-category detection rate
improves on CIC-IDS2017 but falls slightly on UNSW-NB15 versus the supervised component alone.
Both transfer directions perform poorly. Batch timings exclude preprocessing.

Use **Research lab → Hybrid detector** to inspect any split or open a hybrid record in the Training
monitor. To recompute the evaluations with the server stopped, run backend/scripts/run_hybrid.py in
the backend environment. It replaces matching records and requires the prepared splits and transfer
cache. Completed inserts now refresh the summary immediately, including the final replacement.

## 6. Phase 7 completion and Phase 8 integration

The owners approved five additional seeds on a small subset and results exports. The subset was chosen
after the original results, so the paired comparison is exploratory. The approved runs are complete.
Avoid requeuing them unless another reproduction is intended. See the README for the exact commands.

- **Benchmarking** uses app/services/benchmark.py for matched summaries, Wilcoxon tests and Holm
  adjustment. backend/scripts/paired_tests.py verifies the full-split confusion counts and regenerates
  results/mcnemar.json. It requires the prepared cache.
- **Explainability** uses results/tree_shap.json from backend/scripts/tree_explanations.py.
  The global, category and example views use sampled test flows and encoded inputs.
- **Ablations** in Benchmarking compares five feature methods with all inputs and compares the 0.5
  decision threshold with the 1% and 0.1% validation budgets. See [PHASE_7.md](PHASE_7.md).
  The 120 fitted variants reuse the tuned settings and splits of 24 tree controls. Calibration reuses
  the same scores. It adds no trained models. Each ablation JSON has an explicit control ID.
  The analysis CSVs contain 432 operating points and 36 paired tests. Use
  `python backend/scripts/ablation_results.py --check` to check both CSVs without training.
  To rebuild, stop the server and use the README commands, including `--verify` for replay.
- **Reports** exports CSV and PDF through app/api/research.py. Cross-dataset exports show target
  performance. The full submission report still needs the specified fifteen sections.
- **Verification** uses the backend virtual environment. Run `python -m pytest -q` in `backend/`,
  `npm run build` in `frontend/` and `python backend/scripts/readme_results.py --check` at the root.
  Exercise the four Lab views in read-only mode. Missing uploads can be restored by matching their
  full SHA-256 against dataset metadata.

## 7. Open decisions and next work

- Phase 7 is complete for the two-model closed-set study. Additional models, wider seed coverage and
  retuning per feature method would be extensions requiring a separate compute decision.
- Obtain the fifteen required report headings and deadline, then integrate the submission report and
  perform final end-to-end validation on a clean checkout.
- The license remains undecided. Check the college policy first.

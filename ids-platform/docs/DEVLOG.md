# Development Log (what was done, and why)

## Phase 1 — Foundation and architecture  (status: complete, approved)

| # | What | Why |
|---|------|-----|
| 1 | Inspected environment: project dir empty, only the synopsis PDF present; Python 3.12, Node 22 | Spec step 12 requires inspecting existing resources before building. Greenfield build. |
| 2 | Created `backend/` with the exact package layout from spec §15 (empty packages for later phases) | Later phases drop into a fixed structure; avoids refactors that would break the "working app at every phase" rule. |
| 3 | `core/config.py`: env-driven settings, SQLite default | One place for paths/limits; `IDS_DATABASE_URL` lets us move to PostgreSQL later (spec §14). |
| 4 | `core/logging.py`: JSON-line structured logs | Spec §17 requires structured logging; later feeds the Training Monitor's log view. |
| 5 | `core/database.py`: SQLAlchemy 2 ORM, tables `datasets` and `experiments`, WAL mode | Persistent results across restarts (§14). `experiments` table is created now (empty) so the dashboard queries real rows from day one. |
| 6 | `data/ingestion.py`: streamed, content-hashed uploads, filename sanitising, size cap | Multi-GB CIC-IDS2017 files must not be loaded into RAM; SHA-256 gives dataset version/source tracking (§3.10) and duplicate detection. |
| 7 | `data/validation.py`: single-pass chunked profiler (missing, ±inf, negatives, duplicates via row hashes, constant features, feature types, class distribution) | Covers §3 items 2-8. Descriptive only, never fits or mutates anything, so it is leakage-safe by construction. |
| 8 | `data/dataset_mapping.py`: label-column *detection* only | Prefers `attack_cat` over `label` (UNSW-NB15 has both). Deliberately does NOT map/merge categories: that must be explicit and documented (§3), so it is Phase 2. |
| 9 | API: `/api/datasets` (upload, list, detail, preview, delete), `/api/experiments` (+`/summary`), `/api/health` | Phase 1 deliverable; OpenAPI docs auto-generated at `/docs`. |
| 10 | `/summary` derives best model / FPR / unseen rate from stored experiment rows; returns `null` when none exist | Directive 4: no fabricated results. Tested with injected rows. |
| 11 | 11 pytest tests on synthetic data (profiling, chunk aggregation, upload, versioning, duplicate rejection, bad files, persistence across restart, summary honesty) | Spec §17. Synthetic data is used for software testing only. |
| 12 | Frontend: Vite + React + TypeScript + Tailwind v4 + Recharts; Dashboard and Dataset Explorer; other 8 pages listed in nav as "Phase N" stubs | Page 1 and 2 are Phase 1/2 scope; stubs make the nav match the spec but show no data. |
| 13 | Live smoke test: real server, real upload, 409 on duplicate, restart, data still present | Verifies the acceptance criterion beyond unit tests. |

### Architectural decisions
- **Synchronous profiling inside the upload request** (FastAPI runs it in a threadpool). Simple and correct for Phase 1; very large files will make the request slow. Moving to background jobs is planned with the async experiment runner (Phase 3) and will reuse `profile_csv` unchanged.
- **Duplicate upload = HTTP 409 by SHA-256**; same name + new content = version N+1.
- **Failed validation deletes the stored file** so the datasets folder only holds registered data.
- **Profile stored as JSON** in the dataset row: cheap, and the schema can evolve without migrations during research.

### Dependencies
Backend: fastapi, uvicorn, sqlalchemy, pandas, numpy, python-multipart, pytest, httpx.
Frontend: react, recharts, vite, tailwindcss v4, typescript.

### Known limitations
- CSV / `.csv.gz` only. Parquet and ARFF (NSL-KDD native format) are not yet supported.
- Duplicate detection uses 64-bit row hashes (collision probability negligible but non-zero).
- Profiling treats a column as numeric only if every chunk parses numeric.
- No auth: single-user local research tool by design.
- No real CIC-IDS2017 / UNSW-NB15 files were available in this environment, so Phase 1 was validated on synthetic data only. Real files should be uploaded on your machine; the profiler is chunked for them but untested at multi-GB scale.
- Frontend bundle is >500 kB (Recharts); acceptable for a local tool.

### Remaining / next
Phase 2: cleaning pipeline, scalers, encoders, feature selection, imbalance handling, leakage-safe pipelines, explicit CIC<->UNSW category and common-feature mapping.


---

## Phase 2 — Dataset engineering and preprocessing  (status: complete, approved)

| # | What | Why |
|---|------|-----|
| 1 | `data/dataset_mapping.py` rewritten as **dataset adapters**: family detection (CIC-IDS2017 / UNSW-NB15 / generic), explicit raw→standard label tables, `attach_labels()` | Spec §3: originals kept, no silent merging. Standardised labels go into separate columns (`__raw_label__`, `__category__`, `__binary__`). Unmapped labels raise `UnmappedLabelError` (or are dropped and *reported* with `on_unmapped="drop"`); nothing is guessed. |
| 2 | Label normalisation collapses punctuation (`Web Attack – XSS` = `Web Attack \ufffd XSS` = `web attack xss`) | The public CIC-IDS2017 CSVs contain a mojibake character in the web-attack labels; exact string matching would break on real files. |
| 3 | Standard categories stay **dataset-faithful**: DoS and DDoS are separate; web-attack "Brute Force" → WebAttack, not BruteForce | Different meanings must not be combined. |
| 4 | Separate, documented **cross-dataset family map** (`DoS_DDoS`, `Reconnaissance`, plus CIC-only / UNSW-only lists), each marked exact/approximate with a rationale | Cross-dataset evaluation needs a coarser common vocabulary; keeping it separate from the standard categories makes the approximation explicit. Attacks without a counterpart still count as "Malicious" in binary cross-dataset runs. |
| 5 | `data/common_features.py`: 9 base + 4 derived + 2 optional protocol features with explicit unit conversion (CIC µs → s / ms) and identical derivation in both datasets; `EXCLUDED` list with reasons | Spec §3 critical requirement: never concatenate incompatible columns. Ports/IPs/timestamps/ids are excluded because they identify the testbed, not behaviour. Zero-duration flows use a 1 µs floor so rates are finite. |
| 6 | `compatibility()` reports which common features resolve in each dataset and what is missing | If an alias is wrong for your real files the gap is visible, not silent. |
| 7 | `data/preprocessing.py`: `PreprocessingConfig` (validated, hashable), stateless `clean_frame`, seeded stratified `make_splits`, fitted `PreprocessingPipeline`, `apply_imbalance`, orchestrator `prepare_experiment` | Reusable engine rather than notebook code (directive 3). Every experiment can store `config_hash` + seed. |
| 8 | **Leakage design**: constant detection, imputation, log/scale, one-hot, variance/correlation/MI/RFE/PCA selection, and SMOTE/over/under sampling are all fitted on the train partition only. Only stateless row cleaning (inf→NaN, physically-invalid negatives→NaN, exact-duplicate removal) runs before the split | Spec §4 "mandatory". Dedup *before* the split prevents identical rows landing in train and test. |
| 9 | Near-constant threshold defaults to 1.0 (drop only exactly-constant features) | A 99.9%-constant feature can be the discriminating signal for a rare attack, which matters for the unseen-attack study. Lowerable per run. |
| 10 | Rare classes (<4 rows) are pooled for stratification only, with a warning; SMOTE falls back to random oversampling with a warning when a class has <2 samples; oversampling is capped by `max_resampled_rows` | Avoids crashes without silently changing behaviour; avoids exploding memory on CIC-IDS2017 (~2.8M rows). |
| 11 | `load_frame()`: chunked, optional class-aware sample (classes <5,000 rows kept whole), float32 downcast | Lets a laptop process the large CIC files; rare attacks like Heartbleed are not sampled away. Sample prior differs from population and is reported. |
| 12 | `data/feature_engineering.py` + `/analysis`: MI ranking, variance ranking, correlation heatmap/pairs, PCA variance. Cached on disk | Dataset Explorer "feature analysis visualisations". Labelled *exploratory*: never used to choose experiment features. |
| 13 | API (`api/preprocessing.py`): `/mapping`, `PUT /family`, `/analysis`, `POST|GET /preprocess`, `/compatibility`. Reports + fitted pipeline (`artifacts/preprocessing/*.joblib`) persist | Reproducibility and persistence (§14). Router registered before `/{dataset_id}` so `/compatibility` isn't captured as an id. |
| 14 | UI: Dataset Explorer now has tabs (Profile, Labels and mapping, Feature analysis, Preprocessing, Cross-dataset) | Deliverable "dataset explorer + feature analysis visualisations". Preprocessing tab shows the cleaning stats, splits, per-split class counts, selected features and the leakage audit. |
| 15 | **Bug found and fixed**: the Phase 1 validation handler returned HTTP 500 when pydantic put a `ValueError` object into the error context | Surfaced by a Phase 2 test; handler now returns sanitised errors with 422. |
| 16 | **Pandas 3 pitfall avoided**: `groupby.apply` drops the grouping column, so sampling uses explicit per-group concat | Would have silently removed the category column. |

### Tests (48 total, all passing; 37 new)
- Label standardisation (mojibake, DoS vs DDoS, unmapped error/drop, UNSW blank-label rule), family detection and cross-dataset families.
- Cleaning (inf, invalid negatives but *not* Init_Win -1 sentinels, duplicates, conflicting duplicates).
- Splits: reproducible, disjoint, stratified, seed-sensitive, rare-class warning.
- **Leakage tests (the important ones):** for every selection method (none, variance, correlation, mutual_info, rfe, pca) with SMOTE on, replacing the *test split's* features with garbage leaves every fitted quantity (scaler mean, imputer medians, kept features, dropped constants, selected names) and the entire training and validation matrices **bit-identical**. Also: imputer medians equal an independent recomputation from train rows only and differ from the full-data medians; train matrix is centred while test is not; resampling changes only the training set (test/val identical across strategies).
- Feature selection output sizes; correlation filter; imbalance strategies and guards.
- Common features: unit conversion, identical derivations (same physical flow gives the same vector from either schema), zero-duration safety, missing-column reporting, shared feature names across both datasets.
- Acceptance: CIC-like and UNSW-like data, binary and multiclass, reproducible for equal seeds, different for different seeds.
- API: mapping, family override, preprocess persistence, unmapped→422, analysis, compatibility.
- Live run on a real server with both schemas, including restart persistence.
- Rough timing, 300k rows × 70 features: ~7 s base pipeline, ~19 s mutual information, ~53 s RFE.

### Dependencies added
scikit-learn, imbalanced-learn, joblib (pydantic comes with FastAPI).

### Known limitations
- **Real data not available here.** CIC-IDS2017 and UNSW-NB15 were not present, so tests use schema-faithful synthetic frames. The column aliases and label names were written from the public schemas and my knowledge of them; run `/compatibility` and `/mapping` on your real files first and tell me about any unresolved column or unmapped label before Phase 3.
- Preprocessing runs synchronously inside the request (RFE on large data is slow). The async job runner arrives with Phase 3.
- NSL-KDD, CIC-IoT-2023 and ToN-IoT have no dedicated adapters; they fall back to the **generic** adapter (original labels as categories, benign names matched case-insensitively, binary task). A proper taxonomy for them is deferred, not substituted.
- `feature_space="common"` needs the CIC-IDS2017 or UNSW-NB15 families.
- The UI was verified by TypeScript typecheck and production build, not by visual inspection in a browser; please look at the new tabs and report layout problems.
- Variance selection thresholds are applied to a min-max-scaled copy so the threshold is comparable across features.

### Remaining / next
Phase 3: seven traditional ML models, async experiment runner, tuning (RandomizedSearchCV/GridSearchCV with stratified CV), model persistence, training/inference timing, experiment records, Model Laboratory and Training Monitor pages.


---

## Phase 3 — Traditional ML, large-data handling, async experiments  (status: complete, approved)

Trigger: the real CIC-IDS2017 has ~2M rows, so scale became a design input rather than an afterthought. See `docs/LARGE_DATASETS.md`.

| # | What | Why |
|---|------|-----|
| 1 | Restored the project from the Phase 2 zip (the sandbox working directory is reset between sessions) and re-verified 48 tests before changing anything | Always start from a known-good baseline |
| 2 | **DB migration** (`_migrate`): new experiment columns (family, stage, progress, error, artifact, duration, parent, meta) are added in place with `ALTER TABLE` | `create_all` never alters existing tables; users who already ran Phases 1-2 must not lose data. Tested on a legacy-schema database |
| 3 | **Parquet cache** (`frame_cache.py`): CSV converted once, chunked, atomic write, float64 kept | Parse a ~1 GB CSV once instead of per run; exact duplicate detection stays exact |
| 4 | **Memory-lean preprocessing**: column-wise inf/negative cleaning, no whole-frame copies, conflict check on a 2-column frame, float32 after dedup, batched transform | The measured cost is ~3.4 KB/row; the previous version would have been markedly higher at 2M rows |
| 5 | **Class-aware sampler** shared by the loader and `max_rows`: rare classes whole, others at one common rate | Equalising classes would silently change the class prior, and precision/accuracy depend on it. FPR/TPR are prior-independent, but we keep the prior anyway |
| 6 | **Prepared-data store**: arrays + report + fitted pipeline keyed by dataset hash + config hash; `COMPLETE` marker written last | Preprocessing runs once; all models see identical matrices (fair comparison); half-written caches are never trusted |
| 7 | **Registry of 7 algorithms** with defaults, random and grid spaces, class-weight mode, and scale caps (SVM train 50k/tune 8k/score 100k; KNN train 200k/tune 30k/score 100k; others full) | Spec section 5 plus a documented answer to the "equal budgets where constraints prevent it" requirement. Caps are written into each experiment record |
| 8 | **Tuning engine**: RandomizedSearchCV / GridSearchCV, stratified CV, scoring chosen per task, same candidates x folds for every model, tuning on a train-only class-aware subsample, progress per fit, cancellation, content-keyed cache | Equal tuning effort; test/validation never influence hyperparameters; the Training Monitor can show real progress |
| 9 | **Trainer**: label remapping so boosting works when a class is absent from the training split; timings (train, single-sample latency, batch latency, throughput), process peak RSS, model size, hardware/library metadata, joblib artifact | Spec sections 5 and 11 |
| 10 | **Metrics module**: accuracy, precision, recall, specificity, FPR, FNR, F1, ROC-AUC, PR-AUC, confusion matrix, macro/weighted averaging, per-class; **fixed-FPR operating points with thresholds taken from validation only**, flagged unreliable when too few benign validation rows exist | FPR is the project's primary metric. Multiclass runs also report a Benign-vs-attack view so FPR is comparable across tasks |
| 11 | **Job runner** (worker thread), persistent status/progress, JSONL logs, cooperative cancel, 'interrupted' marking on restart | Spec section 15/16: asynchronous runs, status tracking, no loss of results on restart |
| 12 | **Experiment manager + API**: batch create (one experiment per model), list/filter, detail, logs, cancel, reproduce (re-runs with identical config and seed, tuning cache bypassed), compare, export JSON, delete; `/api/models/catalog`, `/hardware`, `/estimate` | Spec section 14 (history, comparison, reproduction, export) |
| 13 | **Dashboard rule fix**: 'best FPR' counts only models with recall >= 90% | A model that flags nothing has FPR 0 and would otherwise "win". Caught while designing the summary |
| 14 | `scripts/scale_probe.py` and the pre-run RAM estimate | Lets you measure your own file before a long run |
| 15 | Deleting a dataset also removes its Parquet / prepared / pipeline / analysis caches | They can reach GBs; experiment records and models are kept |
| 16 | UI: Model Laboratory, Experiment Configuration, Training Monitor (progress, live log, ROC on a log-FPR axis with 0.1%/1% marks, fixed-FPR table, confusion matrix, cost panel, tuning summary, sortable benchmark table). Dashboard shows running count | Phase 3 deliverables |

### Tests: 90 total, all passing (42 new)
Metric values on hand-computed cases; fixed-FPR threshold independent of test scores; unreliable operating points flagged; sampler (rare kept, ratio preserved, deterministic); Parquet cache (idempotent, faithful to CSV); prepared store (hit/miss/seed/incomplete); all 7 algorithms binary and 7 multiclass; **saved model reproduces the stored confusion matrix exactly**; class missing from training; caps applied and recorded; tuning budget equal across models, progress monotone, cancellable, task-aware scoring, cache; job runner (success, failure with traceback, cancel running and queued, throttled progress, restart marks interrupted); legacy-database migration; API end to end (batch, shared prepared data, compare, summary from stored rows, reproduce gives identical metrics, export, delete, validation errors, failure recorded with reason); RAM estimate; dataset delete cleans caches.

### Live checks
Real server: 7 models launched as a background batch, progress observed, all completed; `kill -9` mid-run then restart: unfinished jobs marked interrupted, completed ones intact, dashboard derived from stored results. Scaling measured at 100k/300k/600k rows (see LARGE_DATASETS.md).

### Dependencies added
xgboost, lightgbm, pyarrow, psutil, scipy (explicit).

### Known limitations
- **Not run on your real 2M-row file.** The sandbox has 1 CPU and 3 GB RAM, so I measured up to 600k synthetic rows and extrapolated linearly. Run `scripts/scale_probe.py` on your machine first.
- Synthetic data is easy (F1 about 0.99 for most models); the numbers shown in tests say nothing about real CIC-IDS2017 performance.
- A `fit()` already in progress cannot be cancelled; cancellation happens between stages and tuning fits.
- The runner is in-process: stopping the server stops the job (it is marked interrupted; the prepared-data and tuning caches make a re-run cheaper). No mid-fit checkpointing for classical models (deep-model checkpointing is Phase 4).
- SVM and KNN default to capped training and scoring subsamples (recorded in each result).
- 'Peak RAM' is process-wide.
- Experiment Configuration shows later experiment types disabled; LOACO and cross-dataset arrive in Phase 5, hybrid and ablation in Phase 6.
- The UI passed typecheck and build but I could not render it in a browser here.

### Remaining / next
Phase 4: six deep-learning architectures (MLP, 1D-CNN, LSTM, GRU, autoencoder, CNN-LSTM) with early stopping, scheduling, checkpointing and resume, GPU use when available, learning curves; same job runner, prepared-data store and metrics.


---

## Phase 4 — Deep learning  (status: complete, awaiting approval)

| # | What | Why |
|---|------|-----|
| 1 | Restored the project from the Phase 3 zip again (sandbox resets) and re-verified 90 tests; installed PyTorch 2.15 (CPU) one dependency at a time because the CUDA wheels exceeded the sandbox disk | Known-good baseline first; PyTorch chosen over TensorFlow for research flexibility and simple GPU use |
| 2 | `models/deep_learning/config.py`: validated `DeepConfig` (layer sizes, optimiser, LR, batch size, epochs, early stopping, scheduler, device, AMP, feature order, rows per epoch) and `DeepRunConfig`; **no torch import** | Spec section 6 configurability. Keeping config/registry torch-free means the API starts fast and the traditional models keep working if PyTorch is absent |
| 3 | `architectures.py`: **MLP** (Linear/BatchNorm/ReLU/Dropout), **1D-CNN** (Conv1d, BN, activation, MaxPool, FC head; pooling skipped when the sequence gets too short, so any feature count works), **LSTM** and **GRU** (features laid out as `seq_chunk`-sized steps, zero-padded), **CNN-LSTM**, **Autoencoder** (encoder, latent layer, mirrored decoder, per-row reconstruction error) | The six required architectures |
| 4 | **Feature ordering for sequence/conv models**: `pipeline` (preprocessing order) or `mi_desc` (descending mutual information with the label), computed on a **training subsample only** | Spec C asks for a documented ordering. Flow features have no natural time order, so the ordering is an explicit, leakage-safe choice and the docs say plainly that the "sequence" is artificial |
| 5 | `deep_trainer.py` training loop: optimisers (Adam, AdamW, SGD+momentum, RMSprop), schedulers (plateau, cosine, step, none), gradient clipping, class-weighted loss, optional mixed precision, early stopping on validation loss with best-weight restoration, per-epoch history (train/val loss, val F1, LR, seconds) | Spec section 6 list |
| 6 | **Epoch = rotating sample of `rows_per_epoch` rows** (default 300k; 150k for recurrent), a stateless function of (seed, epoch) that cycles through every row exactly once per cycle | With ~2M training rows a literal epoch is far too long for progress, checkpoints and cancel granularity; statelessness also makes resume exact |
| 7 | `checkpoint_manager.py`: `last.pt` rewritten atomically after **every epoch** (model, optimiser, scheduler, history, early-stopping counters, RNG state), `best.pt` for best weights, configuration **fingerprint** check on resume | Spec directive 8: resumption of interrupted training. A mismatched config/dataset/seed is refused instead of silently continuing a different experiment |
| 8 | `POST /experiments/{id}/resume`: continues the same experiment from its last completed epoch; reproduce (new run, same config and seed) remains separate | Distinguishes "finish this run" from "repeat this run to check reproducibility" |
| 9 | **Autoencoder as a benign-only anomaly detector**: trains only on benign training rows, threshold = chosen percentile of benign **validation** reconstruction error, score = reconstruction error; binary task only | Spec sections 6E/7. Phase 5 reuses it for unseen-attack experiments |
| 10 | **Deep random search**: sampled architecture and optimisation parameters, short trials on a train-only subsample, internal 20% holdout (F1, macro-F1, or ROC-AUC for the autoencoder), cached by content key. Grid search is refused for deep models | Comparable tuning effort without 3-fold CV on neural nets. The protocol difference vs the traditional models is recorded in the result |
| 11 | **Shared evaluation**: the post-fit scoring/metrics code was extracted from the Phase 3 trainer into `evaluate_fitted` and is used by both families (90 earlier tests re-ran green after the refactor) | Deep and traditional results are computed by literally the same code, on the same prepared matrices, which keeps the comparison honest |
| 12 | Model artifacts (`.pt`: architecture config, weights, feature order, classes, threshold) and `load_deep_model`; wrapper exposes `predict_proba` / `decision_function` | Prediction consistency, later SHAP and hybrid work |
| 13 | Training Monitor: **live curves** (each epoch's metrics ride on the log line), final learning curves (loss with best-epoch marker, validation F1, LR on a log axis), convergence comparison across deep runs, resume button, deep-model cost panel (parameters, device, avg epoch time, GPU peak if any) | Spec: training and validation loss tracking, curves and convergence visualisations |
| 14 | Model Lab: deep section with typed parameter editors (lists, booleans, choices); Experiment Config: epochs per trial, autoencoder/multiclass and missing-PyTorch warnings | Phase 4 UI |
| 15 | **Bugs found by the new tests and fixed**: (a) reproducing a deep experiment created the record with the default family 'traditional' (would have broken resume); (b) the plateau scheduler used PyTorch's own improvement threshold while early stopping used `min_delta`, so they disagreed about what counts as improving. Both now share one definition | Tests earn their keep |

### Tests: 159 total, all passing (69 new)
Shapes for every architecture at 3, 5, 13 and 67 features; recurrent padding; config validation and search-space validity; every optimiser/scheduler; all six models train and return the same result schema as traditional models; multiclass per-class reports; determinism for equal seeds; a class missing from training; **early stopping restores the best weights (final weights equal `best.pt`)**; schedulers change LR as specified; epoch sampler cycles through every row once and is stateless; **resume after interruption reproduces the uninterrupted run exactly** (same train/val loss every epoch and same final metrics, including dropout RNG); config mismatch refused; fresh run clears stale checkpoint; cancel inside an epoch leaves no corrupt file; feature order ranks the informative feature first and is train-only; **corrupting the test split changes nothing that was learned**; **autoencoder is unaffected when attack rows in the training split are destroyed** (benign-only proof); threshold equals the stated percentile of benign validation error; saved models reproduce stored confusion matrices; device resolution and clear errors; tuning picks, applies and caches; grid refused; API: mixed-family batch, shared prepared data, catalog, bad requests, cancel-then-resume, guards, checkpoint cleanup on delete, reproduce, deep tuning.

### Live checks
Real server, 13-model batch (7 traditional + 6 deep) completed; live epoch metrics appeared in the log stream while training; `kill -9` at epoch 12 of an 80-epoch MLP, restart: status 'interrupted' and resumable; resume continued from epoch 12 and finished with a contiguous 80-epoch history.

### Dependencies added
torch (install the build for your hardware; see requirements.txt).

### Known limitations
- **CPU only here.** The sandbox has no GPU. GPU selection and AMP are implemented and the device logic is unit-tested with mocks, but a real CUDA run has not been executed. Please try one on your GPU machine and tell me if anything misbehaves.
- **Not run on real CIC-IDS2017.** Synthetic data is easy (deep F1 about 0.99), so these numbers say nothing about real performance. Recurrent models on 67 real features are several times slower per row than on my 12-feature synthetic data; use the Quick budget first. I have not measured per-epoch time at 300k rows.
- Deep tuning uses an internal holdout on a training subsample, traditional tuning uses 3-fold CV; the difference is recorded but means tuning budgets are comparable in effort, not identical in method.
- Early stopping and LR scheduling use the validation split; the same split later calibrates thresholds, so validation is not fully independent of the final model. The test split is never used.
- Cancelling is checked every 20 batches and after each epoch; a partially finished epoch is discarded and resume restarts from the last complete one.
- Only deep experiments are resumable (classical models fit in one call).
- Autoencoder percentile thresholds are unstable when the validation set has few benign rows; the result panel states the rule and the threshold.
- Checkpoints and model files are loaded with `torch.load(weights_only=False)`; only load files this platform created.
- The first request that needs PyTorch (`/catalog`) imports it, which takes a few seconds.

### Remaining / next
Phase 5: Isolation Forest and One-Class SVM next to the autoencoder, anomaly-score generation and distributions, leave-one-attack-class-out experiment generator, cross-dataset evaluation, the Zero-Day Evaluation Lab.

## Session 5: Phase 5 backend, GPU, and file-based storage

| # | What | Why |
|---|---|---|
| 1 | `models/anomaly_detection/registry.py`, `training/anomaly_trainer.py`: Isolation Forest and One-Class SVM, fitted on benign training rows only; threshold = percentile of benign validation scores | Zero-day detectors must never see attack labels; the same result schema as the other trainers keeps every page and comparison working |
| 2 | `PreprocessingConfig.withheld_categories` + LOACO split: withheld rows are moved out of train/val into test, audited in the report | Leave-one-attack-class-out without leakage; empty list keeps old config hashes, so existing caches stay valid |
| 3 | `evaluation/metrics.py`: `unseen_report` (unseen detection rate, known-attack recall, benign FPR, at the default threshold and at fixed FPR) and `score_distribution` | The headline metric of the project; fewer than 30 unseen rows is flagged as high variance |
| 4 | `experiments/{common,loaco,cross_dataset}.py`, `api/zeroday.py`: batch LOACO (models x folds), cross-dataset A->B and B->A on the common feature space, nothing fitted on B | One code path for all three experiment types |
| 5 | CUDA: torch cu128 on the RTX 4060; the deep checkpoint now also saves/restores the CUDA RNG state; device-aware test | Resume was not bit-exact on GPU without it |
| 6 | **Database removed.** `core/store.py` keeps each dataset/experiment as a JSON file under `results/`, written atomically, paths stored relative to the project folder; `results/summary.csv` is rewritten after every completed run. Models and fitted pipelines moved to `results/`, caches to `cache/`, uploads to `data/`. `scripts/migrate_sqlite_to_files.py` converts an old database | Team decision: results should be plain files anyone can open, commit and share; a clone runs without setting up a database. One process owns the folder, so no locking beyond an in-process lock is needed |

Tests: 180 passing (GPU).

## Session 6: presentation site, CIC-IDS2017, one-command run

| # | What | Why |
|---|---|---|
| 1 | `services/demo.py`, `api/site.py`: live demo over the baseline models (loaded once at start-up in a background thread), results summary, status | The presentation pages read every number from `results/` or compute it live; no figure is typed into the frontend |
| 2 | Frontend: Home, Live demo, How it works, Results, Detailed results, About in front of the existing Research lab; shared `components/ui.tsx` and `charts.tsx`; IBM Plex fonts are self-hosted | One calm presentation layer for the viva; the site works offline |
| 3 | Zero-day lab page: launch LOACO and cross-dataset batches and read the per-category matrix | Phase 5 UI |
| 4 | Read-only mode (`IDS_READ_ONLY=1`): writes are refused (except the demo), and the store re-reads `results/` when its folders change | Show the site from a second process while the first is still training |
| 5 | `run.bat` / `run.sh` / `backend/serve.py`: first-run venv and requirements, then start, then open the browser; reuses a running instance and finds a free port | Cloning and running should be one command |
| 6 | `frontend/dist` committed; `main.py` serves it with explicit content types (some Windows registries map `.js` to `text/plain`) and an SPA fallback | No Node needed to run |
| 7 | CIC-IDS2017 (all 8 day files, 2,830,743 rows) loaded as dataset 3, with closed-set, LOACO and cross-dataset batches queued | Second dataset for the generalisation questions |
| 8 | `app.main.app` is created lazily | Importing `app.main` in tests must never open the real `results/` folder |
| 9 | `results/demo/*.npz`: up to 400 test rows of every category, written when the demo loads the full prepared split | `cache/` is not committed, so a fresh clone would otherwise have no rows to score; about 0.2 MB per dataset. The demo labels these rows "test sample" |

Tests: 188 passing (`tests/test_site.py` adds 9, including a fresh-clone run with `cache/` deleted).

## Session 7: all experiments, results committed, README, handoff

| # | What | Why |
|---|---|---|
| 1 | All 174 queued runs finished (baselines on both datasets, LOACO 72 + 56, cross-dataset 16), none failed; `results/` committed (232 MB, largest file 19.7 MB) | A clone shows every result and runs the demo without retraining |
| 2 | Saved models stored the absolute path of their preprocessing file; now relative (`experiments/common.portable_path`), existing files rewritten by `scripts/portable_artifacts.py` | No machine paths in a public repository; demo scores verified unchanged before/after (only Random Forest differed, at 1e-16, from threaded summation order) |
| 3 | README in two parts; `scripts/readme_results.py` writes every table from `results/` (truncates scores, rounds false-alarm rates/times/sizes up) | Numbers can never drift from the result files or be rounded in a model's favour |
| 4 | `scripts/reproduce.py` + `docs/experiments/*.json`: rebuild both datasets (SHA-256 checked; the CIC join rule reproduces the recorded hash) and queue every batch; tested end to end on an empty data folder | Reproducibility from raw files |
| 5 | Demo shows extreme probabilities compactly (`<0.0001%`, `>99.9%`) | Readability |
| 6 | `docs/HANDOFF.md` | Anyone (or any agent) can continue: rules, status, map, gotchas, next steps |

Tests: 188 passing.


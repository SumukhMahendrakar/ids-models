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

## Phase 3 — Traditional ML, large-data handling, async experiments  (status: complete, awaiting approval)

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

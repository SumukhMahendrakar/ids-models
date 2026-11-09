# Development Log (what was done, and why)

## Phase 1 — Foundation and architecture  (status: complete, awaiting approval)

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

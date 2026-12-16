# IDS Research Platform

M.Tech Minor Project (MCN433P): *Evaluating Traditional and Deep Learning Intrusion Detection Models:
False-Positive Rates and Generalization to Unseen Attack Categories.*
Students: Sumukh G Mahendrakar (1RV25SCN14), Yashas J Kumar (1RV25SCN17), RV College of Engineering.

Research platform for comparing ML/DL intrusion detectors with emphasis on FPR and withheld-attack-category generalisation.
**Status: Phase 5 backend done (anomaly detectors, leave-one-attack-out, cross-dataset); Phase 5 UI next.** See `docs/DEVLOG.md` (chronological what/why), `docs/PHASE_1.md` to `docs/PHASE_4.md`, and `docs/LARGE_DATASETS.md` for the ~2M-row CIC-IDS2017 guidance.

## Where things are saved (no database)
Everything lives in this folder, so cloning it gives you the results too:

| Folder | What | In git? |
|---|---|---|
| `data/` | dataset CSVs you upload (UNSW-NB15, CIC-IDS2017) | no (too large) |
| `results/experiments/*.json` | one readable file per run: config, status, all metrics, timings | yes |
| `results/summary.csv` | one row per completed run; opens in Excel | yes |
| `results/models/`, `results/pipelines/` | trained models and the fitted preprocessing they need | yes |
| `results/logs/*.jsonl` | the training log of each run | yes |
| `cache/` | re-creatable speed-ups (Parquet copies, prepared splits, tuning, checkpoints) | no, safe to delete |

## Run (two terminals)
```bash
# Backend  (Python 3.10+)
cd backend && pip install -r requirements.txt
# deep models need PyTorch built for your hardware (CPU or CUDA): https://pytorch.org/get-started/locally/
uvicorn app.main:app --reload            # API on :8000, docs at http://localhost:8000/docs

# Frontend (Node 18+)
cd frontend && npm install && npm run dev   # UI on http://localhost:5173 (proxies /api to :8000)
```
## Test
```bash
cd backend && python -m pytest -q        # 180 tests
cd frontend && npm run build             # typecheck + production build
```
Configuration is via `IDS_*` environment variables (`IDS_DATA_DIR` to keep data/results/cache somewhere else, `IDS_MAX_UPLOAD_MB`, `IDS_LOG_LEVEL`, `IDS_CORS_ORIGINS`).
Coming from an older copy that used `ids_platform.db`? Run `python backend/scripts/migrate_sqlite_to_files.py --apply` once.

## Before running on the full CIC-IDS2017 (~2M rows)
```bash
cd backend && python scripts/scale_probe.py --csv /path/to/file.csv --max-rows 1000000
```
Prints time and peak RAM per stage on your machine and a RAM estimate for larger budgets. Then upload the CSV and use the
Quick budget while developing, Standard or Full for the final numbers (see `docs/LARGE_DATASETS.md`).

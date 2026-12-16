# IDS Research Platform

M.Tech Minor Project (MCN433P): *Evaluating Traditional and Deep Learning Intrusion Detection Models:
False-Positive Rates and Generalization to Unseen Attack Categories.*
Students: Sumukh G Mahendrakar (1RV25SCN14), Yashas J Kumar (1RV25SCN17), RV College of Engineering.

Research platform for comparing ML/DL intrusion detectors with emphasis on FPR and withheld-attack-category generalisation.
**Status: Phase 4 of 8 complete.** See `docs/DEVLOG.md` (chronological what/why), `docs/PHASE_1.md` to `docs/PHASE_4.md`, and `docs/LARGE_DATASETS.md` for the ~2M-row CIC-IDS2017 guidance.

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
cd backend && python -m pytest -q        # 159 tests
cd frontend && npm run build             # typecheck + production build
```
Configuration is via `IDS_*` environment variables (`IDS_DATA_DIR`, `IDS_DATABASE_URL`, `IDS_MAX_UPLOAD_MB`, `IDS_LOG_LEVEL`, `IDS_CORS_ORIGINS`).

## Before running on the full CIC-IDS2017 (~2M rows)
```bash
cd backend && python scripts/scale_probe.py --csv /path/to/file.csv --max-rows 1000000
```
Prints time and peak RAM per stage on your machine and a RAM estimate for larger budgets. Then upload the CSV and use the
Quick budget while developing, Standard or Full for the final numbers (see `docs/LARGE_DATASETS.md`).

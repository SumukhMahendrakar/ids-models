# IDS Research Platform

M.Tech Minor Project (MCN433P): *Evaluating Traditional and Deep Learning Intrusion Detection Models:
False-Positive Rates and Generalization to Unseen Attack Categories.*
Students: Sumukh G Mahendrakar (1RV25SCN14), Yashas J Kumar (1RV25SCN17), RV College of Engineering.

Research platform for comparing ML/DL intrusion detectors with emphasis on FPR and withheld-attack-category generalisation.
**Status: Phase 2 of 8 complete.** See `docs/DEVLOG.md` (chronological what/why), `docs/PHASE_1.md`, `docs/PHASE_2.md`.

## Run (two terminals)
```bash
# Backend  (Python 3.10+)
cd backend && pip install -r requirements.txt
uvicorn app.main:app --reload            # API on :8000, docs at http://localhost:8000/docs

# Frontend (Node 18+)
cd frontend && npm install && npm run dev   # UI on http://localhost:5173 (proxies /api to :8000)
```
## Test
```bash
cd backend && python -m pytest -q        # 48 tests
cd frontend && npm run build             # typecheck + production build
```
Configuration is via `IDS_*` environment variables (`IDS_DATA_DIR`, `IDS_DATABASE_URL`, `IDS_MAX_UPLOAD_MB`, `IDS_LOG_LEVEL`, `IDS_CORS_ORIGINS`).

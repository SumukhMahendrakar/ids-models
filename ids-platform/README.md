# IDS Research Platform

M.Tech Minor Project (MCN433P): *Evaluating Traditional and Deep Learning Intrusion Detection Models:
False-Positive Rates and Generalization to Unseen Attack Categories.*
Students: Sumukh G Mahendrakar (1RV25SCN14), Yashas J Kumar (1RV25SCN17), RV College of Engineering.

Research platform for comparing ML/DL intrusion detectors with emphasis on FPR and withheld-attack-category generalisation.
**Status: Phase 5 done (anomaly detectors, leave-one-attack-out, cross-dataset, Zero-day lab) plus a presentation site with a live demo.** See `docs/DEVLOG.md` (chronological what/why), `docs/PHASE_1.md` to `docs/PHASE_4.md`, and `docs/LARGE_DATASETS.md` for the ~2M-row CIC-IDS2017 guidance.

## Where things are saved (no database)
Everything lives in this folder, so cloning it gives you the results too:

| Folder | What | In git? |
|---|---|---|
| `data/` | dataset CSVs you upload (UNSW-NB15, CIC-IDS2017) | no (too large) |
| `results/experiments/*.json` | one readable file per run: config, status, all metrics, timings | yes |
| `results/summary.csv` | one row per completed run; opens in Excel | yes |
| `results/models/`, `results/pipelines/` | trained models and the fitted preprocessing they need | yes |
| `results/logs/*.jsonl` | the training log of each run | yes |
| `results/demo/*.npz` | a small sample of test rows (up to 400 per attack type) so the live demo works on a fresh clone | yes |
| `cache/` | re-creatable speed-ups (Parquet copies, prepared splits, tuning, checkpoints) | no, safe to delete |

## Run (one command)
```bash
run.bat          # Windows
./run.sh         # macOS / Linux
```
The first run creates `backend/.venv` and installs the requirements; after that it starts at once and works offline.
It opens the site at http://127.0.0.1:8000 (API docs at `/docs`). If the platform is already running there, it just opens
the browser; if another program holds the port, the next free one is used (`--port`, `--no-browser` are accepted).

The site has two parts: presentation pages (Home, Live demo, How it works, Results, Detailed results, About) and the
**Research lab** (upload data, choose models, run and monitor experiments, Zero-day lab). The live demo loads the newest
baseline model of every algorithm in the background at start-up, and reloads by itself when new baseline runs finish.

GPU: `pip` installs the CPU build of PyTorch. For an NVIDIA GPU, install the CUDA build into `backend/.venv` once
(see https://pytorch.org/get-started/locally/); deep models then use it automatically.

### Developing the frontend
The built site (`frontend/dist`) is committed, so Node is only needed to change it:
```bash
cd frontend && npm install && npm run dev      # http://localhost:5173, proxies /api to :8000 (override with IDS_API)
npm run build                                  # typecheck + rebuild frontend/dist
```
A second, **read-only** server can show the site while another one trains (it never writes `results/`, and picks up new
results as they appear): `IDS_READ_ONLY=1 python backend/serve.py --port 8001`.

## Test
```bash
cd backend && python -m pytest -q        # backend: data, models, experiments, API, site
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

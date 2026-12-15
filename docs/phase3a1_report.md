# Stage 3A-1 Data Pipeline & Experiment Foundation Report

**Date:** 2026-12-15  
**Scope:** Backend data pipeline, deterministic splitting, training-only preprocessing, canonical RunConfig hashing, SQLAlchemy persistence + Alembic migration, dry-run CLI, and Stage 3A-1 test suite. No models were trained and no frontend code was created.

---

## 1. Dry-Run Output (`python -m app.data.dry_run --dataset cic2017 --seed 42`)

- **Dataset ID:** `cic2017`
- **Dataset Version (Manifest Hash Prefix):** `443f78a349d70765`
- **Seed:** `42`
- **Config Hash (`RunConfig` canonical SHA-256):** `89f4832de546033a435b77bcbbfa67216640695d684c6cd2e8758c28af1900dc`
- **Split Hash (`SplitIndex` SHA-256):** `e73b2240f4fff0147a217cb1c672d84395465c0d8e0784f7934b5aee5799fe6e`
- **Pipeline Hash:** `d879f1b9fc05d347`
- **Saved Split Artifact:** `artifacts/splits/e73b2240f4fff0147a217cb1c672d84395465c0d8e0784f7934b5aee5799fe6e.json`
- **Saved Pipeline Artifact:** `artifacts/pipelines/d879f1b9fc05d347/` (`pipeline.joblib`, `metadata.json`)
- **Transformed Shapes:** `train = [1319858, 68]`, `val = [439965, 68]`, `test = [439959, 68]`
- **Dropped Constant Columns (fitted on train only, 8 columns):**
  `Bwd Avg Bulk Rate`, `Bwd Avg Bytes/Bulk`, `Bwd Avg Packets/Bulk`, `Bwd PSH Flags`, `Bwd URG Flags`, `Fwd Avg Bulk Rate`, `Fwd Avg Bytes/Bulk`, `Fwd Avg Packets/Bulk`
- **Runtime Metadata Captured:** Python `3.10.11`, scikit-learn `1.7.2`, pandas `2.3.3`, NumPy `2.2.6`, Pydantic `2.14.4`, SQLAlchemy `2.0.59`, imbalanced-learn `0.14.2`, OS `Windows-10-10.0.26300-SP0` (`AMD64`), `cpu_count = 20`, `ram_bytes = 16870260736` (`15.71 GB`).

---

## 2. Per-Split, Per-Category Row Counts (CIC-IDS2017, Seed 42)

Total rows after cleaning and deduplication: **2,199,782** (`train`: **1,319,858**, `val`: **439,965**, `test`: **439,959**).

| Standard Category | Train (60%) | Validation (20%) | Test (20%) | Total Kept |
|---|---:|---:|---:|---:|
| `Normal` | 1,117,974 | 372,659 | 372,659 | 1,863,292 |
| `DoS Hulk` | 103,709 | 34,570 | 34,570 | 172,849 |
| `DDoS` | 76,809 | 25,604 | 25,603 | 128,016 |
| `DoS GoldenEye` | 6,168 | 2,057 | 2,057 | 10,282 |
| `FTP-Patator` | 3,559 | 1,187 | 1,187 | 5,933 |
| `DoS slowloris` | 3,224 | 1,075 | 1,075 | 5,374 |
| `DoS Slowhttptest` | 3,136 | 1,046 | 1,046 | 5,228 |
| `SSH-Patator` | 1,931 | 644 | 644 | 3,219 |
| `PortScan` | 1,174 | 392 | 392 | 1,958 |
| `Web Attack - Brute Force` | 881 | 295 | 294 | 1,470 |
| `Bot` | 864 | 289 | 288 | 1,441 |
| `Web Attack - XSS` | 390 | 131 | 131 | 652 |
| `Infiltration` | 21 | 8 | 7 | 36 |
| `Web Attack - Sql Injection` | 12 | 5 | 4 | 21 |
| `Heartbleed` | 6 | 3 | 2 | 11 |
| **Total** | **1,319,858** | **439,965** | **439,959** | **2,199,782** |

---

## 3. Rows Removed & Values Cleaned (by Reason)

### 3.1 Row Removals
- **Raw rows read:** **2,830,743**
- **Exact duplicate rows removed (feature space + `standard_category`, after dropping `Destination Port` and duplicate `Fwd Header Length`, and converting `Inf`/negatives to `NaN`):** **630,961**
- **Repeated header rows removed:** **0**
- **Final unique cleaned rows:** **2,199,782**

| CIC-IDS2017 CSV File | Raw Rows | Kept Rows | Removed (Duplicates) |
|---|---:|---:|---:|
| `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` | 225,745 | 221,290 | 4,455 |
| `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` | 286,467 | 116,768 | 169,699 |
| `Friday-WorkingHours-Morning.pcap_ISCX.csv` | 191,033 | 169,267 | 21,766 |
| `Monday-WorkingHours.pcap_ISCX.csv` | 529,918 | 442,549 | 87,369 |
| `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv` | 288,602 | 190,935 | 97,667 |
| `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` | 170,366 | 140,292 | 30,074 |
| `Tuesday-WorkingHours.pcap_ISCX.csv` | 445,909 | 369,519 | 76,390 |
| `Wednesday-workingHours.pcap_ISCX.csv` | 692,703 | 549,162 | 143,541 |
| **Total** | **2,830,743** | **2,199,782** | **630,961** |

*(Note: Under UNSW-NB15 `official` policy, verified in `test_unsw_official_removes_train_test_overlap`, **4,247** test rows matching training rows are removed and logged with their SHA-256 hashes.)*

### 3.2 Cells Converted to `NaN` Before Imputation
- **Infinity values converted to `NaN` (`4,376` total):**
  - `Flow Bytes/s`: `1,509`
  - `Flow Packets/s`: `2,867`
- **Impossible negative values converted to `NaN` (`2,446,286` total):**
  - `Init_Win_bytes_backward`: `1,441,552`
  - `Init_Win_bytes_forward`: `1,001,189`
  - `Flow IAT Min`: `2,891`
  - `Flow Duration`: `115`
  - `Flow Packets/s`: `115`
  - `Flow IAT Mean`: `115`
  - `Flow IAT Max`: `115`
  - `Flow Bytes/s`: `85`
  - `Fwd Header Length`: `35`
  - `min_seg_size_forward`: `35`
  - `Bwd Header Length`: `22`
  - `Fwd IAT Min`: `17`

---

## 4. Warnings

- **CIC-IDS2017 (`seed=42`) dry-run warnings:** `[]` (none). Every category has ≥ 11 unique rows (`Heartbleed` = 11), so all 15 categories appeared in `train`, `val`, and `test`.
- **Rare-class guard verification:** When a category has fewer rows than the number of splits (`< 3`), `build_split` places all of its rows into `train` only and emits a structured `WARNING` log plus an entry in `SplitIndex.warnings` (verified by `test_split_coverage_and_rare_category_warning`).
- **Prior-stage module note:** As confirmed with the user before starting Stage 3A-1, `docs/architecture.md`, `backend/app/core/`, and a prior Phase 2 preprocessing engine did not exist in the repository; Stage 3A-1 implemented `backend/app/core/` and `backend/app/preprocessing/` directly without modifying raw files or Stage 0 deliverables.

---

## 5. Test Results

Command: `.\.venv\Scripts\pytest.exe backend\tests\stage3a1 -v`

- **21/21 passed in 10.66s**:
  - `test_db.py::test_crud_all_four_tables` — PASSED
  - `test_db.py::test_alembic_migration_uses_env_var` — PASSED
  - `test_dry_run.py::test_dry_run_unsw_produces_counts_and_hashes` — PASSED
  - `test_loader.py::test_tampered_raw_file_refuses_to_load` — PASSED
  - `test_loader.py::test_cic_chunked_loader_cleaning_and_traceability` — PASSED
  - `test_loader.py::test_unsw_official_removes_train_test_overlap` — PASSED
  - `test_loader.py::test_unsw_merged_stratified_deduplicates_across_files` — PASSED
  - `test_pipeline.py::test_leakage_corrupted_test_does_not_change_fitted_parameters` — PASSED
  - `test_pipeline.py::test_pipeline_save_load_round_trip` — PASSED
  - `test_pipeline.py::test_imbalance_strategies_apply_to_train_only` (5 parametrized strategies: `none`, `class_weights`, `random_oversample`, `smote`, `random_undersample`) — PASSED
  - `test_run_config_and_logging.py::test_config_hash_stable_across_key_order_and_float_formatting` — PASSED
  - `test_run_config_and_logging.py::test_capture_run_metadata_fields` — PASSED
  - `test_run_config_and_logging.py::test_structured_json_logger_emits_valid_json` — PASSED
  - `test_splits.py::test_split_determinism_and_seed_sensitivity` — PASSED
  - `test_splits.py::test_split_coverage_and_rare_category_warning` — PASSED
  - `test_splits.py::test_no_duplicate_rows_across_splits_real_unsw` — PASSED
  - `test_splits.py::test_split_config_rejects_invalid_ratios` — PASSED

---

## 6. Files Created or Changed

No raw files (`datasets/raw/*`) or Stage 0 modules (`manifest.py`, `schema.py`, `profiler.py`, `yaml_utils.py`, `label_maps/*.yaml`, `common_features.yaml`) were modified.

### Created Files
- Environment & config: `.gitignore`, `backend/requirements.txt`, `backend/pytest.ini`, `backend/alembic.ini`
- Core: `backend/app/core/__init__.py`, `backend/app/core/logging.py`, `backend/app/core/run_config.py`
- Data pipeline: `backend/app/data/splits.py`, `backend/app/data/loader.py`, `backend/app/data/dry_run.py`
- Preprocessing: `backend/app/preprocessing/__init__.py`, `backend/app/preprocessing/config.py`, `backend/app/preprocessing/pipeline.py`
- Persistence & migrations: `backend/app/db/__init__.py`, `backend/app/db/session.py`, `backend/app/db/models.py`, `backend/app/db/repository.py`, `backend/migrations/env.py`, `backend/migrations/script.py.mako`, `backend/migrations/versions/0001_initial_schema.py`
- Tests: `backend/tests/__init__.py`, `backend/tests/stage3a1/__init__.py`, `backend/tests/stage3a1/test_loader.py`, `backend/tests/stage3a1/test_splits.py`, `backend/tests/stage3a1/test_pipeline.py`, `backend/tests/stage3a1/test_run_config_and_logging.py`, `backend/tests/stage3a1/test_db.py`, `backend/tests/stage3a1/test_dry_run.py`
- Report: `docs/phase3a1_report.md`

# Stage 3A-2 Traditional ML Models Report

**Date:** 2026-12-16  
**Dataset:** CIC-IDS2017 (closed-set binary detection: `Normal` vs malicious; `2,199,782` cleaned unique rows)  
**Shared Experiment ID:** `5` (`config_hash`: `66245360abf1391cd16f4ac2eeaf1272ebe722c5d872082c40a0f317df80e379`)  
**Shared Split Hash:** `e73b2240f4fff0147a217cb1c672d84395465c0d8e0784f7934b5aee5799fe6e` (`train = 1,319,858`, `val = 439,965`, `test = 439,959`, `seed = 42`)  
**Shared Pipeline Hash:** `d879f1b9fc05d347` (`68` standardized features after dropping `8` constant features)  
**Search Budget (Identical Across All 4 Models):** `30` random-search trials × `3`-fold stratified CV on a `10%` stratified training subsample (`131,985` rows, `seed = 42`), scored by PR-AUC with F1 recorded, followed by full-training refit (`1,319,858` rows).  
**Results Artifact:** `artifacts/experiments/traditional_closed_set_cic2017_66245360abf1.json`

---

## 1. Closed-Set Model Comparison (Full CIC-IDS2017)

| Model | Val PR-AUC | Val F1 | Test FPR | Det @ 0.1% FPR (Test FPR) | Det @ 1% FPR (Test FPR) | Train (s) | Latency (ms / 1k rows) | Size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `logistic_regression` | 0.935407 | 0.825531 | 0.063640 | 0.583105 (0.001030) | 0.739614 (0.009875) | 2.7511 | 0.3289 | 0.0015 |
| `random_forest` | 0.999943 | 0.997137 | 0.000808 | 0.999064 (0.000993) | 0.999911 (0.009746) | 915.2800 | 5.1691 | 33.1813 |
| `xgboost` | 0.999935 | 0.996629 | 0.001087 | 0.999034 (0.001014) | 0.999881 (0.009811) | 55.3015 | 0.8869 | 1.4617 |
| `lightgbm` | 0.999904 | 0.996104 | 0.001226 | 0.998663 (0.000963) | 0.999762 (0.009650) | 6.2396 | 0.7646 | 0.2259 |

### Full Test Split Metrics (`threshold = 0.5`)

| Model | Test ROC-AUC | Test PR-AUC | Accuracy | Precision | Recall | F1 | Specificity | FNR | Confusion Matrix (`tn / fp / fn / tp`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `logistic_regression` | 0.984050 | 0.935696 | 0.938603 | 0.729640 | 0.951025 | 0.825752 | 0.936360 | 0.048975 | `348,943 / 23,716 / 3,296 / 64,004` |
| `random_forest` | 0.999986 | 0.999948 | 0.999086 | 0.995541 | 0.998499 | 0.997018 | 0.999192 | 0.001501 | `372,358 / 301 / 101 / 67,199` |
| `xgboost` | 0.999990 | 0.999948 | 0.998959 | 0.994013 | 0.999212 | 0.996606 | 0.998913 | 0.000788 | `372,254 / 405 / 53 / 67,247` |
| `lightgbm` | 0.999984 | 0.999920 | 0.998825 | 0.993249 | 0.999108 | 0.996170 | 0.998774 | 0.000892 | `372,202 / 457 / 60 / 67,240` |

### Validation-Selected Thresholds & Artifact Digests

| Model | Threshold (`0.1%` FPR) | Val FPR (`0.1%` target) | Threshold (`1%` FPR) | Val FPR (`1%` target) | Model SHA-256 (prefix) |
|---|---:|---:|---:|---:|---|
| `logistic_regression` | 0.992822 | 0.000998 | 0.869841 | 0.009969 | `75c83eeeeafeae7a` |
| `random_forest` | 0.361626 | 0.000996 | 0.019190 | 0.009513 | `e9c9045cff123b44` |
| `xgboost` | 0.583991 | 0.000996 | 0.015142 | 0.009687 | `cfce67d31102177e` |
| `lightgbm` | 0.692520 | 0.000998 | 0.032510 | 0.009400 | `f1cd57421c45973d` |

---

## 2. Best Hyperparameters, Best Iteration & Trial Rank

| Model | Best Trial (0-based) | Rank (of 30) | 3-Fold CV PR-AUC (Mean ± Std) | Best Iteration | Winning Hyperparameters |
|---|---:|---:|---:|---:|---|
| `logistic_regression` | 15 | 1 / 30 | `0.936253 ± 0.005182` | N/A | `C=0.952903, penalty="l2", class_weight="balanced", max_iter=200, tol=0.005, random_state=42` |
| `random_forest` | 9 | 1 / 30 | `0.999595 ± 0.000065` | N/A | `n_estimators=300, max_depth=20, max_features=0.5, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=-1, random_state=42` |
| `xgboost` | 26 | 1 / 30 | `0.999824 ± 0.000037` | `499` | `n_estimators=500, max_depth=6, learning_rate=0.0456065, subsample=0.752408, colsample_bytree=0.650756, early_stopping_rounds=20, eval_metric="aucpr", tree_method="hist", n_jobs=-1, random_state=42` |
| `lightgbm` | 26 | 1 / 30 | `0.999843 ± 0.000035` | `67` | `n_estimators=500, num_leaves=29, learning_rate=0.143851, min_child_samples=60, feature_fraction=0.832157, early_stopping_rounds=20, class_weight="balanced", n_jobs=-1, random_state=42` |

*(For XGBoost, `scale_pos_weight` was computed strictly from `y_train` inside each fit.)*

---

## 3. Scope Reductions, Reason & Time Saved

1. **10% stratified search subsample (`131,985` rows of `1,319,858`):**
   - **Reason:** Running 30 trials × 3 folds (90 fits per model; 360 fits total) on all 1,319,858 training rows × 68 features would be prohibitively slow on a 15.71 GB RAM workstation (especially Random Forest and L1 Logistic Regression).
   - **Time saved:** Even at 10% (`131,985` rows), the 4-model search + full-data refits took **55m 02s** total (`random_forest` full refit alone took `915.28s`). Running the 360 CV fits on 100% of training rows (`10×` larger) would have taken roughly **7–9 hours**, so the 10% search subsample saved **~6–8 hours** while still refitting every winning model on 100% of the training split (`1,319,858` rows).
2. **Logistic Regression solver/tolerance configuration:**
   - Initially `liblinear` L1 with `tol=1e-4, max_iter=1000, C<=100` stalled >9 minutes on early trials due to correlated CIC features. Switching L1 trials to `saga` (`tol=0.005, max_iter=200`) and L2 to `lbfgs` (`tol=0.005, max_iter=200`) with `C in [0.001, 10.0]` kept both L1 and L2 in the search space and completed all 30 LR trials + refit in ~12 minutes.
3. **Pre-experiment 10,000-row dry-runs:**
   - Each model was first dry-run individually on a 10,000-row stratified subsample (`5,990` train / `2,007` val / `2,003` test) before running the full CIC-IDS2017 experiment once.

---

## 4. Warnings & Notes

- **Full CIC-IDS2017 split warnings:** `[]` (none). All 15 canonical categories had ≥ 11 rows (`Heartbleed` = 11: 6 train / 3 val / 2 test), so no category had to be restricted to `train` only.
- **Operating-point reachability:** Both `0.1%` and `1%` target FPRs were reachable on validation (`439,965` rows) for all 4 models. Unreachable FPR handling (`status="unreachable"`, `closest_achieved_fpr`) and single-class `null` + warning behavior in `metrics.py` are verified in unit tests (`test_evaluation.py`).
- **Prior-stage modules:** No Stage 3A-1 modules (`splits.py`, `loader.py`, `pipeline.py`, `run_config.py`, `repository.py`, `models.py`, `session.py`, `logging.py`) or raw files were modified. `docs/architecture.md` was absent from the repository prior to Stage 3A-1.

---

## 5. Test Results

Command: `.\.venv\Scripts\pytest.exe backend\tests\stage3a1 backend\tests\stage3a2 tests\test_stage0_datasets.py -v`

- **Total pytest count:** **44 passed in 38.11s** (0 failed, 0 skipped, 0 warnings):
  - **Stage 0 (`tests/test_stage0_datasets.py`):** `9/9` passed.
  - **Stage 3A-1 (`backend/tests/stage3a1/`):** `21/21` passed.
  - **Stage 3A-2 (`backend/tests/stage3a2/`):** `14/14` passed:
    - `test_evaluation.py` (4 tests): full metrics + CM, single-class null+warning, validation threshold invariance when test scores change, unreachable FPR reporting.
    - `test_logistic_regression.py` (2 tests): unit/determinism/round-trip, leakage isolation.
    - `test_random_forest.py` (2 tests): unit/determinism/round-trip (`1e-12` parallel ULP tolerance), leakage isolation.
    - `test_xgboost.py` (2 tests): unit/determinism/early-stopping/round-trip, leakage isolation.
    - `test_lightgbm.py` (2 tests): unit/determinism/early-stopping/round-trip, leakage isolation.
    - `test_registry_and_budget.py` (2 tests): registry + `search_spaces.yaml` completeness, budget/subsample/split_hash equality and DB persistence across all 4 models.

---

## 6. Files Created or Changed

### Modified Files
- `backend/requirements.txt` (added `xgboost>=2.0,<4.0`, `lightgbm>=4.3,<5.0`)

### Created Files
- Evaluation: `backend/app/evaluation/__init__.py`, `backend/app/evaluation/metrics.py`, `backend/app/evaluation/thresholds.py`
- Models & Registry: `backend/app/models/__init__.py`, `backend/app/models/registry.py`, `backend/app/models/traditional/__init__.py`, `backend/app/models/traditional/base.py`, `backend/app/models/traditional/search_spaces.yaml`, `backend/app/models/traditional/logistic_regression.py`, `backend/app/models/traditional/random_forest.py`, `backend/app/models/traditional/xgboost_model.py`, `backend/app/models/traditional/lightgbm_model.py`
- Closed-set Experiment: `backend/app/experiments/__init__.py`, `backend/app/experiments/traditional_closed_set.py`
- Stage 3A-2 Tests: `backend/tests/stage3a2/__init__.py`, `backend/tests/stage3a2/test_evaluation.py`, `backend/tests/stage3a2/test_logistic_regression.py`, `backend/tests/stage3a2/test_random_forest.py`, `backend/tests/stage3a2/test_xgboost.py`, `backend/tests/stage3a2/test_lightgbm.py`, `backend/tests/stage3a2/test_registry_and_budget.py`
- Report: `docs/phase3a2_report.md`

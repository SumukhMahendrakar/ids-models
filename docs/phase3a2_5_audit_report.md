# Stage 3A-2.5 Audit Report: Closed-Set CIC-IDS2017 Verification

**Date:** 2026-12-16  
**Audited Experiment:** Stage 3A-2 Experiment `5` (`traditional_closed_set_cic2017`, `config_hash = 66245360abf1391cd16f4ac2eeaf1272ebe722c5d872082c40a0f317df80e379`)  
**Original Split / Pipeline:** `e73b2240f4fff0147a217cb1c672d84395465c0d8e0784f7934b5aee5799fe6e` / `d879f1b9fc05d347`  
**Audit Output Artifact:** `artifacts/audits/stage3a2_5_audit.json`  
**Scope Compliance:** No Stage 3A-2 model code or Stage 3A-1 modules were modified; existing Stage 3A-2 model artifacts were loaded read-only.

---

## Executive Verdict: Do the Closed-Set Results Hold?

**Yes — the Stage 3A-2 closed-set findings hold after group-aware re-splitting, with important caveats on near-duplicate density and minority-class recall.**

- Although **69.50%** of original test rows lie within `L2 <= 0.01` of a training row in standardized 68-feature space (and **141** rows match bit-identically after constant-dropping + median imputation), keeping all `952,400` quantized exact/near-duplicate burst groups intact within single partitions (`0` exact matches across splits, `99.26%` reduction in `L2 <= 1e-4` neighbors) reduces the winning model's (`random_forest`) test PR-AUC by only **`-0.000081`** (`0.999948 → 0.999866`) and detection at `0.1%` FPR by only **`-0.11%`** (`99.91% → 99.79%`).
- Multi-feature ML is genuinely required: the strongest single-feature mutual-information baseline (`Bwd Packet Length Mean`) reaches only `0.7486` test PR-AUC and `24.54%` detection at `0.1%` FPR.
- However, **per-category evaluation exposes blind spots masked by aggregate metrics**: at `0.1%` FPR, `logistic_regression` misses `Bot`, `FTP-Patator`, `SSH-Patator`, `Web Attack` subtypes, `Heartbleed`, and almost all `PortScan`, while even `random_forest` / `xgboost` / `lightgbm` drop to **`42.86%–57.14%`** recall on `Infiltration` (`support = 7`) and `25.00%` (`RF`) on `Web Attack - Sql Injection` (`support = 4`).

---

## 1. Near-Duplicate Check (Original Stage 3A-2 Split)

Evaluated across `X_train` (`1,319,858 × 68`) vs `X_test` (`439,959 × 68`) after applying the stored `FittedPipeline` (`d879f1b9fc05d347`) using exact byte hashing and `scipy.spatial.cKDTree` Euclidean distance on standardized features:

| Match Criterion (Standardized 68-Dim L2) | Test Rows Matched | Share of Test Split (`439,959`) | Notes |
|---|---:|---:|---|
| Exact match (`dist = 0.0`) | 141 | 0.032% | Rows differing only in dropped constants, imputed missingness, or `standard_category` |
| Near-duplicate `dist <= 0.0001` | 132,754 | 30.17% | Scripted/burst flows differing by microseconds in IAT/duration |
| Near-duplicate `dist <= 0.001` | 215,722 | 49.03% | |
| **Primary tolerance `dist <= 0.01`** | **305,764** | **69.50%** | Average per-feature difference `< 0.0012` std |
| Near-duplicate `dist <= 0.05` | 360,862 | 82.02% | |
| Near-duplicate `dist <= 0.1` | 380,370 | 86.46% | |

---

## 2. Duplicate-Free Group-Aware Re-Split & Best-Model Retrain

### 2.1 Group Construction & Split Verification
- Quantized all `2,199,782` cleaned rows on standardized features with cell step `delta = 0.01`, collapsing exact and cell-internal near-duplicates into **`952,400` groups** (`max_group = 3,163` rows, `0.14%` of dataset), and assigned every group strictly to one partition (`seed = 42`, `60/20/20` target ratios).
- **Zero groups span partitions.** Post-split `cKDTree` audit (`1,320,279` train vs `439,265` test after refitting a fresh pipeline on the group-aware train split only):
  - Exact matches (`dist = 0.0`): **`0`** (`0.000%`, down from `141`).
  - Near-duplicates `dist <= 0.0001`: **`984`** (`0.22%`, down `99.26%` from `132,754` / `30.17%`).
  - Near-duplicates `dist <= 0.001`: **`32,685`** (`7.44%`, down from `215,722` / `49.03%`).
  - Near-duplicates `dist <= 0.01` (adjacent grid-cell boundary pairs): **`254,304`** (`57.89%`, down from `305,764` / `69.50%`).

### 2.2 Per-Category Row Counts: Original vs. Group-Aware Split

| Category | Orig (`train / val / test`) | Group-Aware (`train / val / test`) |
|---|---|---|
| `Normal` | `1,117,974 / 372,659 / 372,659` | `1,117,506 / 372,761 / 373,025` |
| `DoS Hulk` | `103,709 / 34,570 / 34,570` | `104,365 / 34,233 / 34,251` |
| `DDoS` | `76,809 / 25,604 / 25,603` | `76,761 / 25,687 / 25,568` |
| `DoS GoldenEye` | `6,168 / 2,057 / 2,057` | `6,189 / 2,049 / 2,044` |
| `FTP-Patator` | `3,559 / 1,187 / 1,187` | `3,522 / 1,373 / 1,038` |
| `DoS slowloris` | `3,224 / 1,075 / 1,075` | `3,835 / 734 / 805` |
| `DoS Slowhttptest` | `3,136 / 1,046 / 1,046` | `3,157 / 1,001 / 1,070` |
| `SSH-Patator` | `1,931 / 644 / 644` | `1,938 / 647 / 634` |
| `PortScan` | `1,174 / 392 / 392` | `1,212 / 362 / 384` |
| `Web Attack - Brute Force` | `881 / 295 / 294` | `835 / 377 / 258` |
| `Bot` | `864 / 289 / 288` | `545 / 841 / 55` |
| `Web Attack - XSS` | `390 / 131 / 131` | `375 / 158 / 119` |
| `Infiltration` | `21 / 8 / 7` | `21 / 7 / 8` |
| `Web Attack - Sql Injection` | `12 / 5 / 4` | `11 / 6 / 4` |
| `Heartbleed` | `6 / 3 / 2` | `7 / 2 / 2` |
| **Total** | **`1,319,858 / 439,965 / 439,959`** | **`1,320,279 / 440,238 / 439,265`** |

### 2.3 Retraining Best Model (`random_forest`) with Identical Budget

- **Selected Model:** `random_forest` (highest Stage 3A-2 Val PR-AUC = `0.999943`).
- **Group-Aware Winning Trial (`19 / 30`, Rank 1, 3-fold CV PR-AUC `0.999509`):** `n_estimators=150, max_depth=15, max_features=0.3, min_samples_leaf=5, class_weight=None, n_jobs=-1, random_state=42`.
- **Training time (full refit):** `240.51s`, latency `3.1708 ms / 1k rows`, model size `10.1041 MB`.

| Metric | Original Split | Group-Aware Split | Difference (`Group - Orig`) |
|---|---:|---:|---:|
| Validation PR-AUC | 0.999943 | 0.999789 | `-0.000153` |
| Validation F1 | 0.997137 | 0.993432 | `-0.003705` |
| Test PR-AUC | 0.999948 | 0.999866 | `-0.000081` |
| Test F1 (`thr=0.5`) | 0.997018 | 0.996761 | `-0.000257` |
| Test FPR (`thr=0.5`) | 0.000808 | 0.000099 | `-0.000709` |
| Detection @ `0.1%` FPR | 0.999064 (FPR `0.000993`) | 0.997932 (FPR `0.000643`) | `-0.001132` (`-0.11%`) |
| Detection @ `1.0%` FPR | 0.999911 (FPR `0.009746`) | 0.999562 (FPR `0.008656`) | `-0.000349` (`-0.035%`) |

---

## 3. Per-Category Test Results (at Validation-Fixed `0.1%` FPR Threshold)

Evaluated on the original Stage 3A-2 test split (`439,959` rows) using each model's validation-selected `0.1%` FPR threshold (`LR: 0.992822`, `RF: 0.361626`, `XGB: 0.583991`, `LGBM: 0.692520`). Attack precision/F1 are computed against benign false alarms (`category vs Normal`); `Normal` (`BENIGN`) is excluded from recall (`null`). Categories with `< 50` test rows are flagged **`[High Variance]`**.

| Category | Support | Flag | LR (`Rec / Prec / F1`) | RF (`Rec / Prec / F1`) | XGB (`Rec / Prec / F1`) | LGBM (`Rec / Prec / F1`) |
|---|---:|---|---|---|---|---|
| `Normal` *(FPR)* | 372,659 | — | `None / 0.930 / 0.963` (`FPR 0.00103`) | `None / 1.000 / 0.999` (`FPR 0.00099`) | `None / 1.000 / 0.999` (`FPR 0.00101`) | `None / 1.000 / 0.999` (`FPR 0.00096`) |
| `DoS Hulk` | 34,570 | — | `0.760 / 0.986 / 0.858` | `1.000 / 0.989 / 0.995` | `1.000 / 0.989 / 0.995` | `1.000 / 0.990 / 0.995` |
| `DDoS` | 25,603 | — | `0.486 / 0.970 / 0.648` | `1.000 / 0.986 / 0.993` | `1.000 / 0.985 / 0.993` | `1.000 / 0.986 / 0.993` |
| `DoS GoldenEye` | 2,057 | — | `0.171 / 0.478 / 0.252` | `0.998 / 0.847 / 0.916` | `0.998 / 0.844 / 0.915` | `0.998 / 0.851 / 0.919` |
| `FTP-Patator` | 1,187 | — | `0.000 / 0.000 / 0.000` | `0.998 / 0.762 / 0.864` | `0.997 / 0.758 / 0.861` | `0.997 / 0.767 / 0.867` |
| `DoS slowloris` | 1,075 | — | `0.042 / 0.105 / 0.060` | `0.998 / 0.744 / 0.852` | `0.998 / 0.740 / 0.850` | `0.997 / 0.749 / 0.856` |
| `DoS Slowhttptest` | 1,046 | — | `0.134 / 0.267 / 0.178` | `0.998 / 0.738 / 0.849` | `0.998 / 0.734 / 0.846` | `0.998 / 0.744 / 0.853` |
| `SSH-Patator` | 644 | — | `0.000 / 0.000 / 0.000` | `0.997 / 0.634 / 0.775` | `1.000 / 0.630 / 0.773` | `0.995 / 0.641 / 0.780` |
| `PortScan` | 392 | — | `0.003 / 0.003 / 0.003` | `0.997 / 0.514 / 0.678` | `0.997 / 0.509 / 0.674` | `0.997 / 0.521 / 0.685` |
| `Web Attack - Brute Force` | 294 | — | `0.000 / 0.000 / 0.000` | `0.990 / 0.440 / 0.609` | `0.993 / 0.436 / 0.606` | `0.993 / 0.449 / 0.618` |
| `Bot` | 288 | — | `0.000 / 0.000 / 0.000` | `0.927 / 0.419 / 0.577` | `0.896 / 0.406 / 0.558` | `0.868 / 0.411 / 0.557` |
| `Web Attack - XSS` | 131 | — | `0.000 / 0.000 / 0.000` | `0.954 / 0.253 / 0.399` | `0.947 / 0.247 / 0.392` | `0.931 / 0.254 / 0.399` |
| **`Infiltration`** | **7** | **`[High Variance]`** | **`0.143 / 0.003 / 0.005`** | **`0.571 / 0.011 / 0.021`** | **`0.429 / 0.008 / 0.016`** | **`0.429 / 0.008 / 0.016`** |
| **`Web Attack - Sql Injection`** | **4** | **`[High Variance]`** | **`0.000 / 0.000 / 0.000`** | **`0.250 / 0.003 / 0.005`** | **`1.000 / 0.011 / 0.021`** | **`1.000 / 0.011 / 0.022`** |
| **`Heartbleed`** | **2** | **`[High Variance]`** | **`0.000 / 0.000 / 0.000`** | **`1.000 / 0.005 / 0.011`** | **`1.000 / 0.005 / 0.011`** | **`1.000 / 0.006 / 0.011`** |

- **Explicit low-count notes:** `Heartbleed` (`support = 2`, flagged high-variance) achieves `2/2` (`100%`) recall on RF/XGB/LGBM and `0/2` on LR; `Infiltration` (`support = 7`, flagged high-variance) reaches only `4/7` (`57.1%`) on RF and `3/7` (`42.9%`) on XGB/LGBM; `Web Attack - Sql Injection` (`support = 4`, flagged high-variance) gets `1/4` (`25.0%`) on RF vs `4/4` (`100%`) on XGB/LGBM.

---

## 4. Trivial Baseline Sanity Check (Same Stage 3A-2 Split)

| Baseline | Selected Feature / Strategy | Val PR-AUC | Test PR-AUC | Test F1 (`0.5`) | Det @ `0.1%` FPR (Test FPR) |
|---|---|---:|---:|---:|---|
| Majority Class (`DummyClassifier`) | `most_frequent` (`Normal`) | 0.152980 | 0.152969 | 0.000000 | `unreachable` (closest val FPR `100.0%`) |
| Single-Feature MI Threshold | `Bwd Packet Length Mean` (MI = `0.3266` nats on 131,985 train rows) | 0.746064 | 0.748645 | 0.786757 | `0.245379` (`24.54%`, Test FPR `0.000134`) |

- **Sanity Conclusion:** The strongest single-feature threshold captures only **24.54%** of attacks at `0.1%` FPR (`PR-AUC = 0.7486`), far below the multi-feature ML detectors (`0.9357` for LR; `0.99992–0.99995` PR-AUC and `99.87%–99.91%` detection for RF/XGB/LGBM). Thus the closed-set comparison is **not** trivially solvable by a single feature or majority rule.

---

## 5. Leakage Re-Verification

Re-ran the full test suite (`backend/tests/stage3a1/`, `backend/tests/stage3a2/`, `backend/tests/stage3a2_5/`, `tests/test_stage0_datasets.py`) confirming:
- `test_pipeline.py::test_leakage_corrupted_test_does_not_change_fitted_parameters` — **PASSED** (median imputer, standard scaler, variance threshold, and feature selection never read val/test).
- `test_logistic_regression.py::test_logistic_regression_leakage_isolation` — **PASSED**
- `test_random_forest.py::test_random_forest_leakage_isolation` — **PASSED**
- `test_xgboost.py::test_xgboost_leakage_isolation` — **PASSED**
- `test_lightgbm.py::test_lightgbm_leakage_isolation` — **PASSED**
- `test_evaluation.py::test_threshold_for_fpr_unchanged_when_test_scores_change` — **PASSED**

---

## 6. Test Results & Files Created

Command: `.\.venv\Scripts\pytest.exe backend\tests\stage3a1 backend\tests\stage3a2 backend\tests\stage3a2_5 tests\test_stage0_datasets.py -v`
- **Total pytest count:** **47 passed in 34.67s** (0 failed, 0 skipped, 0 warnings), including 3 new Stage 3A-2.5 tests in `backend/tests/stage3a2_5/test_audit.py`:
  - `test_near_duplicate_counter_detects_exact_and_tolerance_pairs` — **PASSED**
  - `test_group_aware_split_never_splits_duplicate_groups` — **PASSED**
  - `test_per_category_metrics_zero_support_returns_null_and_benign_excluded` — **PASSED**

### Files Created
- `backend/app/experiments/stage3a2_5_audit.py`
- `backend/tests/stage3a2_5/__init__.py`
- `backend/tests/stage3a2_5/test_audit.py`
- `docs/phase3a2_5_audit_report.md`
- Audit runtime outputs on disk: `artifacts/audits/stage3a2_5_audit.json`, `artifacts/audits/stage3a2_5/`

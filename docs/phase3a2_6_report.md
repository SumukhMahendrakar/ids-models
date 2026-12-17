# Stage 3A-2.6 Report: Closing Audit Gaps & Headline Group-Aware Results

**Date:** 2026-12-16  
**Dataset:** CIC-IDS2017 (`2,199,782` cleaned unique rows)  
**Headline Experiment (SQLite `experiments.id = 6`):** `traditional_closed_set_cic2017_group_nn_graph_0.01` (`config_hash = bf97fc685b37dad39edca3321712ca21d8da7cccea299a4130bd5022b6485ad2`)  
**Headline Split Hash:** `9c8f12a12a56816ed99fad37e84d5721baabcf12c005ee2cfcedf9400a329246` (`train = 1,322,135`, `val = 439,749`, `test = 437,898`, `seed = 42`)  
**Original Random-Split Experiment (Preserved in SQLite `experiments.id = 5`):** `traditional_closed_set_cic2017_random_split` (`split_hash = e73b2240f4fff0147a217cb1c672d84395465c0d8e0784f7934b5aee5799fe6e`, `"split_policy": "random_stratified"`)  
**Shared Budget (Identical Across All 4 Models):** `30` random-search trials × `3`-fold stratified CV on a `10%` stratified training subsample (`132,213` rows, `seed = 42`), scored by PR-AUC with F1 recorded, followed by full training refit (`1,322,135` rows) and validation-only operating-point threshold selection.  
**Results Artifact:** `artifacts/stage3a2_6/stage3a2_6_results.json`

---

## 1. Group-Aware Retraining Summary

All four traditional ML models (`logistic_regression`, `random_forest`, `xgboost`, `lightgbm`) were retrained under the Stage 3A-1 pipeline and Stage 3A-2 budget on the headline group-aware split (`nn_graph_l2_0.01`, `split_hash = 9c8f12a12a56816ed99fad37e84d5721baabcf12c005ee2cfcedf9400a329246`). All `120` search trial runs (`30 × 4`) and `4` final runs are stored in `artifacts/ids_platform.db` under `experiments.id = 6`, while `experiments.id = 5` retains the original random-split runs intact and labelled `traditional_closed_set_cic2017_random_split`.

---

## 2. Grouping Sensitivity & Headline Method Justification

Evaluated `random_forest` (`30` trials × `3`-fold CV on `10%` train subsample + full refit, `seed = 42`) across three quantization cell sizes (`delta = 0.005, 0.01, 0.02`) and nearest-neighbor connected-components graph grouping (`L2 <= 0.01`):

| Grouping Method | Group Count | Largest Group | Cross-Split Exact Matches | Cross-Split `L2 <= 1e-4` Neighbors (Share) | Cross-Split `L2 <= 1e-2` Neighbors | RF Test PR-AUC | RF Det @ `0.1%` FPR (Test FPR) |
|---|---:|---:|---:|---:|---:|---:|---|
| `quantized_delta_0.005` | 1,098,298 | 1,906 | 0 | 2,820 (0.641%) | 286,569 | 0.999787 | 0.996438 (`0.000836`) |
| `quantized_delta_0.01` | 952,400 | 3,163 | 0 | 984 (0.224%) | 254,304 | 0.999866 | 0.997932 (`0.000643`) |
| `quantized_delta_0.02` | 834,819 | 6,163 | 0 | 3,554 (0.806%) | 218,292 | 0.998525 | 0.975268 (`0.004242`) |
| **`nn_graph_l2_0.01` (Headline)** | **713,920** | **42,668** | **0** | **0 (0.000%)** | **25,212** | **0.992111** | **0.889777 (`0.000824`)** |

### Why `nn_graph_l2_0.01` Is Selected as the Headline Result
Results **change materially** between quantized grids and nearest-neighbor graph grouping (`RF` detection at `0.1%` FPR drops from `97.53%–99.79%` to `88.98%`, and `Test PR-AUC` drops from `0.9985–0.9999` to `0.9921`):
1. **Grid-boundary leakage in quantized cells:** Fixed hypercube quantization cuts through continuous attack and benign bursts straddling integer cell boundaries, leaving `984–3,554` cross-split `L2 <= 1e-4` neighbors and `>218,000` `L2 <= 1e-2` neighbors. Models can still memorize near-identical burst neighbors across train and test.
2. **Zero near-duplicate leakage at `1e-4` in `nn_graph_l2_0.01`:** Connected components on `L2 <= 0.01` pairs eliminate grid-boundary splits, achieving **`0` exact cross-split matches** and **`0` (`0.000%`) cross-split `L2 <= 1e-4` neighbors**, while cutting `L2 <= 1e-2` cross-split pairs by **10×** (`254,304 → 25,212`). Entire burst campaigns (up to `42,668` flows, `1.94%` of data) remain in a single partition, providing an honest closed-set generalization benchmark.

---

## 3. Uncertainty on Rare Categories (Headline `nn_graph_l2_0.01` Test Split, `0.1%` FPR Threshold)

Recall with exact raw counts (`detected / total`) and **95% Wilson score confidence intervals** (`z = 1.95996`):

| Model | `Infiltration` (`n = 8`) | `Heartbleed` (`n = 2`) | `Web Attack - Sql Injection` (`n = 2`) | `Bot` (`n = 634`) |
|---|---|---|---|---|
| `logistic_regression` | `2 / 8` = `0.2500` `[0.0715, 0.5907]` | `1 / 2` = `0.5000` `[0.0945, 0.9055]` | `0 / 2` = `0.0000` `[0.0000, 0.6576]` | `0 / 634` = `0.0000` `[0.0000, 0.0060]` |
| `random_forest` | `6 / 8` = `0.7500` `[0.4093, 0.9285]` | `2 / 2` = `1.0000` `[0.3424, 1.0000]` | `1 / 2` = `0.5000` `[0.0945, 0.9055]` | `51 / 634` = `0.0804` `[0.0617, 0.1042]` |
| `xgboost` | `1 / 8` = `0.1250` `[0.0224, 0.4709]` | `2 / 2` = `1.0000` `[0.3424, 1.0000]` | `2 / 2` = `1.0000` `[0.3424, 1.0000]` | `56 / 634` = `0.0883` `[0.0686, 0.1130]` |
| `lightgbm` | `3 / 8` = `0.3750` `[0.1368, 0.6943]` | `2 / 2` = `1.0000` `[0.3424, 1.0000]` | `2 / 2` = `1.0000` `[0.3424, 1.0000]` | `68 / 634` = `0.1073` `[0.0855, 0.1338]` |

*(Note: Under `nn_graph_l2_0.01`, `Bot` recall drops sharply compared to random/grid splits because unseen botnet C2 bursts are no longer leaked across partitions; `Heartbleed` and `Web Attack - Sql Injection` have `total = 2` test rows, giving wide Wilson CIs `[0.3424, 1.0000]` even at `2/2` detection.)*

---

## 4. `Bot` Failure Analysis for Logistic Regression

At the validation-fixed `0.1%` FPR threshold (`0.947135`), `logistic_regression` detects **`0 / 634` (`0.00%`)** `Bot` rows on the `nn_graph_l2_0.01` test split:

- **Predicted Probability `P(malicious)` Distribution:**
  - **`Bot` (`n = 634`):** `median = 0.2961`, `Q25 = 0.2420`, `Q75 = 0.2961`, **`IQR = 0.0541`** (`min = 5.68e-8`, **`max = 0.2966`**, `mean = 0.2557`). Every single `Bot` flow is tightly compressed around `0.24–0.30` — below both `0.5` and the `0.9471` operating point.
  - **`Normal` / `BENIGN` (`n = 360,455`):** `median = 0.0818`, `Q25 = 0.0429`, `Q75 = 0.2487`, **`IQR = 0.2058`** (`min = 9.35e-27`, `max = 1.0`, `mean = 0.1735`). Benign traffic's upper quartile (`0.2487`) overlaps `Bot`'s lower quartile (`0.2420`), and extreme benign outliers extend to `1.0`, forcing the `0.1%` FPR threshold to `0.9471` where `0` `Bot` rows pass.
- **Top 3 Features by Standardized Mean Difference (`|SMD|`) Between `Bot` and `Normal` (Test Split):**
  1. **`PSH Flag Count`:** `SMD = +1.3807` (`Bot` scaled mean `+1.3173` vs `Normal` `-0.0378`; LR coef `+0.2782`, expected logit shift `+0.3771`).
  2. **`Min Packet Length`:** `SMD = -0.7622` (`Bot` scaled mean `-0.6767` vs `Normal` `+0.1003`; LR coef `-0.4094`, expected logit shift `+0.3181`).
  3. **`Bwd Packet Length Min`:** `SMD = -0.6191` (`Bot` scaled mean `-0.5978` vs `Normal` `+0.0622`; LR coef `-0.5181`, expected logit shift `+0.3420`).
- **Mechanism:** Because `logistic_regression` fits a single global hyperplane dominated by high-volume `DoS Hulk` / `DDoS` patterns, each of the top 3 `Bot` shifts contributes only `~+0.32–0.38` logit — insufficient to push `Bot` probabilities past `0.30` or clear the `0.9471` low-FPR threshold.

---

## 5. Final Headline Table (Closed-Set CIC-IDS2017, `nn_graph_l2_0.01`)

*Authoritative closed-set comparison table for frontend display (`Experiment 6`, `split_hash = 9c8f12a12a56816ed99fad37e84d5721baabcf12c005ee2cfcedf9400a329246`):*

| Model | Val PR-AUC | Val F1 | Test PR-AUC | Test F1 | Test FPR (`0.5`) | Det @ `0.1%` FPR (Test FPR) | Det @ `1%` FPR (Test FPR) | Train (s) | Latency (ms/1k) | Size (MB) |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| `logistic_regression` | 0.944710 | 0.742644 | 0.906563 | 0.723498 | 0.118736 | 0.567566 (`0.000935`) | 0.630735 (`0.005399`) | 25.7914 | 0.0827 | 0.0012 |
| `random_forest` | 0.998885 | 0.960286 | 0.992111 | 0.864015 | 0.000094 | 0.889777 (`0.000824`) | 0.961352 (`0.021967`) | 93.2411 | 3.1795 | 27.9479 |
| `xgboost` | 0.999614 | 0.992649 | 0.998073 | 0.969246 | 0.000316 | 0.911806 (`0.000233`) | 0.989838 (`0.001495`) | 17.8933 | 0.3339 | 0.9170 |
| `lightgbm` | 0.999622 | 0.993709 | 0.998280 | 0.976530 | 0.000311 | 0.943959 (`0.000300`) | 0.989851 (`0.001645`) | 7.6211 | 0.9670 | 0.7443 |

### Headline Winning Hyperparameters (`Experiment 6`)
- **`logistic_regression` (Trial `26`, `3`-fold CV PR-AUC `0.9483`):** `C=1.40507, penalty="l1", class_weight="balanced", max_iter=200, tol=0.005, random_state=42`.
- **`random_forest` (Trial `27`, `3`-fold CV PR-AUC `0.999692`):** `n_estimators=150, max_depth=30, max_features="sqrt", min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=42`.
- **`xgboost` (Trial `3`, `3`-fold CV PR-AUC `0.999874`, `best_iteration = 137`):** `n_estimators=500, max_depth=9, learning_rate=0.233854, subsample=0.857546, colsample_bytree=0.911381, early_stopping_rounds=20, eval_metric="aucpr", tree_method="hist", n_jobs=-1, random_state=42`.
- **`lightgbm` (Trial `27`, `3`-fold CV PR-AUC `0.999872`, `best_iteration = 112`):** `n_estimators=500, num_leaves=61, learning_rate=0.15937, min_child_samples=46, feature_fraction=0.583486, early_stopping_rounds=20, class_weight="balanced", n_jobs=-1, random_state=42`.

---

## 6. Files Created/Changed & Test Results

### Files Created
- `backend/app/experiments/stage3a2_6_closing_gaps.py`
- `backend/tests/stage3a2_6/__init__.py`
- `backend/tests/stage3a2_6/test_stage3a2_6.py`
- `docs/phase3a2_6_report.md`
- Persisted artifacts & DB updates: `artifacts/stage3a2_6/grouping_sensitivity.json`, `artifacts/stage3a2_6/stage3a2_6_results.json`, `artifacts/stage3a2_6/sensitivity/`, `artifacts/models/bf97fc685b37dad3/`, and `artifacts/ids_platform.db` (`Experiment 5` labelled `traditional_closed_set_cic2017_random_split`, `Experiment 6` added for `nn_graph_l2_0.01`).

### Test Results
Command: `.\.venv\Scripts\pytest.exe backend\tests\stage3a1 backend\tests\stage3a2 backend\tests\stage3a2_5 backend\tests\stage3a2_6 tests\test_stage0_datasets.py -v`
- **Total pytest count:** **50 passed in 35.32s** (0 failed, 0 skipped, 0 warnings), including all 3 new Stage 3A-2.6 tests in `backend/tests/stage3a2_6/test_stage3a2_6.py`:
  - `test_group_assignment_and_split_identical_across_reruns` — **PASSED**
  - `test_wilson_interval_matches_reference_values` — **PASSED** (verified against `scipy.stats.binomtest(..., method="wilson")`)
  - `test_cross_split_exact_match_check_reports_and_fails_on_leak` — **PASSED**

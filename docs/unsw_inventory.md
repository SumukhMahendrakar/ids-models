# UNSW-NB15 Dataset Inventory

Manifest reference: `datasets/manifest_raw.json`

## 1. Files Inspected

| File | Role | Size (bytes) | Rows | Columns | UTF-8 BOM | Repeated Headers | SHA-256 |
|---|---|---:|---:|---:|:---:|---:|---|
| `datasets/raw/UNSW_NB15_training-set(in).csv` | `unsw_nb15_train` | 32,293,015 | 175,341 | 45 | No | 0 | `5e3eb6037dab1c7eabd79d3358ab89f76c11003979e21c6f1e1c2940aa269ae5` |
| `datasets/raw/UNSW_NB15_testing-set(in).csv` | `unsw_nb15_test` | 15,380,797 | 82,332 | 45 | No | 0 | `aa807a145f06f6883101bb649ce4344b632cc2828abd76af038a013a25bba2e8` |

---

## 2. Label (`attack_cat` and `label`) Distributions

All `attack_cat` values are clean (no extra whitespace, no mixed-case duplicates, no encoding issues). `Backdoor` is spelled singular (`Backdoor`, not `Backdoors`). Binary `label` aligns 100% with `attack_cat` (`Normal` ↔ `label=0`, all 9 attack categories ↔ `label=1`).

| `attack_cat` (exact value) | Binary `label` | Train Count | Train % | Test Count | Test % | Combined Count |
|---|---:|---:|---:|---:|---:|---:|
| `Normal` | 0 | 56,000 | 31.94% | 37,000 | 44.94% | 93,000 |
| `Generic` | 1 | 40,000 | 22.81% | 18,871 | 22.92% | 58,871 |
| `Exploits` | 1 | 33,393 | 19.04% | 11,132 | 13.52% | 44,525 |
| `Fuzzers` | 1 | 18,184 | 10.37% | 6,062 | 7.36% | 24,246 |
| `DoS` | 1 | 12,264 | 6.99% | 4,089 | 4.97% | 16,353 |
| `Reconnaissance` | 1 | 10,491 | 5.98% | 3,496 | 4.25% | 13,987 |
| `Analysis` | 1 | 2,000 | 1.14% | 677 | 0.82% | 2,677 |
| `Backdoor` | 1 | 1,746 | 1.00% | 583 | 0.71% | 2,329 |
| `Shellcode` | 1 | 1,133 | 0.65% | 378 | 0.46% | 1,511 |
| `Worms` | 1 | 130 | 0.07% | 44 | 0.05% | 174 |
| **Total** | | **175,341** | **100.00%** | **82,332** | **100.00%** | **257,673** |

Binary totals:
- **Train:** `label=0` (56,000 / 31.94%), `label=1` (119,341 / 68.06%)
- **Test:** `label=0` (37,000 / 44.94%), `label=1` (45,332 / 55.06%)

---

## 3. Data Quality, Duplicates, and Anomalies

| Check | Training Set | Testing Set | Notes |
|---|---:|---:|---|
| Missing / empty values | 0 | 0 | Clean |
| `NaN` values | 0 | 0 | Clean |
| `Infinity` / `-Infinity` values | 0 | 0 | Clean |
| Negative numeric values | 0 | 0 | All numeric features ≥ 0 |
| Repeated header rows inside body | 0 | 0 | Clean |
| Exact duplicate rows (including `id`) | 0 | 0 | `id` is unique `1..N` in each split |
| Duplicate rows excluding `id` (within split) | 67,601 | 26,387 | Substantial identical feature+label records |
| Test rows identical to Train rows (excluding `id`) | — | 4,247 | **5.16% of test rows overlap train identically** (leakage risk if not deduplicated or accounted for) |
| `is_ftp_login` > 1 | 22 (`2`: 6, `4`: 16) | 4 (`2`: 4) | Documented as `Binary` (`0`/`1`), actually integer count matching `ct_ftp_cmd` |
| Unique `proto` values | 133 | 131 | Categorical |
| Unique `service` values | 13 | 13 | Includes `"-"` (94,168 train / 47,153 test) |
| Unique `state` values | 9 | 7 | `no` (1), `PAR` (1), `URN` (1) appear only in train; `ACC` (4), `CLO` (1) appear only in test |

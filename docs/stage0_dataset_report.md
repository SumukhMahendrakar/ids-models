# Stage 0 Dataset Inventory & Preparation Report

**Generated:** 2026-12-15  
**Manifest Reference:** `datasets/manifest_raw.json` (11 raw files, 932,323,615 bytes total, all set read-only)  
**Combined Profile Reference:** `datasets/profiles/stage0_combined_profile.json`  
**Inventory & Schema Docs:** `docs/cic_inventory.md`, `docs/unsw_schema.md`, `docs/unsw_inventory.md`

---

## 1. Per-File Row Counts & Label Distributions

### 1.1 Raw Manifest Summary

| File | Role | Size (bytes) | Data Rows | Read-Only | SHA-256 |
|---|---|---:|---:|:---:|---|
| `datasets/raw/MachineLearningCVE/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` | `cic_ids2017` | 77,123,859 | 225,745 | Yes | `6ff1580f5f81c0ae28a26f7631721018577f5f7c5e0feac28b795fcfe7b411ee` |
| `datasets/raw/MachineLearningCVE/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` | `cic_ids2017` | 76,906,168 | 286,467 | Yes | `ca1824c51bfbb7b3c72290a11be04366ba8815878c6a1cc5c44cb1cee269e99b` |
| `datasets/raw/MachineLearningCVE/Friday-WorkingHours-Morning.pcap_ISCX.csv` | `cic_ids2017` | 58,316,725 | 191,033 | Yes | `53a41c24d570ea83b7ac55b2e94df94e7a8216aeb80a2af0246b6bc8bb543000` |
| `datasets/raw/MachineLearningCVE/Monday-WorkingHours.pcap_ISCX.csv` | `cic_ids2017` | 176,927,918 | 529,918 | Yes | `852c4beb34eda186f32561fa79df7a0747e92e1a6535b01270820dd9ffe17f34` |
| `datasets/raw/MachineLearningCVE/Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv` | `cic_ids2017` | 83,102,436 | 288,602 | Yes | `6bcda3857c2504676034e3ea57762d38393cc734cb377a726bd5cb153961b1b5` |
| `datasets/raw/MachineLearningCVE/Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` | `cic_ids2017` | 52,023,263 | 170,366 | Yes | `d67066211fb1689c78406f1506f4c44704ecb92088353d5c96d96d6474eb819d` |
| `datasets/raw/MachineLearningCVE/Tuesday-WorkingHours.pcap_ISCX.csv` | `cic_ids2017` | 135,078,995 | 445,909 | Yes | `52b8692ae8c7d2ed04671fe2b98335693c0a92c7ab157d8c8b534d6523080851` |
| `datasets/raw/MachineLearningCVE/Wednesday-workingHours.pcap_ISCX.csv` | `cic_ids2017` | 225,166,395 | 692,703 | Yes | `893c27dc968bf7a8adef1689f90be55ca4a4dc3088fb63d6ff247ac56856df2a` |
| `datasets/raw/NUSW-NB15_features(in).csv` | `unsw_nb15_schema` | 4,044 | 49 | Yes | `c55f19cceebb6360dc50f44f8a5f246ccefbcf8a6c604ac1ad46e643869cafce` |
| `datasets/raw/UNSW_NB15_testing-set(in).csv` | `unsw_nb15_test` | 15,380,797 | 82,332 | Yes | `aa807a145f06f6883101bb649ce4344b632cc2828abd76af038a013a25bba2e8` |
| `datasets/raw/UNSW_NB15_training-set(in).csv` | `unsw_nb15_train` | 32,293,015 | 175,341 | Yes | `5e3eb6037dab1c7eabd79d3358ab89f76c11003979e21c6f1e1c2940aa269ae5` |

### 1.2 CIC-IDS2017 Per-File & Combined Label Distribution (2,830,743 rows)

| File | Labels & Counts |
|---|---|
| `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` | `BENIGN`: 97,718; `DDoS`: 128,027 |
| `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` | `BENIGN`: 127,537; `PortScan`: 158,930 |
| `Friday-WorkingHours-Morning.pcap_ISCX.csv` | `BENIGN`: 189,067; `Bot`: 1,966 |
| `Monday-WorkingHours.pcap_ISCX.csv` | `BENIGN`: 529,918 |
| `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv` | `BENIGN`: 288,566; `Infiltration`: 36 |
| `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` | `BENIGN`: 168,186; `Web Attack \ufffd Brute Force`: 1,507; `Web Attack \ufffd XSS`: 652; `Web Attack \ufffd Sql Injection`: 21 |
| `Tuesday-WorkingHours.pcap_ISCX.csv` | `BENIGN`: 432,074; `FTP-Patator`: 7,938; `SSH-Patator`: 5,897 |
| `Wednesday-workingHours.pcap_ISCX.csv` | `BENIGN`: 440,031; `DoS Hulk`: 231,073; `DoS GoldenEye`: 10,293; `DoS slowloris`: 5,796; `DoS Slowhttptest`: 5,499; `Heartbleed`: 11 |

All 15 expected CIC-IDS2017 categories are present; 0 missing, 0 unexpected.

### 1.3 UNSW-NB15 Label Distribution (Train: 175,341 | Test: 82,332)

| `attack_cat` | Binary `label` | Train Count | Test Count | Combined |
|---|---:|---:|---:|---:|
| `Normal` | 0 | 56,000 | 37,000 | 93,000 |
| `Generic` | 1 | 40,000 | 18,871 | 58,871 |
| `Exploits` | 1 | 33,393 | 11,132 | 44,525 |
| `Fuzzers` | 1 | 18,184 | 6,062 | 24,246 |
| `DoS` | 1 | 12,264 | 4,089 | 16,353 |
| `Reconnaissance` | 1 | 10,491 | 3,496 | 13,987 |
| `Analysis` | 1 | 2,000 | 677 | 2,677 |
| `Backdoor` | 1 | 1,746 | 583 | 2,329 |
| `Shellcode` | 1 | 1,133 | 378 | 1,511 |
| `Worms` | 1 | 130 | 44 | 174 |

---

## 2. Renames, Duplicates, Encoding Issues, and Cleaning Findings

### 2.1 CIC-IDS2017 Findings
- **Leading-whitespace column renames:** **65 of 79 columns** in all 8 files start with a single leading space (e.g. `" Destination Port"` → `"Destination Port"`, `" Label"` → `"Label"`). Pipeline strips whitespace on a header copy only; raw CSVs remain untouched.
- **Duplicate column name:** `" Fwd Header Length"` appears twice in every file (0-based indices `34` and `55`). Verified **0 value differences** across all 2,830,743 rows; the second occurrence is dropped in pipeline normalization (`79 → 78` cleaned columns; `76` model features after excluding `Destination Port` and `Label`).
- **Repeated header rows inside data:** **0** across all 8 files.
- **Malformed rows:** **0** across all 8 files.
- **Encoding issue in `Web Attack` labels:** `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` stores UTF-8 bytes `\xef\xbf\xbd` (`U+FFFD` replacement character) in place of an en-dash across **2,180 rows** (`1,507` Brute Force + `652` XSS + `21` Sql Injection). `cic2017_map.yaml` maps those exact raw strings explicitly without altering raw files.
- **Infinity / NaN counts:**
  - `+Infinity`: `Flow Bytes/s` (**1,509**), `Flow Packets/s` (**2,867**).
  - `-Infinity`: **0**.
  - `NaN`: `Flow Bytes/s` (**1,358**).
- **Negative values in non-negative columns:**
  - `Init_Win_bytes_backward`: **1,441,552** (all `-1` sentinel).
  - `Init_Win_bytes_forward`: **1,001,189** (all `-1` sentinel).
  - `Flow IAT Min`: **2,891**; `Flow Duration`: **115**; `Flow Packets/s`: **115**; `Flow IAT Mean`: **115**; `Flow IAT Max`: **115**; `Flow Bytes/s`: **85**; `Fwd Header Length`: **35**; `min_seg_size_forward`: **35**; `Bwd Header Length`: **22**; `Fwd IAT Min`: **17**.
- **Exact duplicate rows:** **256,479** within individual files; **308,381** globally across all 8 files combined (leaving 2,522,362 unique rows).

### 2.2 UNSW-NB15 Findings
- **Dictionary vs CSV schema mismatches (`NUSW-NB15_features(in).csv` vs train/test CSVs):**
  - Dictionary file encoding is `cp1252` (2 lines fail strict UTF-8 due to byte `0x92`), and its header has a trailing space on `"Type "`.
  - **6 dictionary columns absent** from pre-split CSVs: `srcip`, `sport`, `dstip`, `dsport`, `Stime`, `Ltime`.
  - **2 CSV columns absent** from dictionary: `id`, `rate`.
  - **9 case mismatches:** `Sload`/`sload`, `Dload`/`dload`, `Spkts`/`spkts`, `Dpkts`/`dpkts`, `Sjit`/`sjit`, `Djit`/`djit`, `Sintpkt`/`sinpkt`, `Dintpkt`/`dinpkt`, `Label`/`label`.
  - **3 spelling mismatches:** `smeansz`/`smean`, `dmeansz`/`dmean`, `res_bdy_len`/`response_body_len`.
  - **1 internal whitespace mismatch:** `ct_src_ ltm` (dictionary) vs `ct_src_ltm` (CSV).
  - **Type anomaly:** `is_ftp_login` documented as `Binary` (`0`/`1`), actually contains `{0, 1, 2, 4}` in train (**22** rows > 1) and `{0, 1, 2}` in test (**4** rows > 1).
- **`attack_cat` formatting:** Cleanly trimmed, consistent casing, spelled **`Backdoor`** (singular, whereas dictionary text mentions `Backdoors`).
- **NaN / Infinity / Negative values:** **0** across both train and test CSVs.
- **Duplicates:**
  - Exact duplicates (with `id`): **0**.
  - Duplicates excluding `id`: **67,601** in train (38.55%), **26,387** in test (32.05%).
  - **Train-test overlap excluding `id`:** **4,247** test rows (5.16% of test set) are identical to training rows on all 42 features + labels.

---

## 3. Final Label Maps & Common Feature Space

### 3.1 Label Maps (`backend/app/data/label_maps/`)
- **`cic2017_map.yaml`** (15/15 observed labels, 100% coverage, strict mode):
  - `BENIGN` → `Normal`
  - `DoS Hulk` → `DoS Hulk`, `DoS GoldenEye` → `DoS GoldenEye`, `DoS slowloris` → `DoS slowloris`, `DoS Slowhttptest` → `DoS Slowhttptest`, `DDoS` → `DDoS`
  - `PortScan` → `PortScan`, `FTP-Patator` → `FTP-Patator`, `SSH-Patator` → `SSH-Patator`, `Bot` → `Bot`, `Infiltration` → `Infiltration`, `Heartbleed` → `Heartbleed`
  - `"Web Attack \ufffd Brute Force"` → `Web Attack - Brute Force`, `"Web Attack \ufffd XSS"` → `Web Attack - XSS`, `"Web Attack \ufffd Sql Injection"` → `Web Attack - Sql Injection`
- **`unsw_map.yaml`** (10/10 observed labels, 100% coverage, strict mode):
  - `Normal` → `Normal`, `DoS` → `DoS`, `Exploits` → `Exploits`, `Reconnaissance` → `Reconnaissance`, `Fuzzers` → `Fuzzers`, `Backdoor` → `Backdoor`, `Shellcode` → `Shellcode`, `Worms` → `Worms`, `Analysis` → `Analysis`, `Generic` → `Generic`.
- **`family_map.yaml`** (cross-dataset evaluation only):
  - `Normal` (`exact`), `DoS` (`approximate`), `Reconnaissance` (`approximate`), `Exploits` (`approximate`), `Infiltration_Backdoor` (`approximate`), plus dataset-specific families (`BruteForce`, `Botnet` for CIC only; `Fuzzers`, `Analysis`, `Shellcode`, `Worms`, `Generic` for UNSW only).

### 3.2 Common Feature Space (`backend/app/data/common_features.yaml`)
11 shared features (ports, IPs, timestamps, and IDs explicitly excluded):

| Common Feature | Unit | Equivalence | CIC-IDS2017 Source & Conversion | UNSW-NB15 Source & Conversion |
|---|---|---|---|---|
| `duration_s` | `seconds` | `exact` | `Flow Duration * 1e-6` | `dur * 1.0` |
| `fwd_packets` | `packets` | `exact` | `Total Fwd Packets` | `spkts` |
| `bwd_packets` | `packets` | `exact` | `Total Backward Packets` | `dpkts` |
| `fwd_bytes` | `bytes` | `approximate` | `Total Length of Fwd Packets` | `sbytes` |
| `bwd_bytes` | `bytes` | `approximate` | `Total Length of Bwd Packets` | `dbytes` |
| `fwd_pkt_len_mean` | `bytes` | `approximate` | `Fwd Packet Length Mean` | `smean` |
| `bwd_pkt_len_mean` | `bytes` | `approximate` | `Bwd Packet Length Mean` | `dmean` |
| `fwd_iat_mean_s` | `seconds` | `exact` | `Fwd IAT Mean * 1e-6` | `sinpkt * 1e-3` |
| `bwd_iat_mean_s` | `seconds` | `exact` | `Bwd IAT Mean * 1e-6` | `dinpkt * 1e-3` |
| `flow_pkt_rate_per_s` | `packets/s` | `exact` | `(Total Fwd Packets + Total Backward Packets) / (Flow Duration * 1e-6)` if `> 0` else `0.0` | `(spkts + dpkts) / dur` if `> 0` else `0.0` |
| `flow_byte_rate_per_s` | `bytes/s` | `approximate` | `(Total Length of Fwd Packets + Total Length of Bwd Packets) / (Flow Duration * 1e-6)` if `> 0` else `0.0` | `(sbytes + dbytes) / dur` if `> 0` else `0.0` |

---

## 4. Open Issues Needing a Human Decision

1. **Absent Phase 1 profiler and Phase 2 adapters:** At Stage 0 start, the repository contained only `.git/` (no commits) and `datasets/raw/*`; no pre-existing Phase 1 profiler, Phase 2 adapters, or model code existed. Stage 0 added `backend/app/data/` (`manifest.py`, `schema.py`, `profiler.py`, `yaml_utils.py`) and generated `datasets/profiles/stage0_combined_profile.json` directly against `datasets/manifest_raw.json`. Confirm whether subsequent Phase 1/Phase 2 modules should build directly on `backend/app/data/`.
2. **CIC `Inf`/`NaN` and negative artifact policy:** Decide whether downstream preprocessing should drop or clamp/impute the 115 negative `Flow Duration` rows (and derived negative rates/IATs), the 2,891 negative `Flow IAT Min` rows, the 35 negative `Fwd Header Length`/`min_seg_size_forward` rows, the 22 negative `Bwd Header Length` rows, and the raw `Flow Bytes/s` (`1,509` Inf, `1,358` NaN) / `Flow Packets/s` (`2,867` Inf) cells, as well as how to encode the `-1` sentinel in `Init_Win_bytes_forward`/`backward`.
3. **Deduplication & UNSW train-test overlap:** Decide whether to deduplicate the **308,381** exact duplicate rows in CIC-IDS2017 and the **67,601** / **26,387** feature-duplicate rows in UNSW train/test, and especially how to report metrics given **4,247** identical test rows appearing in UNSW train (5.16% leakage risk under naive benchmark evaluation).
4. **Cross-dataset byte-accounting discrepancy:** UNSW `sbytes`/`dbytes`/`smean`/`dmean` include packet headers (and `smean`/`dmean` are integer-rounded), whereas CIC `Total Length`/`Packet Length Mean` reflect payload bytes; decide whether cross-dataset experiments require header-byte adjustment or feature standardization per domain.
5. **`is_ftp_login` domain (`{0, 1, 2, 4}`):** Dictionary documents it as binary, but CSV contains integer counts matching `ct_ftp_cmd`; decide whether to binarize (`> 0`) or treat as count.
6. **Extreme class imbalance:** CIC `Heartbleed` (11), `Web Attack - Sql Injection` (21), `Infiltration` (36), and UNSW `Worms` (130 train / 44 test) require explicit minimum-support thresholds or stratified/grouped split rules in Phase 2/3.

---

## 5. Test Results

Command executed: `python -m unittest discover -s tests -v`

- `test_all_real_labels_are_mapped` — **ok** (scanned all 2,830,743 CIC rows + 175,341 UNSW train + 82,332 UNSW test rows)
- `test_combined_profile_matches_manifest_hashes` — **ok**
- `test_common_features_exist_in_both_datasets` — **ok**
- `test_family_map_references_only_canonical_labels` — **ok**
- `test_ports_ips_timestamps_ids_excluded_from_common_space` — **ok**
- `test_raw_manifest_hashes_and_readonly` — **ok**
- `test_tampered_file_hash_fails_verification` — **ok**
- `test_unmapped_label_raises_error` — **ok**
- `test_unsw_id_and_attack_cat_excluded_from_features` — **ok**

**Summary:** `Ran 9 tests in 22.719s — OK` (0 failures, 0 skipped).

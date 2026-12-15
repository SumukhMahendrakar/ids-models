# CIC-IDS2017 Dataset Inventory

Manifest reference: `datasets/manifest_raw.json`  
Inspection method: Chunked/streaming byte-level scan (50,000-line chunks) across all 8 CSV files in `datasets/raw/MachineLearningCVE/`.

---

## 1. File Inventory & Row Counts

| File | Size (bytes) | Data Rows | Repeated Headers | Malformed Rows | Within-File Exact Dups | SHA-256 |
|---|---:|---:|---:|---:|---:|---|
| `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` | 77,123,859 | 225,745 | 0 | 0 | 2,633 | `6ff1580f5f81c0ae28a26f7631721018577f5f7c5e0feac28b795fcfe7b411ee` |
| `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` | 76,906,168 | 286,467 | 0 | 0 | 72,353 | `ca1824c51bfbb7b3c72290a11be04366ba8815878c6a1cc5c44cb1cee269e99b` |
| `Friday-WorkingHours-Morning.pcap_ISCX.csv` | 58,316,725 | 191,033 | 0 | 0 | 6,888 | `53a41c24d570ea83b7ac55b2e94df94e7a8216aeb80a2af0246b6bc8bb543000` |
| `Monday-WorkingHours.pcap_ISCX.csv` | 176,927,918 | 529,918 | 0 | 0 | 26,935 | `852c4beb34eda186f32561fa79df7a0747e92e1a6535b01270820dd9ffe17f34` |
| `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv` | 83,102,436 | 288,602 | 0 | 0 | 35,630 | `6bcda3857c2504676034e3ea57762d38393cc734cb377a726bd5cb153961b1b5` |
| `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` | 52,023,263 | 170,366 | 0 | 0 | 6,066 | `d67066211fb1689c78406f1506f4c44704ecb92088353d5c96d96d6474eb819d` |
| `Tuesday-WorkingHours.pcap_ISCX.csv` | 135,078,995 | 445,909 | 0 | 0 | 24,065 | `52b8692ae8c7d2ed04671fe2b98335693c0a92c7ab157d8c8b534d6523080851` |
| `Wednesday-workingHours.pcap_ISCX.csv` | 225,166,395 | 692,703 | 0 | 0 | 81,909 | `893c27dc968bf7a8adef1689f90be55ca4a4dc3088fb63d6ff247ac56856df2a` |
| **Combined Total** | **884,645,759** | **2,830,743** | **0** | **0** | **256,479** *(intra)* | — |

- **Global exact duplicate rows across all 8 files combined:** **308,381** (256,479 within-file + 51,902 cross-file duplicates; 2,522,362 unique rows).
- **Repeated header lines inside data:** **0** across all 8 files.
- **UTF-8 BOM:** None. Non-UTF-8 byte lines: **0** (all files are valid UTF-8, though `U+FFFD` replacement characters are already encoded as UTF-8 bytes inside Web Attack labels).

---

## 2. Header Inspection, Whitespace Renames, and Duplicate Columns

All 8 files share the **exact same 79-column raw header** (`all_headers_identical = True`).
- **65 of 79 columns** have a **single leading space** (`" "` + name); **14 columns** have no leading/trailing spaces. No column has trailing spaces.
- **Duplicate column name:** `" Fwd Header Length"` (stripped: `"Fwd Header Length"`) appears **twice** in every file, at 0-based column indices **34** and **55**. Across all 2,830,743 rows, column 34 and column 55 have **0 differing values** (100% redundant duplicate).

### Exact Column List & Pipeline Whitespace Renames

| Idx | Exact Raw Header | Pipeline Stripped Name | Rename Applied? | Notes |
|---:|---|---|---:|---|
| 0 | `" Destination Port"` | `Destination Port` | Yes (lstrip) | Port feature (exclude from common feature space) |
| 1 | `" Flow Duration"` | `Flow Duration` | Yes (lstrip) | Microseconds |
| 2 | `" Total Fwd Packets"` | `Total Fwd Packets` | Yes (lstrip) | |
| 3 | `" Total Backward Packets"` | `Total Backward Packets` | Yes (lstrip) | |
| 4 | `"Total Length of Fwd Packets"` | `Total Length of Fwd Packets` | No | |
| 5 | `" Total Length of Bwd Packets"` | `Total Length of Bwd Packets` | Yes (lstrip) | |
| 6 | `" Fwd Packet Length Max"` | `Fwd Packet Length Max` | Yes (lstrip) | |
| 7 | `" Fwd Packet Length Min"` | `Fwd Packet Length Min` | Yes (lstrip) | |
| 8 | `" Fwd Packet Length Mean"` | `Fwd Packet Length Mean` | Yes (lstrip) | |
| 9 | `" Fwd Packet Length Std"` | `Fwd Packet Length Std` | Yes (lstrip) | |
| 10 | `"Bwd Packet Length Max"` | `Bwd Packet Length Max` | No | |
| 11 | `" Bwd Packet Length Min"` | `Bwd Packet Length Min` | Yes (lstrip) | |
| 12 | `" Bwd Packet Length Mean"` | `Bwd Packet Length Mean` | Yes (lstrip) | |
| 13 | `" Bwd Packet Length Std"` | `Bwd Packet Length Std` | Yes (lstrip) | |
| 14 | `"Flow Bytes/s"` | `Flow Bytes/s` | No | |
| 15 | `" Flow Packets/s"` | `Flow Packets/s` | Yes (lstrip) | |
| 16 | `" Flow IAT Mean"` | `Flow IAT Mean` | Yes (lstrip) | Microseconds |
| 17 | `" Flow IAT Std"` | `Flow IAT Std` | Yes (lstrip) | |
| 18 | `" Flow IAT Max"` | `Flow IAT Max` | Yes (lstrip) | |
| 19 | `" Flow IAT Min"` | `Flow IAT Min` | Yes (lstrip) | |
| 20 | `"Fwd IAT Total"` | `Fwd IAT Total` | No | |
| 21 | `" Fwd IAT Mean"` | `Fwd IAT Mean` | Yes (lstrip) | Microseconds |
| 22 | `" Fwd IAT Std"` | `Fwd IAT Std` | Yes (lstrip) | |
| 23 | `" Fwd IAT Max"` | `Fwd IAT Max` | Yes (lstrip) | |
| 24 | `" Fwd IAT Min"` | `Fwd IAT Min` | Yes (lstrip) | |
| 25 | `"Bwd IAT Total"` | `Bwd IAT Total` | No | |
| 26 | `" Bwd IAT Mean"` | `Bwd IAT Mean` | Yes (lstrip) | Microseconds |
| 27 | `" Bwd IAT Std"` | `Bwd IAT Std` | Yes (lstrip) | |
| 28 | `" Bwd IAT Max"` | `Bwd IAT Max` | Yes (lstrip) | |
| 29 | `" Bwd IAT Min"` | `Bwd IAT Min` | Yes (lstrip) | |
| 30 | `"Fwd PSH Flags"` | `Fwd PSH Flags` | No | |
| 31 | `" Bwd PSH Flags"` | `Bwd PSH Flags` | Yes (lstrip) | |
| 32 | `" Fwd URG Flags"` | `Fwd URG Flags` | Yes (lstrip) | |
| 33 | `" Bwd URG Flags"` | `Bwd URG Flags` | Yes (lstrip) | |
| 34 | `" Fwd Header Length"` | `Fwd Header Length` | Yes (lstrip) | **Duplicate column (1st occurrence)** |
| 35 | `" Bwd Header Length"` | `Bwd Header Length` | Yes (lstrip) | |
| 36 | `"Fwd Packets/s"` | `Fwd Packets/s` | No | |
| 37 | `" Bwd Packets/s"` | `Bwd Packets/s` | Yes (lstrip) | |
| 38 | `" Min Packet Length"` | `Min Packet Length` | Yes (lstrip) | |
| 39 | `" Max Packet Length"` | `Max Packet Length` | Yes (lstrip) | |
| 40 | `" Packet Length Mean"` | `Packet Length Mean` | Yes (lstrip) | |
| 41 | `" Packet Length Std"` | `Packet Length Std` | Yes (lstrip) | |
| 42 | `" Packet Length Variance"` | `Packet Length Variance` | Yes (lstrip) | |
| 43 | `"FIN Flag Count"` | `FIN Flag Count` | No | |
| 44 | `" SYN Flag Count"` | `SYN Flag Count` | Yes (lstrip) | |
| 45 | `" RST Flag Count"` | `RST Flag Count` | Yes (lstrip) | |
| 46 | `" PSH Flag Count"` | `PSH Flag Count` | Yes (lstrip) | |
| 47 | `" ACK Flag Count"` | `ACK Flag Count` | Yes (lstrip) | |
| 48 | `" URG Flag Count"` | `URG Flag Count` | Yes (lstrip) | |
| 49 | `" CWE Flag Count"` | `CWE Flag Count` | Yes (lstrip) | |
| 50 | `" ECE Flag Count"` | `ECE Flag Count` | Yes (lstrip) | |
| 51 | `" Down/Up Ratio"` | `Down/Up Ratio` | Yes (lstrip) | |
| 52 | `" Average Packet Size"` | `Average Packet Size` | Yes (lstrip) | |
| 53 | `" Avg Fwd Segment Size"` | `Avg Fwd Segment Size` | Yes (lstrip) | |
| 54 | `" Avg Bwd Segment Size"` | `Avg Bwd Segment Size` | Yes (lstrip) | |
| 55 | `" Fwd Header Length"` | `Fwd Header Length` | Yes (lstrip) | **Duplicate column (2nd occurrence, identical values to idx 34)** |
| 56 | `"Fwd Avg Bytes/Bulk"` | `Fwd Avg Bytes/Bulk` | No | |
| 57 | `" Fwd Avg Packets/Bulk"` | `Fwd Avg Packets/Bulk` | Yes (lstrip) | |
| 58 | `" Fwd Avg Bulk Rate"` | `Fwd Avg Bulk Rate` | Yes (lstrip) | |
| 59 | `" Bwd Avg Bytes/Bulk"` | `Bwd Avg Bytes/Bulk` | Yes (lstrip) | |
| 60 | `" Bwd Avg Packets/Bulk"` | `Bwd Avg Packets/Bulk` | Yes (lstrip) | |
| 61 | `"Bwd Avg Bulk Rate"` | `Bwd Avg Bulk Rate` | No | |
| 62 | `"Subflow Fwd Packets"` | `Subflow Fwd Packets` | No | |
| 63 | `" Subflow Fwd Bytes"` | `Subflow Fwd Bytes` | Yes (lstrip) | |
| 64 | `" Subflow Bwd Packets"` | `Subflow Bwd Packets` | Yes (lstrip) | |
| 65 | `" Subflow Bwd Bytes"` | `Subflow Bwd Bytes` | Yes (lstrip) | |
| 66 | `"Init_Win_bytes_forward"` | `Init_Win_bytes_forward` | No | Uses `-1` sentinel |
| 67 | `" Init_Win_bytes_backward"` | `Init_Win_bytes_backward` | Yes (lstrip) | Uses `-1` sentinel |
| 68 | `" act_data_pkt_fwd"` | `act_data_pkt_fwd` | Yes (lstrip) | |
| 69 | `" min_seg_size_forward"` | `min_seg_size_forward` | Yes (lstrip) | |
| 70 | `"Active Mean"` | `Active Mean` | No | |
| 71 | `" Active Std"` | `Active Std` | Yes (lstrip) | |
| 72 | `" Active Max"` | `Active Max` | Yes (lstrip) | |
| 73 | `" Active Min"` | `Active Min` | Yes (lstrip) | |
| 74 | `"Idle Mean"` | `Idle Mean` | No | |
| 75 | `" Idle Std"` | `Idle Std` | Yes (lstrip) | |
| 76 | `" Idle Max"` | `Idle Max` | Yes (lstrip) | |
| 77 | `" Idle Min"` | `Idle Min` | Yes (lstrip) | |
| 78 | `" Label"` | `Label` | Yes (lstrip) | Target label |

---

## 3. Label Values, Byte Encodings, and Counts

### Encoding Anomaly Found
In `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv`, the three Web Attack labels contain the **UTF-8 encoded Unicode Replacement Character `U+FFFD` (`\xef\xbf\xbd`)** where an en-dash (`–`) originally appeared prior to upstream export:
- `b'Web Attack \xef\xbf\xbd Brute Force'` (`5765622041747461636b20efbfbd20427275746520466f726365`)
- `b'Web Attack \xef\xbf\xbd Sql Injection'` (`5765622041747461636b20efbfbd2053716c20496e6a656374696f6e`)
- `b'Web Attack \xef\xbf\xbd XSS'` (`5765622041747461636b20efbfbd20585353`)

Because raw files are immutable, the label map MUST match these exact raw strings (or normalize `U+FFFD` only via explicit, audited mapping keys — we include the exact raw string keys in `cic2017_map.yaml`).

### Per-File Label Counts

| File | Exact Label (`bytes_repr`) | Count |
|---|---|---:|
| `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` | `b'BENIGN'` | 97,718 |
| `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` | `b'DDoS'` | 128,027 |
| `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` | `b'BENIGN'` | 127,537 |
| `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` | `b'PortScan'` | 158,930 |
| `Friday-WorkingHours-Morning.pcap_ISCX.csv` | `b'BENIGN'` | 189,067 |
| `Friday-WorkingHours-Morning.pcap_ISCX.csv` | `b'Bot'` | 1,966 |
| `Monday-WorkingHours.pcap_ISCX.csv` | `b'BENIGN'` | 529,918 |
| `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv` | `b'BENIGN'` | 288,566 |
| `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv` | `b'Infiltration'` | 36 |
| `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` | `b'BENIGN'` | 168,186 |
| `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` | `b'Web Attack \xef\xbf\xbd Brute Force'` | 1,507 |
| `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` | `b'Web Attack \xef\xbf\xbd Sql Injection'` | 21 |
| `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` | `b'Web Attack \xef\xbf\xbd XSS'` | 652 |
| `Tuesday-WorkingHours.pcap_ISCX.csv` | `b'BENIGN'` | 432,074 |
| `Tuesday-WorkingHours.pcap_ISCX.csv` | `b'FTP-Patator'` | 7,938 |
| `Tuesday-WorkingHours.pcap_ISCX.csv` | `b'SSH-Patator'` | 5,897 |
| `Wednesday-workingHours.pcap_ISCX.csv` | `b'BENIGN'` | 440,031 |
| `Wednesday-workingHours.pcap_ISCX.csv` | `b'DoS GoldenEye'` | 10,293 |
| `Wednesday-workingHours.pcap_ISCX.csv` | `b'DoS Hulk'` | 231,073 |
| `Wednesday-workingHours.pcap_ISCX.csv` | `b'DoS Slowhttptest'` | 5,499 |
| `Wednesday-workingHours.pcap_ISCX.csv` | `b'DoS slowloris'` | 5,796 |
| `Wednesday-workingHours.pcap_ISCX.csv` | `b'Heartbleed'` | 11 |

### Total Label Counts Across All 8 Files & Category Verification

All 15 expected categories are present (0 missing, 0 unexpected):

| # | Exact Raw Label (UTF-8) | `bytes_repr` | Total Count | Share |
|---:|---|---|---:|---:|
| 1 | `BENIGN` | `b'BENIGN'` | 2,273,097 | 80.300% |
| 2 | `DoS Hulk` | `b'DoS Hulk'` | 231,073 | 8.163% |
| 3 | `PortScan` | `b'PortScan'` | 158,930 | 5.614% |
| 4 | `DDoS` | `b'DDoS'` | 128,027 | 4.523% |
| 5 | `DoS GoldenEye` | `b'DoS GoldenEye'` | 10,293 | 0.364% |
| 6 | `FTP-Patator` | `b'FTP-Patator'` | 7,938 | 0.280% |
| 7 | `SSH-Patator` | `b'SSH-Patator'` | 5,897 | 0.208% |
| 8 | `DoS slowloris` | `b'DoS slowloris'` | 5,796 | 0.205% |
| 9 | `DoS Slowhttptest` | `b'DoS Slowhttptest'` | 5,499 | 0.194% |
| 10 | `Bot` | `b'Bot'` | 1,966 | 0.069% |
| 11 | `Web Attack \ufffd Brute Force` | `b'Web Attack \xef\xbf\xbd Brute Force'` | 1,507 | 0.053% |
| 12 | `Web Attack \ufffd XSS` | `b'Web Attack \xef\xbf\xbd XSS'` | 652 | 0.023% |
| 13 | `Infiltration` | `b'Infiltration'` | 36 | 0.001% |
| 14 | `Web Attack \ufffd Sql Injection` | `b'Web Attack \xef\xbf\xbd Sql Injection'` | 21 | 0.001% |
| 15 | `Heartbleed` | `b'Heartbleed'` | 11 | <0.001% |
| | **Total** | | **2,830,743** | **100.000%** |

---

## 4. NaN, Infinity, -Infinity, and Negative Value Counts

### `Infinity`, `-Infinity`, and `NaN`

| Column | `+Infinity` | `-Infinity` | `NaN` | Empty |
|---|---:|---:|---:|---:|
| `Flow Bytes/s` | 1,509 | 0 | 1,358 | 0 |
| `Flow Packets/s` | 2,867 | 0 | 0 | 0 |
| All other 76 numeric columns | 0 | 0 | 0 | 0 |

Per-file breakdown of `Inf` / `NaN`:
- `Friday-Afternoon-DDos`: `Flow Bytes/s` (30 Inf, 4 NaN), `Flow Packets/s` (34 Inf)
- `Friday-Afternoon-PortScan`: `Flow Bytes/s` (356 Inf, 15 NaN), `Flow Packets/s` (371 Inf)
- `Friday-Morning`: `Flow Bytes/s` (94 Inf, 28 NaN), `Flow Packets/s` (122 Inf)
- `Monday`: `Flow Bytes/s` (373 Inf, 64 NaN), `Flow Packets/s` (437 Inf)
- `Thursday-Infilteration`: `Flow Bytes/s` (189 Inf, 18 NaN), `Flow Packets/s` (207 Inf)
- `Thursday-WebAttacks`: `Flow Bytes/s` (115 Inf, 20 NaN), `Flow Packets/s` (135 Inf)
- `Tuesday`: `Flow Bytes/s` (63 Inf, 201 NaN), `Flow Packets/s` (264 Inf)
- `Wednesday`: `Flow Bytes/s` (289 Inf, 1,008 NaN), `Flow Packets/s` (1,297 Inf)

### Negative Values in Non-Negative Features

| Column | Negative Count | Notes |
|---|---:|---|
| `Init_Win_bytes_backward` | 1,441,552 | All values are `-1` (CICFlowMeter sentinel for non-TCP/unset) |
| `Init_Win_bytes_forward` | 1,001,189 | All values are `-1` (CICFlowMeter sentinel for non-TCP/unset) |
| `Flow IAT Min` | 2,891 | CICFlowMeter timestamp/clock-skew artifact |
| `Flow Duration` | 115 | CICFlowMeter negative flow duration bug |
| `Flow Packets/s` | 115 | Derived from negative `Flow Duration` |
| `Flow IAT Mean` | 115 | Derived from negative `Flow Duration` |
| `Flow IAT Max` | 115 | Derived from negative `Flow Duration` |
| `Flow Bytes/s` | 85 | Derived from negative `Flow Duration` |
| `Fwd Header Length` (idx 34) | 35 | CICFlowMeter integer overflow / malformed header bug |
| `Fwd Header Length` (idx 55) | 35 | Identical duplicate of idx 34 |
| `min_seg_size_forward` | 35 | Co-occurs with negative `Fwd Header Length` |
| `Bwd Header Length` | 22 | CICFlowMeter integer overflow / malformed header bug |
| `Fwd IAT Min` | 17 | CICFlowMeter timestamp/clock-skew artifact |

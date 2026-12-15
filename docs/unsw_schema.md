# UNSW-NB15 Schema & Dictionary Comparison

Source dictionary: `datasets/raw/NUSW-NB15_features(in).csv` (49 feature definitions; encoding `cp1252` due to curly apostrophe `0x92` in descriptions for `res_bdy_len` and `tcprtt`).
Compared against:
- `datasets/raw/UNSW_NB15_training-set(in).csv` (45 columns, 175,341 rows)
- `datasets/raw/UNSW_NB15_testing-set(in).csv` (45 columns, 82,332 rows)

Both CSVs share the exact same 45-column header.

---

## 1. Full Feature Dictionary (`NUSW-NB15_features(in).csv`)

Note: The dictionary CSV header itself is `["No.", "Name", "Type ", "Description"]` (trailing space on `"Type "`).

| No. | Dict Name | Dict Type | CSV Column | Status / Difference | Description |
|---:|---|---|---|---|---|
| 1 | `srcip` | `nominal` | *(absent)* | Missing from train/test CSVs | Source IP address |
| 2 | `sport` | `integer` | *(absent)* | Missing from train/test CSVs | Source port number |
| 3 | `dstip` | `nominal` | *(absent)* | Missing from train/test CSVs | Destination IP address |
| 4 | `dsport` | `integer` | *(absent)* | Missing from train/test CSVs | Destination port number |
| 5 | `proto` | `nominal` | `proto` | Exact match (`str`, 133 train / 131 test values) | Transaction protocol |
| 6 | `state` | `nominal` | `state` | Exact match (`str`, 9 train / 7 test values) | State and dependent protocol |
| 7 | `dur` | `Float` | `dur` | Exact match (`float`/`int`) | Record total duration |
| 8 | `sbytes` | `Integer` | `sbytes` | Exact match (`int`) | Source to destination transaction bytes |
| 9 | `dbytes` | `Integer` | `dbytes` | Exact match (`int`) | Destination to source transaction bytes |
| 10 | `sttl` | `Integer` | `sttl` | Exact match (`int`) | Source to destination TTL |
| 11 | `dttl` | `Integer` | `dttl` | Exact match (`int`) | Destination to source TTL |
| 12 | `sloss` | `Integer` | `sloss` | Exact match (`int`) | Source packets retransmitted or dropped |
| 13 | `dloss` | `Integer` | `dloss` | Exact match (`int`) | Destination packets retransmitted or dropped |
| 14 | `service` | `nominal` | `service` | Exact match (`str`, 13 values including `-`) | Network service (`http`, `ftp`, `dns`, `-`, etc.) |
| 15 | `Sload` | `Float` | `sload` | **Case mismatch** (`Sload` vs `sload`) | Source bits per second |
| 16 | `Dload` | `Float` | `dload` | **Case mismatch** (`Dload` vs `dload`) | Destination bits per second |
| 17 | `Spkts` | `integer` | `spkts` | **Case mismatch** (`Spkts` vs `spkts`) | Source to destination packet count |
| 18 | `Dpkts` | `integer` | `dpkts` | **Case mismatch** (`Dpkts` vs `dpkts`) | Destination to source packet count |
| 19 | `swin` | `integer` | `swin` | Exact match (`int`) | Source TCP window advertisement value |
| 20 | `dwin` | `integer` | `dwin` | Exact match (`int`) | Destination TCP window advertisement value |
| 21 | `stcpb` | `integer` | `stcpb` | Exact match (`int`) | Source TCP base sequence number |
| 22 | `dtcpb` | `integer` | `dtcpb` | Exact match (`int`) | Destination TCP base sequence number |
| 23 | `smeansz` | `integer` | `smean` | **Spelling mismatch** (`smeansz` vs `smean`) | Mean flow packet size transmitted by src |
| 24 | `dmeansz` | `integer` | `dmean` | **Spelling mismatch** (`dmeansz` vs `dmean`) | Mean flow packet size transmitted by dst |
| 25 | `trans_depth` | `integer` | `trans_depth` | Exact match (`int`) | HTTP pipelined request/response depth |
| 26 | `res_bdy_len` | `integer` | `response_body_len` | **Spelling mismatch** (`res_bdy_len` vs `response_body_len`) | Uncompressed HTTP server response content size |
| 27 | `Sjit` | `Float` | `sjit` | **Case mismatch** (`Sjit` vs `sjit`) | Source jitter (mSec) |
| 28 | `Djit` | `Float` | `djit` | **Case mismatch** (`Djit` vs `djit`) | Destination jitter (mSec) |
| 29 | `Stime` | `Timestamp` | *(absent)* | Missing from train/test CSVs | Record start time |
| 30 | `Ltime` | `Timestamp` | *(absent)* | Missing from train/test CSVs | Record last time |
| 31 | `Sintpkt` | `Float` | `sinpkt` | **Case mismatch** (`Sintpkt` vs `sinpkt`) | Source interpacket arrival time (mSec) |
| 32 | `Dintpkt` | `Float` | `dinpkt` | **Case mismatch** (`Dintpkt` vs `dinpkt`) | Destination interpacket arrival time (mSec) |
| 33 | `tcprtt` | `Float` | `tcprtt` | Exact match (`float`/`int`) | TCP setup RTT (`synack + ackdat`) |
| 34 | `synack` | `Float` | `synack` | Exact match (`float`/`int`) | TCP setup time between SYN and SYN_ACK |
| 35 | `ackdat` | `Float` | `ackdat` | Exact match (`float`/`int`) | TCP setup time between SYN_ACK and ACK |
| 36 | `is_sm_ips_ports` | `Binary` | `is_sm_ips_ports` | Exact match (`0`/`1`) | 1 if src/dst IPs and ports equal, else 0 |
| 37 | `ct_state_ttl` | `Integer` | `ct_state_ttl` | Exact match (`int`) | Count per state/TTL range |
| 38 | `ct_flw_http_mthd` | `Integer` | `ct_flw_http_mthd` | Exact match (`int`) | Count of flows with HTTP methods |
| 39 | `is_ftp_login` | `Binary` | `is_ftp_login` | **Type/domain mismatch**: dict says `Binary`, CSV has values `{0, 1, 2, 4}` | 1 if FTP session accessed by user/password |
| 40 | `ct_ftp_cmd` | `integer` | `ct_ftp_cmd` | Exact match (`int`) | Count of flows with FTP commands |
| 41 | `ct_srv_src` | `integer` | `ct_srv_src` | Exact match (`int`) | Same service and src in last 100 connections |
| 42 | `ct_srv_dst` | `integer` | `ct_srv_dst` | Exact match (`int`) | Same service and dst in last 100 connections |
| 43 | `ct_dst_ltm` | `integer` | `ct_dst_ltm` | Exact match (`int`) | Same dst in last 100 connections |
| 44 | `ct_src_ ltm` | `integer` | `ct_src_ltm` | **Whitespace mismatch** (`ct_src_ ltm` has space vs `ct_src_ltm`) | Same src in last 100 connections |
| 45 | `ct_src_dport_ltm` | `integer` | `ct_src_dport_ltm` | Exact match (`int`) | Same src and dport in last 100 connections |
| 46 | `ct_dst_sport_ltm` | `integer` | `ct_dst_sport_ltm` | Exact match (`int`) | Same dst and sport in last 100 connections |
| 47 | `ct_dst_src_ltm` | `integer` | `ct_dst_src_ltm` | Exact match (`int`) | Same src and dst in last 100 connections |
| 48 | `attack_cat` | `nominal` | `attack_cat` | Exact match (`str`, 10 classes) | Attack category name (or `Normal` in pre-split CSVs) |
| 49 | `Label` | `binary` | `label` | **Case mismatch** (`Label` vs `label`) | 0 for normal, 1 for attack |

---

## 2. Columns Present in CSVs but Absent from Dictionary

| CSV Column | Observed Type | Description / Role |
|---|---|---|
| `id` | `int` (`1..175341` train, `1..82332` test) | Sequential record identifier (MUST be excluded from features) |
| `rate` | `float`/`int` | Packet rate per second (present in pre-split train/test CSVs, undocumented in `NUSW-NB15_features(in).csv`) |

---

## 3. Summary of Schema Mismatches

1. **6 dictionary columns absent from pre-split train/test CSVs:** `srcip`, `sport`, `dstip`, `dsport`, `Stime`, `Ltime` (all PII / port / timestamp columns were already stripped from the official train/test split).
2. **2 CSV columns absent from dictionary:** `id`, `rate`.
3. **8 case mismatches:** `Sload`/`sload`, `Dload`/`dload`, `Spkts`/`spkts`, `Dpkts`/`dpkts`, `Sjit`/`sjit`, `Djit`/`djit`, `Sintpkt`/`sinpkt`, `Dintpkt`/`dinpkt`, plus `Label`/`label` (9 total).
4. **3 spelling mismatches:** `smeansz`/`smean`, `dmeansz`/`dmean`, `res_bdy_len`/`response_body_len`.
5. **1 internal whitespace mismatch:** `ct_src_ ltm` (dictionary) vs `ct_src_ltm` (CSV). Also `"Type "` in the dictionary header has a trailing space.
6. **Column ordering differs:** CSV order is `id, dur, proto, service, state, spkts, dpkts, sbytes, dbytes, rate, ... , attack_cat, label`.
7. **Type / value anomaly:** `is_ftp_login` is documented as `Binary` (`0`/`1`), but contains `{0, 1, 2, 4}` in training and `{0, 1, 2}` in testing.
8. **Target columns & `attack_cat` formatting:**
   - Both train and test CSVs contain `id`, `attack_cat`, and `label`.
   - Every `attack_cat` value is cleanly trimmed with **no leading/trailing spaces** and **consistent Title/CamelCase**.
   - Spelling is **`Backdoor`** (singular) in both CSVs, whereas the dictionary description text says `Backdoors` (plural) and omits `Normal` (which is present in `attack_cat` for `label == 0`).

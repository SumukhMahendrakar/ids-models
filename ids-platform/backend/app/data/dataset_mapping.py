"""Dataset adapters: family detection, label standardisation and the cross-dataset family map.

Design rules (spec section 3):
  * ORIGINAL labels are never modified. Standardised labels live in separate columns.
  * Nothing is merged silently. Every raw->standard mapping is an explicit table below; labels not in the
    table are reported as UNMAPPED (and the pipeline errors by default) instead of being guessed.
  * `standard category` is dataset-faithful (e.g. DoS and DDoS stay distinct). The coarser
    `cross-dataset family` is a separate, documented and deliberately approximate map used only for
    cross-dataset experiments.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

BENIGN = "Benign"
RAW_COL, CAT_COL, BIN_COL = "__raw_label__", "__category__", "__binary__"


def norm_label(x: object) -> str:
    """Lower-case and collapse non-alphanumerics. Makes 'Web Attack – XSS', 'Web Attack \ufffd XSS' (the
    mojibake present in the public CIC-IDS2017 CSVs) and 'web attack xss' identical."""
    return re.sub(r"[^a-z0-9]+", " ", str(x).strip().lower()).strip()


class UnmappedLabelError(ValueError):
    def __init__(self, unmapped: dict[str, int]):
        self.unmapped = unmapped
        super().__init__(f"Labels with no explicit mapping: {unmapped}. Add them to the adapter or choose on_unmapped='drop'.")


@dataclass
class LabelResult:
    category: pd.Series          # standard category (NaN where unmapped)
    binary: pd.Series            # 0 benign / 1 malicious (NaN where unmapped)
    unmapped: dict[str, int]
    table: list[dict]            # [{raw, standard, count}] for display/documentation


@dataclass
class DatasetAdapter:
    family: str
    display: str
    label_map: dict[str, str]                      # normalised raw label -> standard category
    benign_when_missing: bool = False              # UNSW: blank attack_cat + binary label 0 means Benign
    notes: str = ""

    def map_raw(self, raw: object) -> str | None:
        return self.label_map.get(norm_label(raw))

    def standardize(self, df: pd.DataFrame, label_col: str, binary_col: str | None = None) -> LabelResult:
        raw = df[label_col].astype("string").str.strip()
        key = raw.str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
        cat = key.map(self.label_map)
        if self.benign_when_missing and binary_col and binary_col in df:
            blank = raw.isna() | (raw == "")
            zero = pd.to_numeric(df[binary_col], errors="coerce") == 0
            cat = cat.where(~(blank & zero), BENIGN)
        cat = cat.astype(object)
        bad = cat.isna()
        unmapped = raw[bad].fillna("<missing>").value_counts().to_dict()
        binary = pd.Series(np.where(bad, np.nan, (cat != BENIGN).astype(float)), index=df.index)
        tbl = (pd.DataFrame({"raw": raw.fillna("<missing>"), "standard": cat.fillna("UNMAPPED")})
               .value_counts().reset_index(name="count").to_dict("records"))
        return LabelResult(cat, binary, {str(k): int(v) for k, v in unmapped.items()}, tbl)

    def describe_raw_counts(self, class_distribution: dict[str, int]) -> tuple[list[dict], dict[str, int]]:
        """Map profile-level raw counts (no data reload) to the standard taxonomy."""
        rows, unmapped = [], {}
        for raw, n in class_distribution.items():
            std = self.map_raw(raw)
            if raw == "<missing>" and self.benign_when_missing:
                std = f"{BENIGN} (only where binary label = 0)"
            if std is None:
                unmapped[raw] = n
            rows.append({"raw": raw, "standard": std or "UNMAPPED", "count": n})
        return rows, unmapped


CIC_LABELS = {
    "benign": BENIGN,
    "dos hulk": "DoS", "dos goldeneye": "DoS", "dos slowloris": "DoS", "dos slowhttptest": "DoS",
    "ddos": "DDoS",
    "heartbleed": "Heartbleed",
    "portscan": "PortScan",
    "bot": "Botnet",
    "ftp patator": "BruteForce", "ssh patator": "BruteForce",
    "web attack brute force": "WebAttack", "web attack xss": "WebAttack", "web attack sql injection": "WebAttack",
    "infiltration": "Infiltration",
}
UNSW_LABELS = {
    "normal": BENIGN, "benign": BENIGN,
    "fuzzers": "Fuzzers", "analysis": "Analysis", "backdoor": "Backdoor", "backdoors": "Backdoor",
    "dos": "DoS", "exploits": "Exploits", "generic": "Generic", "reconnaissance": "Reconnaissance",
    "shellcode": "Shellcode", "worms": "Worms",
}

CIC = DatasetAdapter(
    "cic_ids2017", "CIC-IDS2017", CIC_LABELS,
    notes="DoS sub-types (Hulk, GoldenEye, slowloris, Slowhttptest) share the standard category DoS; the raw "
          "label is retained. Web-attack 'Brute Force' maps to WebAttack, not BruteForce (different layer/tooling).")
UNSW = DatasetAdapter(
    "unsw_nb15", "UNSW-NB15", UNSW_LABELS, benign_when_missing=True,
    notes="'Backdoors' (raw files) and 'Backdoor' (training-testing split) are the same category.")
GENERIC = DatasetAdapter(
    "generic", "Generic / unknown", {}, notes="No taxonomy known: original labels are used as categories. Benign "
    "names are matched case-insensitively against `benign_names`.")

ADAPTERS = {a.family: a for a in (CIC, UNSW, GENERIC)}
GENERIC_BENIGN_NAMES = {"benign", "normal", "0", "clean", "legitimate"}


def detect_family(columns: list[str]) -> DatasetAdapter:
    low = {c.strip().lower() for c in columns}
    if "attack_cat" in low and ("spkts" in low or "sbytes" in low):
        return UNSW
    if "label" in low and ("flow duration" in low or "total fwd packets" in low or "total fwd packet" in low):
        return CIC
    return GENERIC


def get_adapter(family: str) -> DatasetAdapter:
    if family not in ADAPTERS:
        raise KeyError(f"Unknown dataset family '{family}'. Known: {sorted(ADAPTERS)}")
    return ADAPTERS[family]


def standardize_generic(df: pd.DataFrame, label_col: str) -> LabelResult:
    raw = df[label_col].astype("string").str.strip()
    cat = raw.where(~raw.str.lower().isin(GENERIC_BENIGN_NAMES), BENIGN).astype(object)
    bad = cat.isna()
    binary = pd.Series(np.where(bad, np.nan, (cat != BENIGN).astype(float)), index=df.index)
    tbl = (pd.DataFrame({"raw": raw.fillna("<missing>"), "standard": cat.fillna("UNMAPPED")})
           .value_counts().reset_index(name="count").to_dict("records"))
    return LabelResult(cat, binary, {"<missing>": int(bad.sum())} if bad.any() else {}, tbl)


def attach_labels(df: pd.DataFrame, adapter: DatasetAdapter, label_col: str, binary_col: str | None,
                  on_unmapped: str = "error", copy: bool = True) -> tuple[pd.DataFrame, dict[str, int]]:
    """Add RAW/CAT/BIN columns. Original columns are untouched. Returns (frame, dropped_unmapped_counts).
    copy=False adds the columns to `df` itself (avoids duplicating a multi-GB frame; caller must own `df`)."""
    res = standardize_generic(df, label_col) if adapter.family == "generic" else adapter.standardize(df, label_col, binary_col)
    if res.unmapped and on_unmapped == "error":
        raise UnmappedLabelError(res.unmapped)
    out = df.copy() if copy else df
    out[RAW_COL] = df[label_col].astype("string").str.strip()
    out[CAT_COL] = res.category
    out[BIN_COL] = res.binary
    if res.unmapped:
        out = out[out[CAT_COL].notna()]
    out[BIN_COL] = out[BIN_COL].astype("int8")
    return out, res.unmapped


# ---- Cross-dataset family map (documented, deliberately approximate) ------------------------------------
CROSS_DATASET_FAMILIES = {
    BENIGN: {"cic_ids2017": [BENIGN], "unsw_nb15": [BENIGN], "equivalence": "exact",
             "rationale": "Both datasets label non-attack traffic."},
    "DoS_DDoS": {"cic_ids2017": ["DoS", "DDoS"], "unsw_nb15": ["DoS"], "equivalence": "approximate",
                 "rationale": "Availability attacks. UNSW 'DoS' mixes techniques and is not split from DDoS; the two "
                              "datasets use different tools/testbeds, so treat results as indicative."},
    "Reconnaissance": {"cic_ids2017": ["PortScan"], "unsw_nb15": ["Reconnaissance"], "equivalence": "approximate",
                       "rationale": "Probing/scanning. UNSW 'Reconnaissance' is broader than CIC 'PortScan'."},
}
_CIC_ONLY = ["BruteForce", "WebAttack", "Infiltration", "Botnet", "Heartbleed"]
_UNSW_ONLY = ["Fuzzers", "Analysis", "Backdoor", "Exploits", "Generic", "Shellcode", "Worms"]


def family_of(standard_category: str, dataset_family: str) -> str | None:
    """Cross-dataset family for a standard category, or None when the other dataset has no counterpart.
    None-family attacks still count as 'Malicious' in binary cross-dataset evaluation."""
    for fam, m in CROSS_DATASET_FAMILIES.items():
        if standard_category in m.get(dataset_family, []):
            return fam
    return None


def cross_dataset_summary() -> dict:
    return {"families": CROSS_DATASET_FAMILIES, "cic_only": _CIC_ONLY, "unsw_only": _UNSW_ONLY,
            "guidance": "Binary (Benign vs Malicious) cross-dataset evaluation may use every category. "
                        "Per-family evaluation is only defined for the shared families above."}


# ---- Label-column detection (Phase 1, unchanged behaviour) ----------------------------------------------
CATEGORY_CANDIDATES = ("attack_cat", "attack_category", "attack_type", "label", "class", "attack", "target")
BINARY_CANDIDATES = ("label", "is_attack", "binary_label")


def detect_label_columns(columns: list[str]) -> dict[str, str | None]:
    lower = {c.strip().lower(): c for c in columns}
    category = next((lower[c] for c in CATEGORY_CANDIDATES if c in lower), None)
    binary = next((lower[c] for c in BINARY_CANDIDATES if c in lower and lower[c] != category), None)
    return {"label_column": category, "binary_column": binary}

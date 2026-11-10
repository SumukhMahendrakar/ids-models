"""Documented common feature space for CIC-IDS2017 <-> UNSW-NB15 (spec section 3 'Critical requirement').

The two datasets are produced by different flow meters (CICFlowMeter vs Argus/Bro) with different feature
definitions and units. Columns are NEVER concatenated by position or name coincidence. Instead:
  * only features with a documented counterpart are used,
  * units are converted explicitly (CIC durations/IATs are microseconds, UNSW dur is seconds, sinpkt ms),
  * extra features are derived identically from the shared base features in both datasets,
  * everything else is listed in EXCLUDED with the reason.

Column aliases were compiled from the published schemas of the common releases. They are matched
case-insensitively after trimming; the compatibility endpoint reports anything that fails to resolve so a
mismatch on your actual files is visible rather than silent.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

EPS = 1e-6  # seconds; floor on duration when computing rates so zero-duration flows do not give inf


@dataclass(frozen=True)
class CommonFeature:
    name: str
    description: str
    equivalence: str                 # exact | unit_converted | near | derived
    cic: tuple[str, ...]
    unsw: tuple[str, ...]
    cic_scale: float = 1.0           # multiply raw CIC value to reach the common unit
    unsw_scale: float = 1.0


BASE: tuple[CommonFeature, ...] = (
    CommonFeature("duration_s", "Flow duration in seconds", "unit_converted",
                  ("flow duration",), ("dur",), cic_scale=1e-6),
    CommonFeature("fwd_pkts", "Packets source->destination", "exact",
                  ("total fwd packets", "total fwd packet", "tot fwd pkts"), ("spkts",)),
    CommonFeature("bwd_pkts", "Packets destination->source", "exact",
                  ("total backward packets", "total bwd packets", "total bwd packet", "tot bwd pkts"), ("dpkts",)),
    CommonFeature("fwd_bytes", "Bytes source->destination", "near",
                  ("total length of fwd packets", "total length of fwd packet", "totlen fwd pkts"), ("sbytes",)),
    CommonFeature("bwd_bytes", "Bytes destination->source", "near",
                  ("total length of bwd packets", "total length of bwd packet", "totlen bwd pkts"), ("dbytes",)),
    CommonFeature("fwd_pkt_len_mean", "Mean packet size source->destination (bytes)", "near",
                  ("fwd packet length mean", "fwd pkt len mean"), ("smean", "smeansz")),
    CommonFeature("bwd_pkt_len_mean", "Mean packet size destination->source (bytes)", "near",
                  ("bwd packet length mean", "bwd pkt len mean"), ("dmean", "dmeansz")),
    CommonFeature("fwd_iat_mean_ms", "Mean inter-arrival time source->destination (ms)", "unit_converted",
                  ("fwd iat mean",), ("sinpkt", "sintpkt"), cic_scale=1e-3),
    CommonFeature("bwd_iat_mean_ms", "Mean inter-arrival time destination->source (ms)", "unit_converted",
                  ("bwd iat mean",), ("dinpkt", "dintpkt"), cic_scale=1e-3),
)
DERIVED = {
    "pkts_per_s": ("(fwd_pkts + bwd_pkts) / max(duration_s, EPS)", ("fwd_pkts", "bwd_pkts", "duration_s")),
    "bytes_per_s": ("(fwd_bytes + bwd_bytes) / max(duration_s, EPS)", ("fwd_bytes", "bwd_bytes", "duration_s")),
    "fwd_bwd_pkt_ratio": ("fwd_pkts / (bwd_pkts + 1)", ("fwd_pkts", "bwd_pkts")),
    "fwd_bwd_byte_ratio": ("fwd_bytes / (bwd_bytes + 1)", ("fwd_bytes", "bwd_bytes")),
}
PROTO = {  # optional: present in some CIC releases (numeric IANA protocol) and in UNSW (string)
    "proto_tcp": {"cic": ("protocol",), "unsw": ("proto",), "values": {"6", "tcp"}},
    "proto_udp": {"cic": ("protocol",), "unsw": ("proto",), "values": {"17", "udp"}},
}
ALL_FEATURE_NAMES = [f.name for f in BASE] + list(DERIVED) + list(PROTO)

EXCLUDED = [
    {"features": "UNSW: sttl, dttl, sload, dload, sloss, dloss, sjit, djit, tcprtt, synack, ackdat, ct_* , state, service, ...",
     "reason": "UNSW-only measurements (Argus/Bro); no CICFlowMeter counterpart."},
    {"features": "CIC: TCP flag counts, packet-length min/max/std, active/idle times, bulk/subflow statistics, ...",
     "reason": "CIC-only measurements; no UNSW counterpart."},
    {"features": "Ports, IP addresses, timestamps, row ids, flow ids",
     "reason": "Identify the testbed topology/capture order rather than behaviour; including them lets models memorise infrastructure."},
    {"features": "UNSW swin/dwin vs CIC Init_Win_bytes_*",
     "reason": "Approximately related but measured differently; excluded from the default common set."},
    {"features": "UNSW rate vs CIC Flow Packets/s",
     "reason": "Definitions differ; pkts_per_s / bytes_per_s are re-derived identically from shared base features instead."},
]


def _resolve(cols: dict[str, str], aliases: tuple[str, ...]) -> str | None:
    return next((cols[a] for a in aliases if a in cols), None)


def _flag(series: pd.Series, values: set[str]) -> pd.Series:
    s = series.astype("string").str.strip().str.lower()
    s = s.str.replace(r"\.0$", "", regex=True)  # '6.0' -> '6'
    return s.isin(values).astype("int8")


def build_common_frame(df: pd.DataFrame, family: str) -> tuple[pd.DataFrame, dict]:
    """Return (frame of common features in float64, report). `family` is 'cic_ids2017' or 'unsw_nb15'."""
    if family not in ("cic_ids2017", "unsw_nb15"):
        raise ValueError("Common feature space is defined for cic_ids2017 and unsw_nb15 only")
    key = "cic" if family == "cic_ids2017" else "unsw"
    cols = {c.strip().lower(): c for c in df.columns}
    out: dict[str, pd.Series] = {}
    used, missing = {}, []

    for f in BASE:
        src = _resolve(cols, getattr(f, key))
        if src is None:
            missing.append(f.name)
            continue
        scale = f.cic_scale if key == "cic" else f.unsw_scale
        out[f.name] = pd.to_numeric(df[src], errors="coerce").astype("float64") * scale
        used[f.name] = src

    d = out  # alias for readability
    def have(*n): return all(x in d for x in n)
    if have("fwd_pkts", "bwd_pkts", "duration_s"):
        d["pkts_per_s"] = (d["fwd_pkts"] + d["bwd_pkts"]) / d["duration_s"].clip(lower=EPS)
    if have("fwd_bytes", "bwd_bytes", "duration_s"):
        d["bytes_per_s"] = (d["fwd_bytes"] + d["bwd_bytes"]) / d["duration_s"].clip(lower=EPS)
    if have("fwd_pkts", "bwd_pkts"):
        d["fwd_bwd_pkt_ratio"] = d["fwd_pkts"] / (d["bwd_pkts"] + 1)
    if have("fwd_bytes", "bwd_bytes"):
        d["fwd_bwd_byte_ratio"] = d["fwd_bytes"] / (d["bwd_bytes"] + 1)
    for name in DERIVED:
        (used.__setitem__(name, "derived") if name in d else missing.append(name))

    for name, spec in PROTO.items():
        src = _resolve(cols, spec[key])
        if src is None:
            missing.append(name)
        else:
            d[name] = _flag(df[src], spec["values"])
            used[name] = src

    frame = pd.DataFrame({k: d[k] for k in ALL_FEATURE_NAMES if k in d}, index=df.index)
    return frame, {"family": family, "used": used, "missing": missing}


def compatibility(cols_a: list[str], fam_a: str, cols_b: list[str], fam_b: str) -> dict:
    """Which common features can be built from both datasets (the usable cross-dataset subset)."""
    def avail(cols, fam):
        probe = pd.DataFrame({c: [1.0, 2.0] for c in cols})
        probe_cols = {c.strip().lower() for c in cols}
        _, rep = build_common_frame(probe, fam)
        return rep, probe_cols
    ra, _ = avail(cols_a, fam_a)
    rb, _ = avail(cols_b, fam_b)
    common = [f for f in ALL_FEATURE_NAMES if f in ra["used"] and f in rb["used"]]
    meta = {f.name: f for f in BASE}
    table = []
    for name in ALL_FEATURE_NAMES:
        base = meta.get(name)
        table.append({
            "feature": name,
            "description": base.description if base else ("derived from shared base features" if name in DERIVED else "protocol flag"),
            "equivalence": base.equivalence if base else ("derived" if name in DERIVED else "flag"),
            "source_a": ra["used"].get(name), "source_b": rb["used"].get(name),
            "in_common_subset": name in common,
        })
    return {"family_a": fam_a, "family_b": fam_b, "common_features": common, "table": table,
            "missing_a": ra["missing"], "missing_b": rb["missing"], "excluded": EXCLUDED,
            "warnings": ([] if common else ["No common features could be resolved - check column names."])
                        + (["Fewer than 5 common features available; cross-dataset results will be weak."] if 0 < len(common) < 5 else [])}

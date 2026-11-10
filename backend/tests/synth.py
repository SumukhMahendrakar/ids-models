"""SYNTHETIC, schema-faithful stand-ins for CIC-IDS2017 / UNSW-NB15 (column names/units follow the public
schemas). For software testing ONLY; never used for research results."""
import numpy as np
import pandas as pd

_CIC = {  # label: (log-duration-us mean, fwd pkts, bwd pkts, pkt size)
    "BENIGN": (11, 10, 8, 200), "DDoS": (8, 40, 1, 60), "PortScan": (5, 1, 1, 40),
    "Web Attack \ufffd Brute Force": (12, 15, 12, 500), "Bot": (10, 6, 5, 120),
}


def synthetic_cic(n=2000, seed=0, with_protocol=False, extra_rare=True) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    labs = list(_CIC)
    lab = r.choice(labs, n, p=[.6, .15, .12, .08, .05])
    rows = []
    for l in lab:
        mu, f, b, sz = _CIC[l]
        dur = float(np.exp(r.normal(mu, 1)))
        fp, bp = 1 + r.poisson(f), r.poisson(b)
        rows.append((dur, fp, bp, fp * sz * r.uniform(.5, 1.5), bp * sz * r.uniform(.5, 1.5),
                     sz * r.uniform(.5, 1.5), sz * r.uniform(.5, 1.5), dur / (fp + 1), dur / (bp + 1)))
    a = np.array(rows)
    df = pd.DataFrame({
        " Destination Port": r.integers(1, 65535, n), " Flow Duration": a[:, 0].round(),
        " Total Fwd Packets": a[:, 1], " Total Backward Packets": a[:, 2],
        "Total Length of Fwd Packets": a[:, 3].round(), " Total Length of Bwd Packets": a[:, 4].round(),
        " Fwd Packet Length Mean": a[:, 5], " Bwd Packet Length Mean": a[:, 6],
        " Fwd IAT Mean": a[:, 7], " Bwd IAT Mean": a[:, 8], " Init_Win_bytes_forward": r.choice([-1, 256, 8192], n),
        " Constant Flag": 0, " Label": lab,
    })
    df[" Flow Bytes/s"] = (df["Total Length of Fwd Packets"] + df[" Total Length of Bwd Packets"]) / (df[" Flow Duration"] / 1e6)
    df[" Flow Packets/s"] = (df[" Total Fwd Packets"] + df[" Total Backward Packets"]) / (df[" Flow Duration"] / 1e6)
    df.loc[3, " Flow Duration"] = 0
    df.loc[3, " Flow Bytes/s"] = np.inf
    if with_protocol:
        df[" Protocol"] = r.choice([6, 17], n)
    if extra_rare:
        df.loc[df.index[-3:], " Label"] = "Heartbleed"
    cols = [c for c in df.columns if c != " Label"] + [" Label"]
    return df[cols]


_UNSW = {"Normal": (0.5, 10, 8, 200), "Exploits": (0.2, 20, 6, 300), "DoS": (0.05, 30, 1, 60),
         "Reconnaissance": (0.01, 2, 1, 50), "Worms": (1.0, 12, 10, 400)}


def synthetic_unsw(n=2000, seed=1, blank_normal=False) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    lab = r.choice(list(_UNSW), n, p=[.55, .2, .12, .1, .03])
    rows = []
    for l in lab:
        d, f, b, sz = _UNSW[l]
        dur = float(r.exponential(d))
        sp, dp = 1 + r.poisson(f), r.poisson(b)
        rows.append((dur, sp, dp, sp * sz * r.uniform(.5, 1.5), dp * sz * r.uniform(.5, 1.5), sz * r.uniform(.5, 1.5),
                     sz * r.uniform(.5, 1.5), dur * 1000 / (sp + 1), dur * 1000 / (dp + 1)))
    a = np.array(rows)
    df = pd.DataFrame({
        "id": np.arange(1, n + 1), "dur": a[:, 0], "proto": r.choice(["tcp", "udp", "icmp"], n, p=[.6, .3, .1]),
        "service": r.choice(["-", "http", "dns"], n), "state": r.choice(["FIN", "INT", "CON"], n),
        "spkts": a[:, 1], "dpkts": a[:, 2], "sbytes": a[:, 3].round(), "dbytes": a[:, 4].round(),
        "sinpkt": a[:, 7], "dinpkt": a[:, 8], "smean": a[:, 5], "dmean": a[:, 6], "sttl": r.choice([31, 62, 254], n),
        "attack_cat": lab, "label": (lab != "Normal").astype(int),
    })
    if blank_normal:
        df.loc[df["attack_cat"] == "Normal", "attack_cat"] = np.nan
    return df

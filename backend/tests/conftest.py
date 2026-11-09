import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


@pytest.fixture()
def client(tmp_path):
    app = create_app(Settings(data_dir=tmp_path, database_url=None))
    with TestClient(app) as c:
        c.tmp_path = tmp_path
        yield c


def synthetic_cic_like(n=300, seed=0) -> pd.DataFrame:
    """SYNTHETIC data for software tests only (never used for research results)."""
    r = np.random.default_rng(seed)
    df = pd.DataFrame({
        " Flow Duration": r.integers(0, 10_000, n),          # leading space, like real CIC-IDS2017 headers
        " Flow Bytes/s": r.random(n) * 100,
        " Const": 7,
        " Protocol": r.choice(["tcp", "udp"], n),
        " Label": r.choice(["BENIGN", "DDoS", "PortScan"], n, p=[.7, .2, .1]),
    })
    df.loc[0, " Flow Bytes/s"] = np.inf
    df.loc[1, " Flow Bytes/s"] = np.nan
    df.loc[2, " Flow Duration"] = -1
    df = pd.concat([df, df.iloc[[5, 6]]], ignore_index=True)  # 2 exact duplicates
    return df


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()


@pytest.fixture()
def upload(client):
    def _up(df=None, filename="cic_sample.csv", **form):
        df = synthetic_cic_like() if df is None else df
        return client.post("/api/datasets", files={"file": (filename, io.BytesIO(csv_bytes(df)), "text/csv")}, data=form)
    return _up

"""Rebuild every result of the project from the raw datasets, through a running platform.

    1. start the platform:       run.bat   (or ./run.sh)
    2. in a second terminal:     python backend/scripts/reproduce.py [--raw datasets/raw] [--only 1,3]

Alternatively, with the server stopped, use the backend environment to run a subset and wait for completion:
    python backend/scripts/reproduce.py --local --only 1,2 --models xgboost,lightgbm --seeds 1,2,3,4,5

It registers the two datasets (byte-identical to the originals: the SHA-256 is checked) and queues the batches in
docs/experiments/ in order. The batches then run one after another in the platform; follow them in Research lab ->
Training monitor. Missing CSVs are restored by hash. Available registered datasets are reused, so the script is safe to run twice (but it queues the
batches again each time).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]            # repository root

DATASETS = {
    "unsw": {"name": "UNSW-NB15 training set", "source": "UNSW Canberra (official training partition)",
             "files": ["UNSW_NB15_training-set.csv", "UNSW_NB15_training-set(in).csv"],
             "sha256": "5e3eb6037dab1c7eabd79d3358ab89f76c11003979e21c6f1e1c2940aa269ae5"},
    "cic": {"name": "CIC-IDS2017 (all days)", "source": "UNB CIC-IDS2017 MachineLearningCVE, 8 day files joined",
            "description": "All 8 capture days (Mon-Fri) concatenated in file-name order; original bytes kept",
            "folder": "MachineLearningCVE", "out": "CIC-IDS2017_all_days.csv",
            "sha256": "3e037b9cc80fc651c79e4761476bdbb6faf0e8842d863ddb328a23cbeea7f90e"},
}
ENDPOINT = {"closed_set": "/api/experiments", "loaco": "/api/zeroday/loaco", "cross_dataset": "/api/zeroday/cross"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def join_cic(folder: Path, out: Path) -> Path:
    """The 8 day files in file-name order; the header line is kept from the first file only."""
    files = sorted(folder.glob("*.csv"), key=lambda p: p.name)
    if len(files) != 8:
        sys.exit(f"Expected the 8 CIC-IDS2017 day files in {folder}, found {len(files)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as w:
        for i, p in enumerate(files):
            with open(p, "rb") as f:
                header = f.readline()
                if i == 0:
                    w.write(header)
                while chunk := f.read(1 << 24):
                    w.write(chunk)
    return out


def source_file(key: str, raw: Path) -> Path:
    spec = DATASETS[key]
    if key == "cic":
        out = ROOT / "cache" / spec["out"]
        if not out.exists():
            print(f"  joining the 8 CIC-IDS2017 day files -> {out}")
            join_cic(raw / spec["folder"], out)
        return out
    for name in spec["files"]:
        if (raw / name).exists():
            return raw / name
    sys.exit(f"UNSW-NB15 training set not found in {raw} (looked for {', '.join(spec['files'])})")


def ensure_dataset(c: httpx.Client, key: str, raw: Path) -> int:
    spec = DATASETS[key]
    for d in c.get("/api/datasets").json():
        if d["sha256"] == spec["sha256"] and d.get("file_available", True):
            print(f"  {spec['name']}: already registered (id {d['id']})")
            return d["id"]
    path = source_file(key, raw)
    print(f"  checking {path.name} ...")
    if sha256(path) != spec["sha256"]:
        sys.exit(f"{path} is not the file the results were made from (SHA-256 differs); see datasets/manifest_raw.json")
    print(f"  uploading {spec['name']} ({path.stat().st_size / 1e6:.0f} MB) ...")
    with open(path, "rb") as f:
        r = c.post("/api/datasets", files={"file": (path.name if key == "unsw" else spec["out"], f, "text/csv")},
                   data={k: spec.get(k, "") for k in ("name", "source", "description")}, timeout=None)
    r.raise_for_status()
    return r.json()["id"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    ap.add_argument("--raw", type=Path, default=ROOT / "datasets" / "raw", help="folder with the raw CSVs")
    ap.add_argument("--only", help="comma-separated batch numbers from docs/experiments, e.g. 1,3")
    ap.add_argument("--seeds", help="comma-separated seeds to queue instead of each batch's own (Phase 7 repeats), e.g. 1,2,3,4")
    ap.add_argument("--models", help="comma-separated subset of the models in each selected batch")
    ap.add_argument("--local", action="store_true", help="run in this process and wait for completion (stop the server first)")
    a = ap.parse_args()

    batches = sorted((ROOT / "docs" / "experiments").glob("*.json"))
    if a.only:
        keep = {s.strip() for s in a.only.split(",")}
        batches = [b for b in batches if b.name.split("_", 1)[0] in keep]
    if not batches:
        sys.exit("No batches selected")
    models = list(dict.fromkeys(k.strip() for k in a.models.split(","))) if a.models is not None else None
    if models:
        for b in batches:
            bad = set(models) - set(json.loads(b.read_text())["models"])
            if bad:
                sys.exit(f"{b.name}: models absent from this batch: {sorted(bad)}")
    if a.local:
        sys.path.insert(0, str(ROOT / "backend"))
        from fastapi.testclient import TestClient
        from app.main import create_app
        client = TestClient(create_app())
    else:
        client = httpx.Client(base_url=a.api, timeout=120)
    with client as c:
        try:
            c.get("/api/health").raise_for_status()
        except httpx.HTTPError:
            sys.exit(f"The platform is not running at {a.api}: start it with run.bat / ./run.sh first")
        if c.get("/api/health").json().get("read_only"):
            sys.exit("This server is read-only; start a normal one")
        print("Datasets")
        needed = {json.loads(b.read_text())[k] for b in batches for k in ("dataset", "test_dataset") if k in json.loads(b.read_text())}
        ids = {k: ensure_dataset(c, k, a.raw) for k in ("unsw", "cic") if k in needed}
        print("Batches")
        seeds = list(dict.fromkeys(int(s) for s in a.seeds.split(","))) if a.seeds else [None]
        for seed in seeds:
            for b in batches:
                spec = json.loads(b.read_text())
                if models:
                    spec["models"] = models
                kind = spec.pop("kind")
                spec["dataset_id"] = ids[spec.pop("dataset")]
                if "test_dataset" in spec:
                    spec["test_dataset_id"] = ids[spec.pop("test_dataset")]
                if seed is not None:
                    spec["preprocessing"]["seed"] = seed
                    spec["name"] = f"{spec['name']} (seed {seed})"
                r = c.post(ENDPOINT[kind], json=spec)
                if r.status_code >= 400:
                    sys.exit(f"{b.name}: {r.status_code} {r.text}")
                body = r.json()
                n = len(body["experiments"] if isinstance(body, dict) else body)
                print(f"  {b.name}" + (f" seed {seed}" if seed is not None else "") + f": {n} runs queued")
                if a.local:
                    pending = {row["id"] for row in (body["experiments"] if isinstance(body, dict) else body)}
                    errors = []
                    while pending:
                        time.sleep(2)
                        for eid in list(pending):
                            run = c.app.state.store.experiment(eid)
                            if run.status in ("running", "queued"):
                                continue
                            pending.remove(eid)
                            print(f"    {run.model_name}: {run.status} ({eid})", flush=True)
                            if run.status != "completed":
                                errors.append(run.error or run.status)
                    if errors:
                        sys.exit(str(errors))
    print("Results are in results/." if a.local else "Follow progress in Research lab > Training monitor.")


if __name__ == "__main__":
    main()

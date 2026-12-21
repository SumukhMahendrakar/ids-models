"""One-off: make the preprocessing path stored inside saved models relative to the project folder.

Models trained before this fix kept an absolute path (e.g. W:\\...\\results\\pipelines\\ds1_x.joblib) in their
'preprocessing_artifact' field. The field is informational only; this rewrites it in place and changes nothing else.

    python backend/scripts/portable_artifacts.py [--apply]     # dry run by default
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402

from app.core.config import Settings  # noqa: E402
from app.experiments.common import portable_path  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    s = Settings()
    changed = 0
    for f in sorted(s.models_dir.iterdir()):
        if f.suffix == ".pt":
            import torch
            art = torch.load(f, map_location="cpu", weights_only=False)
        elif f.suffix == ".joblib":
            art = joblib.load(f)
        else:
            continue
        old = art.get("preprocessing_artifact") if isinstance(art, dict) else None
        if not old or not (Path(old).is_absolute() or "\\" in old):
            continue
        art["preprocessing_artifact"] = portable_path(old, s)
        changed += 1
        if a.apply:
            tmp = f.with_name(f.name + ".tmp")
            if f.suffix == ".pt":
                torch.save(art, tmp)
            else:
                joblib.dump(art, tmp, compress=3)
            os.replace(tmp, f)
    print(f"{changed} model files {'rewritten' if a.apply else 'would be rewritten (dry run; pass --apply)'}")


if __name__ == "__main__":
    main()

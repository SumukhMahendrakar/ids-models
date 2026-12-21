"""Build descriptive native TreeSHAP explanations from committed test samples and trusted tree artifacts."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core.config import Settings
from app.core.store import Store
from app.data.preprocessing import PreprocessingConfig
from app.services.benchmark import MODELS
from app.services.demo import baselines


def contributions(model, key, X):
    if key == "xgboost":
        from xgboost import DMatrix
        booster, data = model.get_booster(), DMatrix(X)
        phi = booster.predict(data, pred_contribs=True)
        margin = booster.predict(data, output_margin=True)
    else:
        booster = model.booster_
        phi = booster.predict(X, pred_contrib=True)
        margin = booster.predict(X, raw_score=True)
    np.testing.assert_allclose(phi.sum(axis=1), margin, atol=1e-4, rtol=1e-4)
    return phi[:, :-1], phi[:, -1], margin


def explain(store, dataset, e):
    key = "ds{}_{}".format(dataset.id, PreprocessingConfig(**e.config["preprocessing"]).config_hash())
    pipe = joblib.load(store.settings.pipelines_dir / (key + ".joblib"))["pipeline"]
    names = list(pipe.feature_names_out_)
    model = joblib.load(e.artifact_path)["model"]
    with np.load(store.root / "demo" / (key + ".npz"), allow_pickle=False) as z:
        X, cat, indices = z["X"], z["cat"], z["test_index"]
    phi, bias, margin = contributions(model, e.model_name, X)
    if phi.shape != (len(X), len(names)):
        raise ValueError("Feature names and contributions differ")

    def group(mask):
        return {"n": int(mask.sum()), "mean_absolute": np.abs(phi[mask]).mean(axis=0).tolist()}

    categories = {}
    for category in np.unique(cat):
        mask = cat == category
        i = np.flatnonzero(mask)[0]  # deterministic example, independent of prediction or label correctness
        categories[str(category)] = {**group(mask), "example": {
            "test_index": int(indices[i]), "base": float(bias[i]), "margin": float(margin[i]),
            "contributions": phi[i].tolist()}}
    return {"dataset": dataset.name, "id": e.id, "model": e.model_name, "seed": e.seed, "features": names,
            "global": group(np.ones(len(X), dtype=bool)), "categories": categories}


def main():
    store = Store(Settings(read_only=True))
    results = []
    for ds, base in sorted(baselines(store).items()):
        for e in base:
            if e.model_name in MODELS:
                print(ds, e.model_name, e.id, flush=True)
                results.append(explain(store, store.dataset(ds), e))
    if not results:
        sys.exit("No baseline trees")
    (store.root / "tree_shap.json").write_text(json.dumps(results, indent=1, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

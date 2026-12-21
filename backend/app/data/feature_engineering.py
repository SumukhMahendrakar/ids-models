"""Exploratory feature analysis for the Dataset Explorer.

IMPORTANT: this is DESCRIPTIVE analysis of a dataset sample. Its outputs (correlations, mutual information,
variances) are never used to choose features for an experiment; experiment-time selection is fitted inside
`PreprocessingPipeline` on the training partition only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer


def analyze_features(X: pd.DataFrame, y_binary: np.ndarray, seed: int = 42, top: int = 20,
                     corr_threshold: float = 0.95) -> dict:
    X = X.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)
    X = X.loc[:, X.nunique(dropna=True) > 1]
    if X.shape[1] < 2:
        return {"n_rows": int(len(X)), "n_features": int(X.shape[1]), "note": "Fewer than 2 non-constant numeric features."}
    Z = SimpleImputer(strategy="median").fit_transform(X.to_numpy(dtype="float64", na_value=np.nan))
    names = list(X.columns)

    mm = (Z - Z.min(0)) / np.where(np.ptp(Z, 0) > 0, np.ptp(Z, 0), 1)
    var = mm.var(0)
    var_rank = [{"feature": names[i], "variance": float(var[i])} for i in np.argsort(var)[::-1][:top]]

    mi = mutual_info_classif(Z, y_binary, random_state=seed, n_neighbors=3) if len(np.unique(y_binary)) > 1 else np.zeros(len(names))
    mi_rank = [{"feature": names[i], "mi": float(mi[i])} for i in np.argsort(mi)[::-1][:top]]

    corr = np.nan_to_num(np.corrcoef(Z, rowvar=False))
    iu = np.triu_indices(len(names), 1)
    order = np.argsort(-np.abs(corr[iu]))
    pairs = [{"a": names[iu[0][o]], "b": names[iu[1][o]], "r": float(corr[iu][o])}
             for o in order[:50] if abs(corr[iu][o]) >= corr_threshold]
    hi = np.argsort(var)[::-1][:min(top, len(names))]
    heat = {"features": [names[i] for i in hi], "matrix": np.round(corr[np.ix_(hi, hi)], 3).tolist()}

    pca = PCA(n_components=min(10, len(names)), random_state=seed).fit((Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1))
    return {"n_rows": int(len(X)), "n_features": len(names), "variance_ranking": var_rank, "mutual_information": mi_rank,
            "high_correlation_pairs": pairs, "n_pairs_above_threshold": len(pairs), "correlation_threshold": corr_threshold,
            "correlation_heatmap": heat, "pca_explained_variance": [float(v) for v in pca.explained_variance_ratio_],
            "scope_note": "Exploratory statistics on a sample of the whole dataset. They are not used to select experiment features."}

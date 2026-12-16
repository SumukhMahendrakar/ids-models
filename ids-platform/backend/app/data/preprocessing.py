"""Leakage-safe preprocessing engine.

Everything that LEARNS from data (constant-feature detection, imputation, scaling, encoding, feature
selection, PCA, resampling) is fitted on the TRAINING partition only and merely applied to validation/test.
Stateless row-level cleaning (inf -> NaN, physically-invalid negatives -> NaN, exact-duplicate removal) runs
before splitting; it uses no statistics, and removing duplicates beforehand *prevents* identical rows from
landing in both train and test.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from pydantic import BaseModel, Field, model_validator
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from app.data.common_features import build_common_frame
from app.data.dataset_mapping import BIN_COL, CAT_COL, RAW_COL, DatasetAdapter, attach_labels, detect_label_columns

# Columns that identify capture order / topology rather than behaviour. Excluded by default (documented).
ID_LIKE = {"id", "flow id", "source ip", "destination ip", "src ip", "dst ip", "srcip", "dstip",
           "timestamp", "stime", "ltime", "unnamed: 0"}
PORT_LIKE = {"source port", "destination port", "src port", "dst port", "sport", "dsport"}
# Physically non-negative quantities: a negative value is a measurement error, not a signal.
NONNEG_PATTERNS = [r"duration", r"^dur$", r"packets", r"pkts", r"bytes", r"iat", r"inpkt", r"length", r"mean$", r"^sbytes$", r"^dbytes$"]
NONNEG_EXCLUDE = [r"init[_ ]win", r"min[_ ]seg"]  # legitimate -1 sentinels in CICFlowMeter


class PreprocessingConfig(BaseModel):
    task: Literal["binary", "multiclass"] = "binary"
    feature_space: Literal["native", "common"] = "native"
    common_feature_subset: list[str] | None = None
    scaler: Literal["standard", "minmax", "robust", "none"] = "standard"
    log_transform: bool = False
    impute_strategy: Literal["median", "mean"] = "median"
    near_constant_threshold: float = Field(1.0, gt=0.5, le=1.0)  # 1.0 = drop only exactly-constant features
    selection: Literal["none", "variance", "correlation", "mutual_info", "rfe", "pca"] = "none"
    n_features: int | None = Field(None, ge=1)       # k for variance/mutual_info/rfe; n_components for pca
    variance_threshold: float = Field(0.0, ge=0.0)
    correlation_threshold: float = Field(0.95, gt=0.0, le=1.0)
    rfe_estimator: Literal["random_forest", "logistic_regression"] = "random_forest"
    imbalance: Literal["none", "class_weight", "random_over", "smote", "random_under"] = "class_weight"
    max_resampled_rows: int = Field(2_000_000, ge=1000)
    test_size: float = Field(0.2, gt=0.0, lt=0.5)
    val_size: float = Field(0.1, gt=0.0, lt=0.5)
    seed: int = 42
    max_rows: int | None = Field(None, ge=1000)
    dedupe: bool = True
    exclude_columns: list[str] = Field(default_factory=list)
    exclude_ports: bool = True
    on_unmapped: Literal["error", "drop"] = "error"
    # Leave-one-attack-class-out (Phase 5): EVERY row of these standard categories is removed from train and validation
    # (so nothing fitted, tuned, early-stopped or calibrated ever sees them) and placed in the test split.
    withheld_categories: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self):
        if self.test_size + self.val_size >= 0.8:
            raise ValueError("test_size + val_size must leave at least 20% for training")
        if any(c.strip().lower() in ("benign", "normal") for c in self.withheld_categories):
            raise ValueError("Benign traffic cannot be withheld; only attack categories can")
        self.withheld_categories = sorted(dict.fromkeys(self.withheld_categories))
        return self

    def config_hash(self) -> str:
        d = self.model_dump()
        if not d["withheld_categories"]:
            d.pop("withheld_categories")      # keeps hashes (and prepared-data caches) of earlier phases valid
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]


# ------------------------------------------------------------------ stateless cleaning
def feature_columns(df: pd.DataFrame, cfg: PreprocessingConfig, label_col: str, binary_col: str | None) -> list[str]:
    skip = {label_col, binary_col, RAW_COL, CAT_COL, BIN_COL} | set(cfg.exclude_columns)
    skip_l = ID_LIKE | (PORT_LIKE if cfg.exclude_ports else set()) | {c.strip().lower() for c in cfg.exclude_columns}
    return [c for c in df.columns if c not in skip and c.strip().lower() not in skip_l]


def clean_frame(df: pd.DataFrame, feats: list[str], cfg: PreprocessingConfig, copy: bool = True) -> tuple[pd.DataFrame, dict]:
    """Stateless cleaning. Returns (clean frame, stats). Never learns anything from the data.
    Works column-by-column so peak extra memory is one column, not a second copy of the frame (matters at ~2M rows)."""
    stats: dict = {"rows_in": int(len(df))}
    if copy:
        df = df.copy()
    num = [c for c in feats if pd.api.types.is_numeric_dtype(df[c])]
    inf_total = 0
    for c in num:
        col = df[c].to_numpy()
        if col.dtype.kind == "f":
            m = np.isinf(col)
            k = int(m.sum())
            if k:
                inf_total += k
                df.loc[m, c] = np.nan
    stats["inf_replaced"] = inf_total

    neg_total, neg_by_col = 0, {}
    for c in num:
        name = c.strip().lower()
        if any(re.search(p, name) for p in NONNEG_PATTERNS) and not any(re.search(p, name) for p in NONNEG_EXCLUDE):
            m = df[c] < 0
            k = int(m.sum())
            if k:
                df.loc[m, c] = np.nan
                neg_by_col[c] = k
                neg_total += k
    stats["negative_invalid_replaced"] = neg_total
    stats["negative_invalid_by_column"] = neg_by_col

    # duplicates: identical features AND label. Conflicts (identical features, different label) are reported, kept.
    key = pd.util.hash_pandas_object(df[feats], index=False).to_numpy()
    lab = pd.factorize(df[CAT_COL])[0]
    conflicts = int((pd.DataFrame({"h": key, "c": lab}).groupby("h")["c"].nunique() > 1).sum())
    stats["conflicting_feature_vectors"] = conflicts
    if cfg.dedupe:
        full = pd.util.hash_pandas_object(pd.DataFrame({"h": key, "c": lab}), index=False)
        keep = ~full.duplicated().to_numpy()
        stats["duplicates_removed"] = int((~keep).sum())
        df = df[keep]
    else:
        stats["duplicates_removed"] = 0
    stats["rows_out"] = int(len(df))
    return df, stats


# ------------------------------------------------------------------ class-aware sampling
def class_aware_sample(df: pd.DataFrame, class_col: str, max_rows: int, seed: int) -> pd.DataFrame:
    """Sample ~max_rows rows while (a) keeping every row of rare classes and (b) sampling the remaining classes at one
    common rate, so the natural benign:attack ratio among large classes is preserved (precision/accuracy depend on the
    class prior; equalising classes would silently change them). Exact per-class counts, deterministic for a seed."""
    n = len(df)
    if max_rows >= n:
        return df
    codes, uniques = pd.factorize(df[class_col].astype("string").fillna("<missing>"))
    counts = np.bincount(codes, minlength=len(uniques))
    rare_keep = int(min(5000, max(50, max_rows // 100)))
    rare = counts < rare_keep
    rare_total, big_total = int(counts[rare].sum()), int(counts[~rare].sum())
    rate = 0.0 if big_total == 0 else min(1.0, max(0.0, (max_rows - rare_total) / big_total))
    rng = np.random.default_rng(seed)
    keep = np.zeros(n, dtype=bool)
    for c in range(len(uniques)):
        pos = np.flatnonzero(codes == c)
        if rare[c] or rate >= 1.0:
            keep[pos] = True
        else:
            keep[rng.choice(pos, size=int(round(len(pos) * rate)), replace=False)] = True
    return df[keep]


# ------------------------------------------------------------------ splitting
def make_splits(strat: pd.Series, cfg: PreprocessingConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Reproducible stratified train/val/test row-position indices. Classes too rare to stratify are pooled
    for the *split only* (labels are untouched). Returns (train, val, test, warnings)."""
    warnings: list[str] = []
    y = strat.astype(str).to_numpy()
    counts = pd.Series(y).value_counts()
    key = np.where(pd.Series(y).map(counts).to_numpy() < 4, "__rare__", y)
    if (key == "__rare__").any():
        if (key == "__rare__").sum() < 4:
            warnings.append("Very rare classes (<4 rows total) prevent stratification; splitting without stratification.")
            key = None
        else:
            warnings.append("Classes with <4 rows were pooled for stratification only; they may be absent from some splits.")
    idx = np.arange(len(y))
    rest, test = train_test_split(idx, test_size=cfg.test_size, random_state=cfg.seed, stratify=None if key is None else key)
    rel_val = cfg.val_size / (1 - cfg.test_size)
    train, val = train_test_split(rest, test_size=rel_val, random_state=cfg.seed, stratify=None if key is None else key[rest])
    return np.sort(train), np.sort(val), np.sort(test), warnings


# ------------------------------------------------------------------ fitted pipeline
def _sub(n: int, cap: int, seed: int) -> np.ndarray:
    return np.arange(n) if n <= cap else np.sort(np.random.default_rng(seed).choice(n, cap, replace=False))


class PreprocessingPipeline:
    """fit() on TRAIN only; transform() anywhere. Holds all learned state for audit and serialisation."""

    def __init__(self, cfg: PreprocessingConfig):
        self.cfg = cfg
        self.fitted = False

    # -- encoding block
    def _encode(self, X: pd.DataFrame, fit: bool) -> np.ndarray:
        X = X.reindex(columns=self.columns_in_).replace([np.inf, -np.inf], np.nan)
        parts = []
        if self.num_cols_:
            Z = X[self.num_cols_].to_numpy(dtype="float64", na_value=np.nan)
            Z = self.imp_num_.fit_transform(Z) if fit else self.imp_num_.transform(Z)
            if self.cfg.log_transform:
                Z = np.sign(Z) * np.log1p(np.abs(Z))
            if self.scaler_ is not None:
                Z = self.scaler_.fit_transform(Z) if fit else self.scaler_.transform(Z)
            parts.append(Z)
        if self.cat_cols_:
            C = X[self.cat_cols_].astype(object).where(X[self.cat_cols_].notna(), np.nan).to_numpy()
            C = self.imp_cat_.fit_transform(C) if fit else self.imp_cat_.transform(C)
            parts.append(self.ohe_.fit_transform(C) if fit else self.ohe_.transform(C))
        return np.hstack(parts).astype("float32")

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "PreprocessingPipeline":
        cfg = self.cfg
        X = X.replace([np.inf, -np.inf], np.nan)
        n = len(X)
        samp = X.iloc[_sub(n, 500_000, cfg.seed)]
        self.constant_dropped_ = []
        for c in X.columns:
            vc = samp[c].value_counts(dropna=False, normalize=True)
            if len(vc) <= 1 or vc.iloc[0] >= cfg.near_constant_threshold:
                self.constant_dropped_.append(c)
        keep = [c for c in X.columns if c not in self.constant_dropped_]
        if not keep:
            raise ValueError("All features are constant on the training data")
        self.num_cols_ = [c for c in keep if pd.api.types.is_numeric_dtype(X[c])]
        self.cat_cols_ = [c for c in keep if c not in self.num_cols_]
        self.columns_in_ = self.num_cols_ + self.cat_cols_
        self.imp_num_ = SimpleImputer(strategy=cfg.impute_strategy)
        self.scaler_ = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler, "none": None}[cfg.scaler]
        self.scaler_ = self.scaler_() if self.scaler_ else None
        self.imp_cat_ = SimpleImputer(strategy="most_frequent")
        self.ohe_ = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.001, max_categories=20, sparse_output=False)
        Z = self._encode(X, fit=True)
        names = list(self.num_cols_) + (list(self.ohe_.get_feature_names_out(self.cat_cols_)) if self.cat_cols_ else [])
        self.encoded_names_ = names
        self._fit_selector(Z, np.asarray(y), names)
        self.n_train_rows_ = n
        self.fitted = True
        return self

    def _fit_selector(self, Z: np.ndarray, y: np.ndarray, names: list[str]) -> None:
        cfg, p = self.cfg, Z.shape[1]
        self.pca_ = None
        self.keep_idx_ = np.arange(p)
        self.selection_note_ = ""
        k = cfg.n_features
        rows = _sub(len(Z), {"mutual_info": 50_000, "rfe": 30_000, "correlation": 100_000, "pca": 200_000}.get(cfg.selection, 200_000), cfg.seed)
        Zs, ys = Z[rows], y[rows]
        if cfg.selection == "variance":
            span = np.ptp(Z, axis=0)
            var = np.where(span > 0, ((Z - Z.min(0)) / np.where(span > 0, span, 1)).var(0), 0.0)  # variance of min-max scaled copy
            idx = np.flatnonzero(var > cfg.variance_threshold)
            if k:
                idx = idx[np.argsort(var[idx])[::-1][:k]]
            self.keep_idx_ = np.sort(idx)
        elif cfg.selection == "correlation":
            corr = np.nan_to_num(np.corrcoef(Zs, rowvar=False))
            kept: list[int] = []
            for j in range(p):
                if all(abs(corr[j, i]) <= cfg.correlation_threshold for i in kept):
                    kept.append(j)
            self.keep_idx_ = np.array(kept)
        elif cfg.selection == "mutual_info":
            kk = min(k or max(1, p // 2), p)
            mi = mutual_info_classif(Zs, ys, random_state=cfg.seed, n_neighbors=3)
            self.keep_idx_ = np.sort(np.argsort(mi)[::-1][:kk])
            self.mi_scores_ = mi
        elif cfg.selection == "rfe":
            kk = min(k or max(1, p // 2), p)
            est = (RandomForestClassifier(n_estimators=50, max_depth=12, n_jobs=-1, random_state=cfg.seed)
                   if cfg.rfe_estimator == "random_forest" else LogisticRegression(max_iter=300))
            rfe = RFE(est, n_features_to_select=kk, step=max(1, int(0.1 * p))).fit(Zs, ys)
            self.keep_idx_ = np.flatnonzero(rfe.support_)
        elif cfg.selection == "pca":
            self.pca_ = PCA(n_components=min(k, p) if k else 0.95, random_state=cfg.seed).fit(Zs)
            self.selection_note_ = f"PCA kept {self.pca_.n_components_} components explaining {self.pca_.explained_variance_ratio_.sum():.1%} of training variance"
        self.feature_names_out_ = ([f"pc_{i + 1}" for i in range(self.pca_.n_components_)] if self.pca_
                                   else [names[i] for i in self.keep_idx_])

    def transform(self, X: pd.DataFrame, batch_rows: int = 250_000) -> np.ndarray:
        """Apply the fitted pipeline. Processed in row batches so ~2M-row frames never need a full float64 copy."""
        if not self.fitted:
            raise RuntimeError("Pipeline is not fitted")
        outs = []
        for i in range(0, max(len(X), 1), batch_rows):
            Z = self._encode(X.iloc[i:i + batch_rows], fit=False)
            outs.append(self.pca_.transform(Z).astype("float32") if self.pca_ else Z[:, self.keep_idx_])
        return np.vstack(outs)

    def summary(self) -> dict:
        return {"fit_rows": int(self.n_train_rows_), "constant_dropped": self.constant_dropped_,
                "n_numeric": len(self.num_cols_), "n_categorical": len(self.cat_cols_),
                "n_encoded": len(self.encoded_names_), "n_selected": len(self.feature_names_out_),
                "selected_features": self.feature_names_out_[:200], "selection_note": self.selection_note_}


# ------------------------------------------------------------------ imbalance (training data only)
def apply_imbalance(X: np.ndarray, y: np.ndarray, cfg: PreprocessingConfig) -> tuple[np.ndarray, np.ndarray, dict | None, dict]:
    info: dict = {"strategy": cfg.imbalance, "rows_before": int(len(y)), "warnings": []}
    cw = None
    if cfg.imbalance == "class_weight":
        cls = np.unique(y)
        cw = {int(c): float(w) for c, w in zip(cls, compute_class_weight("balanced", classes=cls, y=y))}
    elif cfg.imbalance != "none":
        counts = np.bincount(y)
        counts = counts[counts > 0]
        if cfg.imbalance in ("random_over", "smote"):
            projected = int(counts.max()) * len(counts)
            if projected > cfg.max_resampled_rows:
                raise ValueError(f"Oversampling would create ~{projected:,} rows (limit {cfg.max_resampled_rows:,}). "
                                 "Lower max_rows, raise max_resampled_rows, or use random_under.")
        if cfg.imbalance == "random_over":
            sampler = RandomOverSampler(random_state=cfg.seed)
        elif cfg.imbalance == "random_under":
            sampler = RandomUnderSampler(random_state=cfg.seed)
        else:
            if counts.min() < 2:
                info["warnings"].append("SMOTE needs >=2 samples in every class; fell back to random oversampling.")
                sampler = RandomOverSampler(random_state=cfg.seed)
                info["strategy"] = "random_over (SMOTE fallback)"
            else:
                sampler = SMOTE(random_state=cfg.seed, k_neighbors=int(min(5, counts.min() - 1)))
        X, y = sampler.fit_resample(X, y)
    info["rows_after"] = int(len(y))
    info["class_counts_after"] = {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}
    return X, y, cw, info


# ------------------------------------------------------------------ orchestration
@dataclass
class PreparedData:
    X_train: np.ndarray; y_train: np.ndarray
    X_val: np.ndarray; y_val: np.ndarray
    X_test: np.ndarray; y_test: np.ndarray
    cat_val: np.ndarray; cat_test: np.ndarray            # standard category per row (for per-attack analysis)
    classes: list[str]
    pipeline: PreprocessingPipeline
    class_weight: dict | None
    split_indices: dict
    report: dict = field(default_factory=dict)


def prepare_experiment(df: pd.DataFrame, adapter: DatasetAdapter, cfg: PreprocessingConfig,
                       label_col: str | None = None, binary_col: str | None = None,
                       progress=None) -> PreparedData:
    """`progress(stage, fraction)` is called at each step (used by the job runner). NOTE: consumes `df` (adds label
    columns in place and may free it) to avoid holding several copies of a multi-GB frame."""
    tick = progress or (lambda *_: None)
    tick("labels", 0.02)
    det = detect_label_columns(list(df.columns))
    label_col, binary_col = label_col or det["label_column"], binary_col or det["binary_column"]
    if not label_col:
        raise ValueError("No label column found")
    df, unmapped_dropped = attach_labels(df, adapter, label_col, binary_col, cfg.on_unmapped, copy=False)
    feats = feature_columns(df, cfg, label_col, binary_col)
    if cfg.feature_space == "common":
        cf, common_rep = build_common_frame(df, adapter.family)
        if cfg.common_feature_subset:
            cf = cf[[c for c in cfg.common_feature_subset if c in cf.columns]]
        base = pd.concat([cf, df[[CAT_COL, BIN_COL, RAW_COL]]], axis=1)
        feats = list(cf.columns)
    else:
        common_rep, base = None, df[feats + [CAT_COL, BIN_COL, RAW_COL]]
    del df
    tick("cleaning", 0.10)
    base, cstats = clean_frame(base, feats, cfg, copy=False)
    for c in feats:  # halve memory AFTER exact-duplicate detection (done in float64 above)
        if base[c].dtype == "float64":
            base[c] = base[c].astype("float32")

    rows_sampled = None
    if cfg.max_rows and len(base) > cfg.max_rows:
        # class-aware sample: rare classes whole, other classes at one common rate (natural prior preserved)
        base = class_aware_sample(base, CAT_COL, cfg.max_rows, cfg.seed)
        rows_sampled = int(len(base))

    classes_all = sorted(base[CAT_COL].unique())
    if cfg.task == "binary":
        y_all, classes = base[BIN_COL].to_numpy(dtype=int), ["Benign", "Malicious"]
    else:
        lut = {c: i for i, c in enumerate(classes_all)}
        y_all, classes = base[CAT_COL].map(lut).to_numpy(dtype=int), classes_all
    tick("splitting", 0.30)
    tr, va, te, split_warn = make_splits(base[CAT_COL], cfg)
    loaco = None
    if cfg.withheld_categories:
        unknown = [c for c in cfg.withheld_categories if c not in set(classes_all)]
        if unknown:
            raise ValueError(f"Withheld categor{'y' if len(unknown) == 1 else 'ies'} {unknown} not present after cleaning. "
                             f"Available attack categories: {[c for c in classes_all if c != 'Benign']}")
        w = base[CAT_COL].isin(cfg.withheld_categories).to_numpy()
        n_tr, n_va = int(w[tr].sum()), int(w[va].sum())
        te = np.sort(np.concatenate([te, tr[w[tr]], va[w[va]]]))    # unseen rows go to test, whichever split they were in
        tr, va = tr[~w[tr]], va[~w[va]]
        if len(np.unique(y_all[tr])) < 2:
            raise ValueError("Withholding these categories leaves a single class in the training split")
        loaco = {"withheld": cfg.withheld_categories, "withheld_rows_total": int(w.sum()), "moved_from_train": n_tr,
                 "moved_from_val": n_va, "withheld_rows_in_test": int(w[te].sum()),
                 "rule": "every row of a withheld category is excluded from training and validation (never dropped at random)"}
    X_df = base[feats]
    tick("fitting preprocessing (train only)", 0.40)
    pipe = PreprocessingPipeline(cfg).fit(X_df.iloc[tr], y_all[tr])          # <-- TRAIN ONLY
    tick("transforming", 0.70)
    X_tr, X_va, X_te = pipe.transform(X_df.iloc[tr]), pipe.transform(X_df.iloc[va]), pipe.transform(X_df.iloc[te])
    y_tr, y_va, y_te = y_all[tr], y_all[va], y_all[te]
    counts = lambda idx: {str(k): int(v) for k, v in base[CAT_COL].iloc[idx].value_counts().items()}
    pre_counts = counts(tr)
    tick("imbalance handling (train only)", 0.90)
    X_tr, y_tr, cw, imb = apply_imbalance(X_tr, y_tr, cfg)                    # <-- TRAIN ONLY

    report = {
        "config_hash": cfg.config_hash(), "seed": cfg.seed, "task": cfg.task, "feature_space": cfg.feature_space,
        "cleaning": cstats, "unmapped_dropped": unmapped_dropped, "rows_sampled": rows_sampled,
        "split_sizes": {"train_before_resampling": int(len(tr)), "train_after_resampling": int(len(y_tr)),
                        "val": int(len(va)), "test": int(len(te))},
        "category_counts": {"train": pre_counts, "val": counts(va), "test": counts(te)},
        "classes": classes, "features_in": len(feats), "pipeline": pipe.summary(), "imbalance": imb,
        "common_feature_report": common_rep, "warnings": split_warn + imb["warnings"], "loaco": loaco,
        "leakage_audit": {"preprocessing_fit_rows": int(len(tr)), "fit_partition": "train",
                          "val_test_rows_seen_during_fit": 0, "resampling_partition": "train",
                          "test_used_for_selection_or_thresholds": False,
                          "withheld_rows_in_train_or_val": 0 if loaco else None},
    }
    return PreparedData(X_tr, y_tr, X_va, y_va, X_te, y_te, base[CAT_COL].iloc[va].to_numpy(),
                        base[CAT_COL].iloc[te].to_numpy(), classes, pipe, cw,
                        {"train": tr.tolist(), "val": va.tolist(), "test": te.tolist()}, report)

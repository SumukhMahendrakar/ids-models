"""The six required deep architectures (spec section 6): defaults, search spaces, notes. No torch import."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from app.models.deep_learning.config import DeepConfig


@dataclass(frozen=True)
class DeepSpec:
    key: str
    display: str
    defaults: dict
    notes: str
    unsupervised: bool = False
    train_cap: int | None = None        # default max training rows (None = full split; epochs already use rows_per_epoch)
    eval_cap: int | None = None
    tags: tuple[str, ...] = field(default_factory=tuple)
    proba: bool = True                  # supervised models give class probabilities; the autoencoder gives an error score


DEEP_SPECS: dict[str, DeepSpec] = {s.key: s for s in [
    DeepSpec("mlp", "Multilayer Perceptron", {"hidden_dims": [256, 128, 64], "epochs": 30},
             "Feed-forward network: Linear, batch-norm, ReLU and dropout blocks. Fast; the usual deep baseline for tabular flow features.", tags=("feed-forward",)),
    DeepSpec("cnn1d", "1D Convolutional Network", {"conv_channels": [32, 64], "kernel_size": 3, "pool_size": 2, "head_dims": [128], "epochs": 25, "feature_order": "mi_desc"},
             "Convolutions slide over the feature vector. Neighbouring positions are only meaningful if related features are adjacent, so features are laid out by training-set mutual-information rank.", tags=("convolutional",)),
    DeepSpec("lstm", "LSTM", {"rnn_hidden": 64, "seq_chunk": 8, "head_dims": [64], "epochs": 20, "rows_per_epoch": 150_000, "feature_order": "mi_desc"},
             "Features are treated as a sequence: ordered by training-set mutual-information rank (documented, leakage-safe) and grouped into steps of `seq_chunk` features. There is no real temporal order in flow features, so this tests whether sequence modelling of an artificial ordering helps.", tags=("recurrent",)),
    DeepSpec("gru", "GRU", {"rnn_hidden": 64, "seq_chunk": 8, "head_dims": [64], "epochs": 20, "rows_per_epoch": 150_000, "feature_order": "mi_desc"},
             "Same sequence layout as the LSTM with fewer gates: cheaper per step, usually similar accuracy.", tags=("recurrent",)),
    DeepSpec("cnn_lstm", "CNN-LSTM hybrid", {"conv_channels": [32, 64], "kernel_size": 3, "pool_size": 2, "rnn_hidden": 64, "head_dims": [64], "epochs": 20, "rows_per_epoch": 150_000, "feature_order": "mi_desc"},
             "Convolutions extract local feature patterns, an LSTM then reads the resulting sequence: tests whether combining local and sequential representations improves detection.", tags=("convolutional", "recurrent")),
    DeepSpec("autoencoder", "Autoencoder (benign-only anomaly detector)", {"ae_hidden": [64, 32], "latent_dim": 16, "epochs": 40, "dropout": 0.0, "threshold_percentile": 99.0},
             "Trained ONLY on benign training rows to reconstruct them. The anomaly score is reconstruction error; the threshold is the chosen percentile of benign validation error. Binary task only. Reused by the unseen-attack experiments in Phase 5.",
             unsupervised=True, proba=False, tags=("unsupervised", "anomaly")),
]}


def get_deep_spec(key: str) -> DeepSpec:
    if key not in DEEP_SPECS:
        raise KeyError(f"Unknown deep model '{key}'. Available: {sorted(DEEP_SPECS)}")
    return DEEP_SPECS[key]


def build_config(key: str, overrides: dict | None = None) -> DeepConfig:
    """Registry defaults < user overrides, validated."""
    return DeepConfig(arch=key, **{**DEEP_SPECS[key].defaults, **(overrides or {})})


def sample_params(arch: str, rng: np.random.Generator) -> dict:
    """One random-search candidate. Shared knobs plus architecture-specific ones."""
    p = {"lr": float(10 ** rng.uniform(-4, -2)), "weight_decay": float(10 ** rng.uniform(-6, -3)),
         "batch_size": int(rng.choice([256, 512, 1024])), "dropout": 0.0 if arch == "autoencoder" else float(round(rng.uniform(0.0, 0.5), 3))}
    if arch == "mlp":
        p["hidden_dims"] = [[128, 64], [256, 128, 64], [512, 256, 128]][int(rng.integers(3))]
    elif arch in ("cnn1d", "cnn_lstm"):
        p["conv_channels"] = [[16, 32], [32, 64], [64, 128]][int(rng.integers(3))]
        p["kernel_size"] = int(rng.choice([3, 5]))
    if arch in ("lstm", "gru", "cnn_lstm"):
        p["rnn_hidden"] = int(rng.choice([32, 64, 128]))
    if arch == "autoencoder":
        p["latent_dim"] = int(rng.choice([8, 16, 32]))
        p["ae_hidden"] = [[64, 32], [128, 64], [96, 48]][int(rng.integers(3))]
    return p


def describe_space(arch: str) -> dict[str, str]:
    d = {"lr": "log-uniform 1e-4 to 1e-2", "weight_decay": "log-uniform 1e-6 to 1e-3", "batch_size": "one of 256, 512, 1024"}
    if arch != "autoencoder":
        d["dropout"] = "uniform 0 to 0.5"
    if arch == "mlp":
        d["hidden_dims"] = "one of [128,64], [256,128,64], [512,256,128]"
    if arch in ("cnn1d", "cnn_lstm"):
        d["conv_channels"] = "one of [16,32], [32,64], [64,128]"; d["kernel_size"] = "one of 3, 5"
    if arch in ("lstm", "gru", "cnn_lstm"):
        d["rnn_hidden"] = "one of 32, 64, 128"
    if arch == "autoencoder":
        d["latent_dim"] = "one of 8, 16, 32"; d["ae_hidden"] = "one of [64,32], [128,64], [96,48]"
    return d

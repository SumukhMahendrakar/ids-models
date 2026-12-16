"""Deep-learning configuration (pure pydantic: no torch import, so the API starts fast and degrades cleanly if torch is absent)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.data.preprocessing import PreprocessingConfig  # noqa: F401  (re-exported for convenience)
from app.evaluation.metrics import FIXED_FPR_TARGETS
from app.training.hyperparameter_tuning import TuningConfig

Arch = Literal["mlp", "cnn1d", "lstm", "gru", "cnn_lstm", "autoencoder"]


class DeepConfig(BaseModel):
    arch: Arch = "mlp"
    # --- architecture
    hidden_dims: list[int] = [256, 128, 64]            # MLP hidden layers
    conv_channels: list[int] = [32, 64]                # CNN / CNN-LSTM convolution blocks
    kernel_size: int = Field(3, ge=1, le=15)
    pool_size: int = Field(2, ge=1, le=8)
    head_dims: list[int] = [64]                        # classifier head after the feature extractor
    rnn_hidden: int = Field(64, ge=4)
    rnn_layers: int = Field(1, ge=1, le=4)
    bidirectional: bool = False
    seq_chunk: int = Field(8, ge=1, le=64)             # features per time step for recurrent models (see feature ordering)
    ae_hidden: list[int] = [64, 32]                    # autoencoder encoder widths (decoder mirrors them)
    latent_dim: int = Field(16, ge=1)
    threshold_percentile: float = Field(99.0, gt=50.0, lt=100.0)   # AE: percentile of BENIGN validation error used as threshold
    dropout: float = Field(0.2, ge=0.0, lt=1.0)
    batch_norm: bool = True
    activation: Literal["relu", "leaky_relu", "gelu"] = "relu"
    # --- optimisation
    optimizer: Literal["adam", "adamw", "sgd", "rmsprop"] = "adam"
    lr: float = Field(1e-3, gt=0)
    weight_decay: float = Field(1e-5, ge=0)
    momentum: float = Field(0.9, ge=0, lt=1)           # SGD only
    batch_size: int = Field(512, ge=8)
    epochs: int = Field(30, ge=1, le=1000)
    rows_per_epoch: int | None = Field(300_000, ge=100)  # one "epoch" = this many rows (a rotating sample); None = whole split
    patience: int = Field(5, ge=1)                     # early stopping on validation loss
    min_delta: float = Field(1e-4, ge=0)
    scheduler: Literal["none", "plateau", "cosine", "step"] = "plateau"
    lr_patience: int = Field(2, ge=1)
    lr_factor: float = Field(0.5, gt=0, lt=1)
    step_size: int = Field(10, ge=1)
    grad_clip: float | None = Field(1.0, gt=0)
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    amp: bool = False                                  # mixed precision (CUDA only; ignored on CPU)
    feature_order: Literal["pipeline", "mi_desc"] = "pipeline"   # order features are laid out for conv/recurrent models
    val_cap: int = Field(50_000, ge=100)               # validation rows scored each epoch

    @field_validator("hidden_dims", "conv_channels", "head_dims", "ae_hidden")
    @classmethod
    def _positive_dims(cls, v):
        if any(int(x) < 1 for x in v):
            raise ValueError("layer sizes must be positive integers")
        return [int(x) for x in v]

    @model_validator(mode="after")
    def _arch_needs(self):
        if self.arch == "mlp" and not self.hidden_dims:
            raise ValueError("mlp needs at least one hidden layer")
        if self.arch in ("cnn1d", "cnn_lstm") and not self.conv_channels:
            raise ValueError(f"{self.arch} needs at least one convolution block")
        if self.arch == "autoencoder" and not self.ae_hidden:
            raise ValueError("autoencoder needs at least one encoder layer")
        return self


class DeepRunConfig(BaseModel):
    model: Arch
    params: dict = Field(default_factory=dict)         # overrides of DeepConfig fields
    tuning: TuningConfig = Field(default_factory=TuningConfig)
    train_cap: int | None = Field(None, ge=1000)
    eval_cap: int | None = Field(None, ge=1000)
    no_caps: bool = False
    fixed_fpr_targets: list[float] = Field(default_factory=lambda: list(FIXED_FPR_TARGETS))
    n_jobs: int = -1                                   # CPU threads for torch (-1 = library default)
    family: str = "deep"

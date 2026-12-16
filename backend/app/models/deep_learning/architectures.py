"""PyTorch modules for the six architectures (spec section 6).

All supervised models take a (batch, n_features) float tensor that has ALREADY been laid out in the chosen feature order,
and return (batch, n_out) logits. The autoencoder returns the reconstruction.
"""
from __future__ import annotations

import torch
from torch import nn

from app.models.deep_learning.config import DeepConfig


def _act(name: str) -> nn.Module:
    return {"relu": nn.ReLU, "leaky_relu": lambda: nn.LeakyReLU(0.1), "gelu": nn.GELU}[name]()


def _dense(in_f: int, dims: list[int], act: str, bn: bool, p: float) -> tuple[nn.Sequential, int]:
    layers: list[nn.Module] = []
    for d in dims:
        layers.append(nn.Linear(in_f, d))
        if bn:
            layers.append(nn.BatchNorm1d(d))
        layers += [_act(act)] + ([nn.Dropout(p)] if p > 0 else [])
        in_f = d
    return nn.Sequential(*layers), in_f


def _head(in_f: int, head_dims: list[int], n_out: int, c: DeepConfig) -> nn.Sequential:
    body, last = _dense(in_f, head_dims, c.activation, c.batch_norm, c.dropout)
    return nn.Sequential(body, nn.Linear(last, n_out))


class MLP(nn.Module):
    def __init__(self, n_in: int, n_out: int, c: DeepConfig):
        super().__init__()
        body, last = _dense(n_in, c.hidden_dims, c.activation, c.batch_norm, c.dropout)
        self.net = nn.Sequential(body, nn.Linear(last, n_out))

    def forward(self, x):
        return self.net(x)


def _conv_stack(c: DeepConfig, length: int) -> tuple[nn.Sequential, int, int]:
    """Conv1d blocks; pooling is skipped once the sequence is too short, so any feature count works."""
    layers, ch = [], 1
    for out in c.conv_channels:
        layers += [nn.Conv1d(ch, out, c.kernel_size, padding=c.kernel_size // 2)]
        if c.batch_norm:
            layers.append(nn.BatchNorm1d(out))
        layers.append(_act(c.activation))
        if c.pool_size > 1 and length >= 2 * c.pool_size:
            layers.append(nn.MaxPool1d(c.pool_size))
            length //= c.pool_size
        ch = out
    return nn.Sequential(*layers), ch, length


class CNN1D(nn.Module):
    def __init__(self, n_in: int, n_out: int, c: DeepConfig):
        super().__init__()
        self.conv, ch, length = _conv_stack(c, n_in)
        self.drop = nn.Dropout(c.dropout)
        self.head = _head(ch * length, c.head_dims, n_out, c)

    def forward(self, x):
        z = self.conv(x.unsqueeze(1))
        return self.head(self.drop(z.flatten(1)))


class RNNClassifier(nn.Module):
    """LSTM or GRU over feature chunks: features (already ordered) are padded to a multiple of seq_chunk and viewed as
    (batch, steps, seq_chunk). The last hidden state(s) feed the classification head."""
    def __init__(self, n_in: int, n_out: int, c: DeepConfig, kind: str):
        super().__init__()
        self.chunk = c.seq_chunk
        self.pad = (-n_in) % c.seq_chunk
        rnn = nn.LSTM if kind == "lstm" else nn.GRU
        self.rnn = rnn(c.seq_chunk, c.rnn_hidden, c.rnn_layers, batch_first=True, bidirectional=c.bidirectional,
                       dropout=c.dropout if c.rnn_layers > 1 else 0.0)
        self.kind, self.bi = kind, c.bidirectional
        self.head = _head(c.rnn_hidden * (2 if c.bidirectional else 1), c.head_dims, n_out, c)

    def _last(self, out_h):
        h = out_h[0] if self.kind == "lstm" else out_h
        return torch.cat([h[-2], h[-1]], 1) if self.bi else h[-1]

    def forward(self, x):
        if self.pad:
            x = nn.functional.pad(x, (0, self.pad))
        _, h = self.rnn(x.view(x.shape[0], -1, self.chunk))
        return self.head(self._last(h))


class CNNLSTM(nn.Module):
    def __init__(self, n_in: int, n_out: int, c: DeepConfig):
        super().__init__()
        self.conv, ch, _ = _conv_stack(c, n_in)
        self.rnn = nn.LSTM(ch, c.rnn_hidden, c.rnn_layers, batch_first=True, dropout=c.dropout if c.rnn_layers > 1 else 0.0)
        self.head = _head(c.rnn_hidden, c.head_dims, n_out, c)

    def forward(self, x):
        z = self.conv(x.unsqueeze(1)).transpose(1, 2)        # (batch, length, channels)
        _, (h, _) = self.rnn(z)
        return self.head(h[-1])


class AutoEncoder(nn.Module):
    def __init__(self, n_in: int, c: DeepConfig):
        super().__init__()
        enc, last = _dense(n_in, c.ae_hidden, c.activation, c.batch_norm, c.dropout)
        self.encoder = nn.Sequential(enc, nn.Linear(last, c.latent_dim))          # latent representation
        dec, last = _dense(c.latent_dim, list(reversed(c.ae_hidden)), c.activation, c.batch_norm, 0.0)
        self.decoder = nn.Sequential(dec, nn.Linear(last, n_in))

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def recon_error(self, x):
        return ((self(x) - x) ** 2).mean(1)


def build_model(c: DeepConfig, n_features: int, n_out: int) -> nn.Module:
    a = c.arch
    if a == "mlp":
        return MLP(n_features, n_out, c)
    if a == "cnn1d":
        return CNN1D(n_features, n_out, c)
    if a in ("lstm", "gru"):
        return RNNClassifier(n_features, n_out, c, a)
    if a == "cnn_lstm":
        return CNNLSTM(n_features, n_out, c)
    if a == "autoencoder":
        return AutoEncoder(n_features, c)
    raise ValueError(f"Unknown architecture {a}")


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

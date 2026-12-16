"""Train + evaluate ONE deep model on the same prepared (leakage-safe) matrices every other model uses.

Highlights
  * Epoch = a rotating sample of `rows_per_epoch` rows, so ~2M-row training still gives frequent progress and checkpoints.
  * Early stopping and LR scheduling on validation loss; best weights restored at the end.
  * A resumable checkpoint is written after every epoch (see checkpoint_manager).
  * Autoencoder trains on BENIGN rows only; its threshold is a percentile of benign VALIDATION error.
  * Feature ordering for conv/recurrent models is computed from the TRAINING split only.
  * Evaluation goes through `trainer.evaluate_fitted`, i.e. identical metrics code to the traditional models.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn

from app.core.config import Settings
from app.data.preprocessing import PreparedData, class_aware_sample
from app.models.deep_learning.architectures import build_model, count_params
from app.models.deep_learning.config import DeepConfig, DeepRunConfig
from app.models.deep_learning.registry import DeepSpec, build_config, describe_space, get_deep_spec, sample_params
from app.training.checkpoint_manager import CheckpointManager, checkpoint_dir
from app.training.hyperparameter_tuning import Cancelled
from app.training.trainer import PeakMemory, _subsample, evaluate_fitted, tuning_cache_path

SEQUENCE_ARCHS = ("cnn1d", "lstm", "gru", "cnn_lstm")


# ------------------------------------------------------------------ helpers
def resolve_device(pref: str) -> torch.device:
    cuda = torch.cuda.is_available()
    mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    if pref == "auto":
        return torch.device("cuda" if cuda else "mps" if mps else "cpu")
    if pref == "cuda" and not cuda:
        raise ValueError("device='cuda' was requested but no CUDA GPU is available. Use 'auto' or 'cpu'.")
    if pref == "mps" and not mps:
        raise ValueError("device='mps' was requested but Apple MPS is not available. Use 'auto' or 'cpu'.")
    return torch.device(pref)


def epoch_indices(n: int, rows_per_epoch: int | None, epoch: int, seed: int) -> np.ndarray:
    """Rows used in 0-based `epoch`. Deterministic function of (n, rows_per_epoch, epoch, seed), so resuming needs no stored
    sampler state. Over one cycle of ceil(n/rows_per_epoch) epochs every row is used exactly once."""
    if not rows_per_epoch or rows_per_epoch >= n:
        return np.random.default_rng(seed * 1_000_003 + epoch).permutation(n)
    k = -(-n // rows_per_epoch)
    cycle, pos = divmod(epoch, k)
    perm = np.random.default_rng(seed * 1_000_003 + cycle).permutation(n)
    return perm[pos * rows_per_epoch:(pos + 1) * rows_per_epoch]


def compute_feature_order(X: np.ndarray, y: np.ndarray, cfg: DeepConfig, seed: int) -> np.ndarray:
    """Layout of features for conv/recurrent models. 'pipeline' keeps the preprocessing order. 'mi_desc' sorts by mutual
    information with the label, computed on a TRAINING subsample only (so no validation/test information is used)."""
    f = X.shape[1]
    if cfg.feature_order != "mi_desc" or cfg.arch not in SEQUENCE_ARCHS:
        return np.arange(f)
    idx = np.sort(np.random.default_rng(seed).choice(len(X), min(30_000, len(X)), replace=False))
    mi = mutual_info_classif(X[idx], y[idx], random_state=seed, n_neighbors=3)
    return np.argsort(-mi, kind="stable")


def make_optimizer(params, c: DeepConfig):
    if c.optimizer == "adam":
        return torch.optim.Adam(params, lr=c.lr, weight_decay=c.weight_decay)
    if c.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=c.lr, weight_decay=c.weight_decay)
    if c.optimizer == "sgd":
        return torch.optim.SGD(params, lr=c.lr, momentum=c.momentum, weight_decay=c.weight_decay)
    return torch.optim.RMSprop(params, lr=c.lr, weight_decay=c.weight_decay)


def make_scheduler(opt, c: DeepConfig):
    if c.scheduler == "plateau":
        # same definition of "improvement" as early stopping (absolute min_delta), so the two mechanisms never disagree
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=c.lr_factor, patience=c.lr_patience, threshold=c.min_delta, threshold_mode="abs")
    if c.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(c.epochs, 1))
    if c.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(opt, step_size=c.step_size, gamma=c.lr_factor)
    return None


class TorchModel:
    """Scikit-learn-style prediction wrapper so the shared evaluation code works unchanged."""

    def __init__(self, module: nn.Module, cfg: DeepConfig, order: np.ndarray, present: np.ndarray | None, device: torch.device,
                 threshold: float | None = None, batch: int = 8192):
        self.module, self.cfg, self.order, self.present = module.eval(), cfg, order, present, 
        self.device, self.threshold, self.batch = device, threshold, batch
        self._identity = bool(np.array_equal(order, np.arange(len(order))))

    @torch.no_grad()
    def _run(self, X: np.ndarray, fn) -> np.ndarray:
        self.module.eval()
        out = []
        for i in range(0, len(X), self.batch):
            xb = X[i:i + self.batch]
            xb = xb if self._identity else xb[:, self.order]
            t = torch.from_numpy(np.ascontiguousarray(xb, dtype=np.float32)).to(self.device)
            out.append(fn(t).float().cpu().numpy())
        return np.concatenate(out) if out else np.empty(0)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._run(X, lambda t: torch.softmax(self.module(t), dim=1))

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        return self._run(X, self.module.recon_error)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Autoencoder: reconstruction error minus the calibrated threshold (>= 0 means anomalous)."""
        return self.anomaly_score(X) - float(self.threshold)


def _fingerprint(cfg: DeepConfig, n_features: int, n_out: int, present, order, seed: int, data_key: str, train_cap) -> str:
    blob = json.dumps([cfg.model_dump(), n_features, n_out, list(map(int, present)) if present is not None else None,
                       list(map(int, order)), seed, data_key, train_cap], sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


@torch.no_grad()
def _val_pass(module, Xv, yv, device, unsup: bool, n_classes: int, batch: int = 8192) -> tuple[float, float | None]:
    module.eval()
    tot, n, preds = 0.0, 0, []
    for i in range(0, len(Xv), batch):
        xb = Xv[i:i + batch].to(device)
        if unsup:
            tot += float(module.recon_error(xb).sum())
        else:
            logits = module(xb)
            tot += float(nn.functional.cross_entropy(logits, yv[i:i + batch].to(device), reduction="sum"))
            preds.append(logits.argmax(1).cpu())
        n += len(xb)
    loss = tot / max(n, 1)
    if unsup:
        return loss, None
    p, t = torch.cat(preds).numpy(), yv.numpy()
    f1 = f1_score(t, p, average="binary" if n_classes == 2 else "macro", zero_division=0)
    return loss, float(f1)


# ------------------------------------------------------------------ the training loop
def fit_torch(module: nn.Module, cfg: DeepConfig, Xt: torch.Tensor, yt: torch.Tensor | None, Xv: torch.Tensor, yv: torch.Tensor | None,
              class_w: torch.Tensor | None, device: torch.device, seed: int, *, unsup: bool, n_classes: int = 2,
              ckpt: CheckpointManager | None = None, fingerprint: str = "", resume: bool = False,
              cancel: Callable[[], bool] | None = None, on_epoch: Callable[[dict, int], None] | None = None,
              say: Callable[..., None] | None = None) -> dict:
    say = say or (lambda *a, **k: None)
    module.to(device)
    opt = make_optimizer(module.parameters(), cfg)
    sched = make_scheduler(opt, cfg)
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = None if unsup else nn.CrossEntropyLoss(weight=class_w.to(device) if class_w is not None else None)
    state = {"history": [], "best_val": float("inf"), "best_epoch": 0, "bad": 0, "stopped": False, "finished": False}
    start, resumed_from = 0, None
    if resume and ckpt is not None and ckpt.exists():
        saved = ckpt.load_last(fingerprint)
        module.load_state_dict(saved["model"]); opt.load_state_dict(saved["optimizer"])
        if sched is not None and saved.get("scheduler"):
            sched.load_state_dict(saved["scheduler"])
        state.update({k: saved[k] for k in ("history", "best_val", "best_epoch", "bad", "stopped", "finished")})
        torch.set_rng_state(saved["rng"])
        if device.type == "cuda" and saved.get("cuda_rng") is not None:   # dropout on the GPU draws from the CUDA generator
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        start, resumed_from = saved["epoch"], saved["epoch"]
        say("info", f"resuming from checkpoint after epoch {resumed_from} (best val loss {state['best_val']:.5f} at epoch {state['best_epoch']})")
    best_state = None
    n = len(Xt)

    for epoch in range(start, 0 if state["finished"] else cfg.epochs):
        t0 = time.perf_counter()
        idx = epoch_indices(n, cfg.rows_per_epoch, epoch, seed)
        np.random.default_rng(seed * 7919 + epoch).shuffle(idx)
        lr_now = opt.param_groups[0]["lr"]
        module.train()
        total, seen = 0.0, 0
        for bi, i in enumerate(range(0, len(idx), cfg.batch_size)):
            if cancel and bi % 20 == 0 and cancel():
                raise Cancelled()
            b = torch.from_numpy(idx[i:i + cfg.batch_size])
            if len(b) < 2:
                continue                                     # BatchNorm needs >1 sample
            xb = Xt[b].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = nn.functional.mse_loss(module(xb), xb) if unsup else loss_fn(module(xb), yt[b].to(device))
            scaler.scale(loss).backward()
            if cfg.grad_clip:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(module.parameters(), cfg.grad_clip)
            scaler.step(opt); scaler.update()
            total += float(loss.detach()) * len(b); seen += len(b)
        val_loss, val_f1 = _val_pass(module, Xv, yv, device, unsup, n_classes)
        if sched is not None:
            sched.step(val_loss) if cfg.scheduler == "plateau" else sched.step()
        improved = val_loss < state["best_val"] - cfg.min_delta
        if improved:
            state.update(best_val=val_loss, best_epoch=epoch + 1, bad=0)
            best_state = {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
            if ckpt:
                ckpt.save_best(best_state, epoch + 1, val_loss)
        else:
            state["bad"] += 1
        state["stopped"] = state["bad"] >= cfg.patience
        entry = {"epoch": epoch + 1, "train_loss": total / max(seen, 1), "val_loss": val_loss, "val_f1": val_f1, "lr": lr_now,
                 "seconds": round(time.perf_counter() - t0, 3), "rows": seen, "improved": bool(improved)}
        state["history"].append(entry)
        last = epoch + 1 >= cfg.epochs or state["stopped"]
        if ckpt:
            ckpt.save_last({"fingerprint": fingerprint, "epoch": epoch + 1, "model": module.state_dict(), "optimizer": opt.state_dict(),
                            "scheduler": sched.state_dict() if sched else None, "history": state["history"], "best_val": state["best_val"],
                            "best_epoch": state["best_epoch"], "bad": state["bad"], "stopped": state["stopped"], "finished": last,
                            "rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None})
        if on_epoch:
            on_epoch(entry, cfg.epochs)
        if state["stopped"]:
            say("info", f"early stopping at epoch {epoch + 1}: no improvement > {cfg.min_delta} for {cfg.patience} epochs")
            break
        if cancel and cancel():
            raise Cancelled()                                # checkpoint for this epoch is already safely on disk

    if best_state is None and ckpt is not None:             # resumed run that did not improve again: weights come from best.pt
        b = ckpt.load_best()
        best_state = b["state_dict"] if b else None
    if best_state is not None:
        module.load_state_dict(best_state)                  # restore best-validation weights
    module.to(device).eval()
    h = state["history"]
    return {"history": h, "best_epoch": state["best_epoch"], "best_val_loss": state["best_val"], "epochs_run": len(h),
            "stopped_early": bool(state["stopped"] and len(h) < cfg.epochs), "resumed_from_epoch": resumed_from,
            "train_seconds": round(sum(e["seconds"] for e in h), 2)}


# ------------------------------------------------------------------ tuning (train-only holdout)
def tune_deep(spec: DeepSpec, base: DeepConfig, X: np.ndarray, y: np.ndarray, benign_idx: int, run: DeepRunConfig, seed: int,
              device: torch.device, n_classes: int, class_w_map: dict | None, progress, cancel) -> dict:
    """Random search on a train-only subsample with an internal 80/20 holdout. Short trials (few epochs) keep the budget
    comparable across architectures; validation and test splits are not touched."""
    t0 = time.perf_counter()
    unsup = spec.unsupervised
    n_rows = min(run.tuning.tuning_rows, len(y))
    idx = np.arange(len(y)) if n_rows >= len(y) else class_aware_sample(pd.DataFrame({"c": y}), "c", n_rows, seed).index.to_numpy()
    Xs, ys = X[idx], y[idx]
    try:
        tr, ho = train_test_split(np.arange(len(ys)), test_size=0.2, random_state=seed, stratify=ys)
    except ValueError:                                         # a class too small to stratify
        tr, ho = train_test_split(np.arange(len(ys)), test_size=0.2, random_state=seed)
    trials, scoring = [], "holdout_roc_auc" if unsup else ("holdout_f1" if n_classes == 2 else "holdout_macro_f1")
    for t in range(run.tuning.n_iter):
        if cancel and cancel():
            raise Cancelled()
        over = sample_params(base.arch, np.random.default_rng(seed + 1000 + t))
        c = base.model_copy(update={**over, "epochs": run.tuning.trial_epochs, "patience": run.tuning.trial_epochs, "rows_per_epoch": None,
                                    "scheduler": "none", "device": "auto"})
        torch.manual_seed(seed + t)
        order = compute_feature_order(Xs[tr], ys[tr], c, seed)
        Xtr = torch.from_numpy(np.ascontiguousarray(Xs[tr][:, order]))
        Xho = np.ascontiguousarray(Xs[ho][:, order])
        if unsup:
            keep = ys[tr] == benign_idx
            module = build_model(c, Xs.shape[1], 2)
            Xb = Xtr[torch.from_numpy(np.flatnonzero(keep))]
            hb = Xho[ys[ho] == benign_idx]
            fit_torch(module, c, Xb, None, torch.from_numpy(hb), None, None, device, seed, unsup=True, cancel=cancel)
            with torch.no_grad():
                err = module.recon_error(torch.from_numpy(Xho).to(device)).cpu().numpy()
            yb = (ys[ho] != benign_idx).astype(int)
            score = float(roc_auc_score(yb, err)) if 0 < yb.sum() < len(yb) else 0.0
        else:
            present = np.unique(ys[tr]); yr = np.searchsorted(present, ys[tr])
            module = build_model(c, Xs.shape[1], len(present))
            keep = np.isin(ys[ho], present)
            yho = torch.from_numpy(np.searchsorted(present, ys[ho][keep]))
            cw = None
            if class_w_map:
                cw = torch.tensor([class_w_map.get(int(p), 1.0) for p in present], dtype=torch.float32)
            fit_torch(module, c, Xtr, torch.from_numpy(yr), torch.from_numpy(Xho[keep]), yho, cw, device, seed, unsup=False,
                      n_classes=len(present), cancel=cancel)
            wrapper = TorchModel(module, c, np.arange(Xs.shape[1]), present, device)
            pr = wrapper.predict_proba(Xho[keep]).argmax(1)
            score = float(f1_score(yho.numpy(), pr, average="binary" if len(present) == 2 else "macro", zero_division=0))
        trials.append({"params": over, "mean_score": score, "std_score": 0.0, "mean_fit_time_s": round(time.perf_counter() - t0, 2)})
        progress((t + 1) / run.tuning.n_iter, f"tuning {spec.display}: trial {t + 1}/{run.tuning.n_iter} ({scoring} {score:.4f})")
    order_ = sorted(range(len(trials)), key=lambda i: -trials[i]["mean_score"])
    best = trials[order_[0]]
    return {"method": "random", "scoring": scoring, "cv": None, "n_candidates": len(trials), "n_fits": len(trials), "tuning_rows": int(len(ys)),
            "best_params": best["params"], "best_cv_score": best["mean_score"], "top": [trials[i] for i in order_[:10]],
            "wall_time_s": round(time.perf_counter() - t0, 2), "search_space": describe_space(base.arch),
            "notes": [f"each trial trains {run.tuning.trial_epochs} epochs on a train-only subsample and is scored on an internal 20% holdout of it"]}


# ------------------------------------------------------------------ orchestration
def train_and_evaluate_deep(run: DeepRunConfig, prep: PreparedData, seed: int, exp_id: str, settings: Settings, data_key: str,
                            preprocessing_artifact: str | None = None, progress: Callable[[str, float], None] | None = None,
                            cancel: Callable[[], bool] | None = None, log: Callable[..., None] | None = None, resume: bool = False) -> dict:
    say, tick = log or (lambda *a, **k: None), progress or (lambda *_: None)
    spec = get_deep_spec(run.model)
    cfg = build_config(run.model, run.params)
    classes, task = prep.classes, prep.report["task"]
    n_classes, benign_idx = len(classes), classes.index("Benign")
    unsup = spec.unsupervised
    if unsup and task != "binary":
        raise ValueError("The autoencoder is a binary anomaly detector (Benign vs anomalous). Use task='binary'.")
    if run.n_jobs and run.n_jobs > 0:
        torch.set_num_threads(run.n_jobs)
    device = resolve_device(cfg.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    say("info", f"{spec.display} on {device} ({torch.get_num_threads()} CPU threads); task={task}, features={prep.X_train.shape[1]}")

    tr_cap = None if run.no_caps else (run.train_cap or spec.train_cap)
    ev_cap = None if run.no_caps else (run.eval_cap or spec.eval_cap)
    Xtr_np, ytr, _ = _subsample(prep.X_train, prep.y_train, tr_cap, seed)
    if tr_cap and len(ytr) < len(prep.y_train):
        say("info", f"training on a class-aware subsample of {len(ytr):,} / {len(prep.y_train):,} rows (cap {tr_cap:,})")
    n_feat = Xtr_np.shape[1]
    cw_map = prep.class_weight

    # ---- tuning (train-only), cached by content key
    tuning, t_tune = None, 0.0
    if run.tuning.method == "grid":
        raise ValueError("Grid search is not available for deep models; use 'random' or 'none'.")
    if run.tuning.method == "random":
        tkey = hashlib.sha256(json.dumps([data_key, run.model, run.tuning.model_dump(), run.params, tr_cap, seed], sort_keys=True, default=str).encode()).hexdigest()[:16]
        cache = tuning_cache_path(settings, "dl_" + tkey)
        if run.tuning.use_cache and cache.exists():
            tuning = json.loads(cache.read_text()); tuning["from_cache"] = True
            say("info", f"tuning loaded from cache ({tkey})"); tick("tuning (cached)", 0.60)
        else:
            t0 = time.perf_counter()
            tuning = tune_deep(spec, cfg, Xtr_np, ytr, benign_idx, run, seed, device, n_classes, cw_map,
                               lambda f, m: tick(m, 0.40 + 0.20 * f), cancel)
            t_tune = time.perf_counter() - t0
            tuning["from_cache"] = False
            cache.parent.mkdir(parents=True, exist_ok=True); cache.write_text(json.dumps(tuning))
        cfg = cfg.model_copy(update=tuning["best_params"])
        say("info", f"best params {tuning['best_params']} ({tuning['scoring']}={tuning['best_cv_score']:.4f})")
    cfg = DeepConfig(**cfg.model_dump())                       # re-validate the merged configuration

    # ---- data layout (feature order from TRAIN only) and tensors
    y_fit_all = ytr
    present = None if unsup else np.unique(ytr)
    if not unsup and task == "binary" and len(present) < 2:
        raise ValueError("Training split contains a single class")
    order = compute_feature_order(Xtr_np, ytr, cfg, seed)
    ordered = bool(not np.array_equal(order, np.arange(n_feat)))
    Xtr = torch.from_numpy(np.ascontiguousarray(Xtr_np[:, order] if ordered else Xtr_np, dtype=np.float32))
    Xv_np, yv_np, _ = _subsample(prep.X_val, prep.y_val, cfg.val_cap, seed)
    Xv_o = np.ascontiguousarray(Xv_np[:, order] if ordered else Xv_np, dtype=np.float32)
    if unsup:
        Xtr = Xtr[torch.from_numpy(np.flatnonzero(y_fit_all == benign_idx))]
        keep = yv_np == benign_idx
        if not keep.any():
            raise ValueError("Validation split has no benign rows to calibrate the autoencoder")
        Xv, yv, yt, cw, n_out = torch.from_numpy(Xv_o[keep]), None, None, None, n_feat
        say("info", f"autoencoder trains on {len(Xtr):,} BENIGN training rows only (attack rows are ignored)")
    else:
        yt = torch.from_numpy(np.searchsorted(present, y_fit_all))
        keep = np.isin(yv_np, present)
        Xv, yv = torch.from_numpy(Xv_o[keep]), torch.from_numpy(np.searchsorted(present, yv_np[keep]))
        cw = torch.tensor([(cw_map or {}).get(int(p), 1.0) for p in present], dtype=torch.float32) if cw_map else None
        n_out = len(present)

    torch.manual_seed(seed)
    module = build_model(cfg, n_feat, n_out)
    n_params = count_params(module)
    ckpt = CheckpointManager(checkpoint_dir(settings, exp_id))
    fp = _fingerprint(cfg, n_feat, n_out, present if present is not None else [], order, seed, data_key, tr_cap)
    if not resume and ckpt.exists():
        ckpt.clear()                                           # a fresh run must never inherit an old checkpoint

    def on_epoch(e: dict, total: int) -> None:
        tick(f"training {spec.display}: epoch {e['epoch']}/{total}", 0.62 + 0.23 * e["epoch"] / total)
        say("info", f"epoch {e['epoch']}/{total} train_loss={e['train_loss']:.5f} val_loss={e['val_loss']:.5f}"
                    + (f" val_f1={e['val_f1']:.4f}" if e["val_f1"] is not None else "") + f" lr={e['lr']:.2e} ({e['seconds']:.1f}s)", epoch_metrics=e)

    tick(f"training {spec.display}", 0.62)
    with PeakMemory() as mem:
        fit = fit_torch(module, cfg, Xtr, yt, Xv, yv, cw, device, seed, unsup=unsup, n_classes=n_out, ckpt=ckpt, fingerprint=fp,
                        resume=resume, cancel=cancel, on_epoch=on_epoch, say=say)

    # ---- wrap + (autoencoder) calibrate threshold on BENIGN validation error
    model = TorchModel(module, cfg, order, present, device)
    threshold = None
    if unsup:
        errs = model.anomaly_score(Xv_np[yv_np == benign_idx])
        threshold = float(np.percentile(errs, cfg.threshold_percentile))
        model.threshold = threshold
        say("info", f"threshold = {cfg.threshold_percentile}th percentile of benign validation error = {threshold:.5f}")

    ev = evaluate_fitted(model, spec, prep, present if present is not None else np.arange(2), seed, ev_cap, run.fixed_fpr_targets, tick, lambda: None)
    result = {
        "headline": ev["headline"], "val": ev["val"], "fixed_fpr": ev["fixed_fpr"], "per_category": ev["per_category"],
        "multiclass": ev["multiclass"], "curves": ev["curves"],
        "history": fit["history"],
        "convergence": {k: fit[k] for k in ("epochs_run", "best_epoch", "best_val_loss", "stopped_early", "resumed_from_epoch")} | {"max_epochs": cfg.epochs},
        "timing": {"tuning_s": round(t_tune, 2), "train_s": fit["train_seconds"], "predict_s_test": round(ev["predict_s"], 3),
                   "latency_ms_batch": round(ev["predict_s"] / max(ev["eval_rows"]["test"], 1) * 1000, 5), "latency_ms_single": round(ev["latency_single"], 4),
                   "throughput_samples_per_s": round(ev["eval_rows"]["test"] / max(ev["predict_s"], 1e-9), 1),
                   "peak_rss_mb": round(mem.peak_mb, 1), "rss_before_fit_mb": round(mem.start_mb, 1),
                   "gpu_peak_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1) if device.type == "cuda" else None,
                   "avg_epoch_s": round(fit["train_seconds"] / max(fit["epochs_run"], 1), 2)},
        "tuning": tuning,
        "model_info": {"algorithm": spec.display, "params": cfg.model_dump(), "n_parameters": n_params, "device": str(device),
                       "feature_order": cfg.feature_order if ordered else "pipeline", "unsupervised": unsup, "threshold": threshold,
                       "threshold_rule": f"{cfg.threshold_percentile}th percentile of benign validation reconstruction error" if unsup else None,
                       "train_rows_used": int(len(Xtr)) if unsup else int(len(ytr)), "train_rows_total": int(len(prep.y_train)), "train_cap": tr_cap,
                       "rows_per_epoch": cfg.rows_per_epoch, "eval_rows": {**ev["eval_rows"], "eval_cap": ev_cap},
                       "weight_mode": "class-weighted loss" if (cw is not None) else "none", "scale_notes": spec.notes,
                       "present_classes": present.tolist() if present is not None else None},
    }
    tick("saving model artifact", 0.95)
    art = settings.models_dir / f"{exp_id}.pt"
    art.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch_config": cfg.model_dump(), "n_features": n_feat, "n_out": n_out, "state_dict": module.state_dict(), "order": order.tolist(),
                "present_classes": None if present is None else present.tolist(), "classes": classes, "task": task, "threshold": threshold,
                "algorithm": run.model, "run_config": run.model_dump(), "preprocessing_artifact": preprocessing_artifact, "seed": seed}, art)
    result["model_info"]["size_mb"] = round(art.stat().st_size / 1e6, 3)
    result["artifact_path"] = str(art)
    result["_runtime"] = {"model": model, "spec": spec, "present": present if present is not None else np.arange(2), "scores": ev["scores"]}
    return result


def load_deep_model(path: str | Path, device: str = "cpu") -> TorchModel:
    d = torch.load(path, map_location="cpu", weights_only=False)
    cfg = DeepConfig(**d["arch_config"])
    module = build_model(cfg, d["n_features"], d["n_out"])
    module.load_state_dict(d["state_dict"])
    dev = torch.device(device)
    module.to(dev)
    present = None if d["present_classes"] is None else np.array(d["present_classes"])
    return TorchModel(module, cfg, np.array(d["order"]), present, dev, d["threshold"])

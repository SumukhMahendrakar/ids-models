"""Per-experiment training checkpoints (spec sections 6 and 20.8: checkpointing and resumption of interrupted training).

`last.pt` is rewritten after EVERY completed epoch (model, optimiser, scheduler, history, early-stopping counters, RNG
state) via an atomic replace, so a crash or cancel can never leave a half-written checkpoint. `best.pt` holds the
best-validation weights. A checkpoint is only accepted when its configuration fingerprint matches the run being resumed.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import torch

from app.core.config import Settings


class CheckpointMismatch(ValueError):
    pass


def checkpoint_dir(settings: Settings, exp_id: str) -> Path:
    return settings.artifacts_dir / "checkpoints" / exp_id


class CheckpointManager:
    def __init__(self, root: Path):
        self.root = root
        self.last_path, self.best_path = root / "last.pt", root / "best.pt"

    def _atomic_save(self, obj: dict, path: Path) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(obj, tmp)
        os.replace(tmp, path)

    def save_last(self, state: dict) -> None:
        self._atomic_save(state, self.last_path)

    def save_best(self, state_dict: dict, epoch: int, val_loss: float) -> None:
        self._atomic_save({"state_dict": state_dict, "epoch": epoch, "val_loss": val_loss}, self.best_path)

    def exists(self) -> bool:
        return self.last_path.exists()

    def load_last(self, fingerprint: str) -> dict:
        state = torch.load(self.last_path, map_location="cpu", weights_only=False)
        if state.get("fingerprint") != fingerprint:
            raise CheckpointMismatch("The checkpoint was created with a different configuration, dataset or seed and cannot be resumed. "
                                     "Start a new experiment instead.")
        return state

    def load_best(self) -> dict | None:
        return torch.load(self.best_path, map_location="cpu", weights_only=False) if self.best_path.exists() else None

    def clear(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def last_epoch(self) -> int | None:
        if not self.last_path.exists():
            return None
        try:
            return int(torch.load(self.last_path, map_location="cpu", weights_only=False)["epoch"])
        except Exception:  # noqa: BLE001 - unreadable checkpoint = not resumable
            return None

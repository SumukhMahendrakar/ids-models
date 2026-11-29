"""In-process background job runner.

Experiments run in a worker thread (default: one at a time, since each model already uses all CPU cores) so HTTP requests
stay responsive. Cancellation is cooperative: it is checked between pipeline stages and between every tuning fit; a single
scikit-learn `fit()` call that is already running cannot be interrupted and finishes first (documented limitation).
Status/progress live in the database, so a restart never loses completed results; leftover queued/running jobs are
marked 'interrupted' on startup.
"""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from sqlalchemy.orm import sessionmaker

from app.core.config import Settings
from app.experiments import experiment_manager as em
from app.training.hyperparameter_tuning import Cancelled

log = logging.getLogger(__name__)


class RunContext:
    def __init__(self, exp_id: str, settings: Settings, factory: sessionmaker, cancel_event: threading.Event):
        self.exp_id, self.settings, self.factory = exp_id, settings, factory
        self._cancel = cancel_event
        self.log = em.ExperimentLogger(settings, exp_id)
        self._last = (None, -1.0)

    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def progress(self, stage: str, frac: float | None) -> None:
        """Persist progress (throttled: at most when the stage text changes or progress moves >=1%)."""
        if frac is None:
            frac = self._last[1] if self._last[1] >= 0 else 0.0
        if stage == self._last[0] and abs(frac - self._last[1]) < 0.01:
            return
        self._last = (stage, frac)
        em.update(self.factory, self.exp_id, stage=stage[:60], progress=round(float(frac), 4))


class JobRunner:
    def __init__(self, factory: sessionmaker, settings: Settings):
        self.factory, self.settings = factory, settings
        self._pool = ThreadPoolExecutor(max_workers=max(1, settings.max_workers), thread_name_prefix="exp")
        self._events: dict[str, threading.Event] = {}
        self._lock = threading.Lock()

    def submit(self, exp_id: str, target: Callable[[RunContext], dict]) -> None:
        ev = threading.Event()
        with self._lock:
            self._events[exp_id] = ev
        self._pool.submit(self._run, exp_id, target, ev)

    def cancel(self, exp_id: str) -> bool:
        with self._lock:
            ev = self._events.get(exp_id)
        if ev is None:
            return False
        ev.set()
        return True

    def _run(self, exp_id: str, target: Callable[[RunContext], dict], ev: threading.Event) -> None:
        ctx = RunContext(exp_id, self.settings, self.factory, ev)
        if ev.is_set():  # cancelled while still queued
            em.update(self.factory, exp_id, status="cancelled", stage="cancelled before start")
            return
        t0 = time.perf_counter()
        em.update(self.factory, exp_id, status="running", stage="starting", progress=0.01)
        ctx.log("info", "experiment started")
        try:
            out = target(ctx)
            em.update(self.factory, exp_id, status="completed", stage="done", progress=1.0, duration_s=round(time.perf_counter() - t0, 2), **out)
            ctx.log("info", f"experiment completed in {time.perf_counter() - t0:.1f}s")
        except Cancelled:
            em.update(self.factory, exp_id, status="cancelled", stage="cancelled", duration_s=round(time.perf_counter() - t0, 2))
            ctx.log("warning", "experiment cancelled by user")
        except Exception as exc:  # noqa: BLE001 - any failure must be recorded, not lost in a worker thread
            log.exception("experiment failed", extra={"ctx": {"experiment": exp_id}})
            ctx.log("error", f"experiment failed: {em.failure_text(exc)}")
            em.update(self.factory, exp_id, status="failed", stage="failed", error=em.failure_text(exc), duration_s=round(time.perf_counter() - t0, 2))
        finally:
            with self._lock:
                self._events.pop(exp_id, None)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

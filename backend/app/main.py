"""FastAPI application factory."""
from __future__ import annotations

import logging
import time

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import datasets, experiments
from app.core.config import Settings
from app.core.database import make_session_factory
from app.core.logging import setup_logging

log = logging.getLogger("app")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    setup_logging(settings.log_level)
    app = FastAPI(
        title="IDS Research Platform API",
        version="0.1.0",
        description="Evaluating traditional and deep-learning intrusion detection: FPR and unseen-attack generalisation.",
    )
    app.state.settings = settings
    app.state.session_factory = make_session_factory(settings)

    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_methods=["*"], allow_headers=["*"])

    @app.middleware("http")
    async def access_log(request: Request, call_next):
        t0 = time.perf_counter()
        resp = await call_next(request)
        log.info("request", extra={"ctx": {"method": request.method, "path": request.url.path,
                                           "status": resp.status_code, "ms": round((time.perf_counter() - t0) * 1000, 1)}})
        return resp

    @app.exception_handler(RequestValidationError)
    async def validation_handler(_: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content={"detail": "Invalid request", "errors": exc.errors()})

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception):
        log.exception("unhandled error")
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    @app.get("/api/health", tags=["system"])
    def health():
        return {"status": "ok", "version": app.version, "database": settings.db_url.split("://")[0]}

    app.include_router(datasets.router)
    app.include_router(experiments.router)
    return app


app = create_app()

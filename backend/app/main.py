"""FastAPI application factory."""
from __future__ import annotations

import logging
import mimetypes
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from app.api import datasets, experiments, models, preprocessing, research, site, zeroday
from app.core.config import PROJECT_DIR, Settings
from app.core.store import Store
from app.core.logging import setup_logging
from app.experiments.experiment_manager import mark_interrupted
from app.services.demo import DemoService
from app.services.job_runner import JobRunner

# Windows can map .js to text/plain in the registry, which browsers refuse for module scripts: set the types explicitly
for _ext, _type in ((".js", "text/javascript"), (".mjs", "text/javascript"), (".css", "text/css"), (".svg", "image/svg+xml"),
                    (".woff2", "font/woff2"), (".json", "application/json"), (".png", "image/png")):
    mimetypes.add_type(_type, _ext)
WRITE_OK_READ_ONLY = ("/api/site/demo", "/api/site/reload")

log = logging.getLogger("app")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    setup_logging(settings.log_level)
    @asynccontextmanager
    async def lifespan(a: FastAPI):
        a.state.demo.start()        # loads models + test data in the background; /api/site/status reports progress
        yield
        a.state.runner.shutdown()

    app = FastAPI(
        lifespan=lifespan,
        title="IDS Research Platform API",
        version="0.1.0",
        description="Evaluating traditional and deep-learning intrusion detection: FPR and unseen-attack generalisation.",
    )
    app.state.settings = settings
    app.state.store = Store(settings)
    if not settings.read_only:
        n = mark_interrupted(app.state.store)
        if n:
            log.warning("marked leftover experiments as interrupted", extra={"ctx": {"count": n}})
    app.state.runner = JobRunner(app.state.store, settings)
    app.state.demo = DemoService(app.state.store, settings)

    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_methods=["*"], allow_headers=["*"])

    @app.middleware("http")
    async def access_log(request: Request, call_next):
        if settings.read_only and request.method != "GET" and request.url.path not in WRITE_OK_READ_ONLY:
            return JSONResponse(status_code=403, content={"detail": "This server is a read-only viewer: training and editing are turned off."})
        t0 = time.perf_counter()
        resp = await call_next(request)
        log.info("request", extra={"ctx": {"method": request.method, "path": request.url.path,
                                           "status": resp.status_code, "ms": round((time.perf_counter() - t0) * 1000, 1)}})
        return resp

    @app.exception_handler(RequestValidationError)
    async def validation_handler(_: Request, exc: RequestValidationError):
        errors = [{"loc": [str(x) for x in e.get("loc", [])], "msg": str(e.get("msg", "")), "type": e.get("type", "")}
                  for e in exc.errors()]  # strip ctx/input: may hold non-JSON objects (e.g. the raised ValueError)
        return JSONResponse(status_code=422, content={"detail": "Invalid request", "errors": errors})

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception):
        log.exception("unhandled error")
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    @app.get("/api/health", tags=["system"])
    def health():
        return {"status": "ok", "version": app.version, "storage": "files", "read_only": settings.read_only,
                "results_dir": str(settings.results_dir)}

    app.include_router(preprocessing.router)  # before datasets: '/compatibility' must win over '/{dataset_id}'
    app.include_router(datasets.router)
    app.include_router(experiments.router)
    app.include_router(models.router)
    app.include_router(zeroday.router)
    app.include_router(site.router)
    app.include_router(research.router)
    _serve_frontend(app)
    return app


def _serve_frontend(app: FastAPI) -> None:
    """Serve the built site (frontend/dist, committed) so the app runs without Node. Unknown non-API paths get index.html."""
    dist = PROJECT_DIR / "frontend" / "dist"
    if not (dist / "index.html").exists():
        log.warning("frontend/dist not found: API only (build it with 'npm run build' in frontend/)")
        return

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            return JSONResponse(status_code=404, content={"detail": "Not found"})
        f = (dist / path).resolve()
        if path and f.is_file() and dist.resolve() in f.parents:
            cache = "public, max-age=31536000, immutable" if path.startswith("assets/") else "no-cache"
            return FileResponse(f, headers={"Cache-Control": cache})
        return FileResponse(dist / "index.html", headers={"Cache-Control": "no-cache"})


def __getattr__(name: str):
    """`uvicorn app.main:app` builds the app on first access. Importing this module (tests, scripts) therefore never
    touches the real results/ folder."""
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)

"""Card Validation Agent - REST API (one unified /v1 API; OpenAPI at /docs).

Run: uvicorn cardagent.api.app:app --host 0.0.0.0 --port 8080
Groups: validation (+ live stream), cards & reference images, registry, runs & review queue,
statistics, settings, evaluation, health & metrics. Endpoint reference: docs/API.md.
"""
from __future__ import annotations

import asyncio
import logging
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_redoc_html, get_swagger_ui_html, get_swagger_ui_oauth2_redirect_html
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .. import __version__
from ..agent import CardAgent
from ..observability.telemetry import setup_logging
from ..settings import get_settings
from ..store.base import StoreUnavailable
from .deps import STATE
from .routes import access, ai, backups, cards, custom_rules, evaluations, live, registry, runs, settings, validate, webhook

log = logging.getLogger("cardagent.api")
PRUNE_EVERY_S = 3600


class _IdempotencyCache:
    """Same request_id AND same image bytes -> same result (capture systems retry on timeouts).
    Keyed on both, so reusing a request_id with a different photo is processed fresh. Size 0 disables
    it. Per process; put a shared cache (e.g. Redis) in front when running several replicas."""

    def __init__(self, size: int):
        self.size, self.data, self.lock = size, OrderedDict(), Lock()

    def get(self, k):
        with self.lock:
            v = self.data.get(k)
            if v is not None:
                self.data.move_to_end(k)
            return v

    def put(self, k, v):
        if self.size <= 0:
            return
        with self.lock:
            self.data[k] = v
            if len(self.data) > self.size:
                self.data.popitem(last=False)


async def _prune_loop(a: CardAgent):
    while True:
        await asyncio.sleep(PRUNE_EVERY_S)
        try:
            await run_in_threadpool(a.runs.prune)
        except Exception:                                            # noqa: BLE001 - retried next hour
            log.exception("run pruning failed")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    s = get_settings()
    setup_logging(s.logging.level, s.logging.json_logs)
    a = CardAgent(s)
    STATE.update(agent=a, cache=_IdempotencyCache(s.api.idempotency_cache_size),
                 executor=ThreadPoolExecutor(max_workers=1, thread_name_prefix="evaluation"))
    pruner = asyncio.create_task(_prune_loop(a)) if s.runs.enabled and s.runs.retention_days > 0 else None
    log.info("card agent ready", extra={"extra_json": {"registry": a.state.version, "families": len(a.state.families),
                                                        "references": a.state.ref_count, "embedder": a.embedder.name}})
    yield
    if pruner:
        pruner.cancel()
        with suppress(asyncio.CancelledError):
            await pruner
    STATE["executor"].shutdown(wait=False, cancel_futures=True)
    STATE.clear()


# docs_url/redoc_url off: FastAPI's own pages load Swagger UI / ReDoc from a public CDN, which shows a blank
# page on a network without internet. The same pages are served below from files bundled with the API.
app = FastAPI(title="Card Validation Agent", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None,
              description="Self-hosted validation of GCC discount and membership cards. "
                          "Admin endpoints need the X-Admin-Token header. Validation endpoints need X-API-Key "
                          "once API keys are required (PATCH /v1/access).")
for r in (validate, cards, registry, runs, settings, evaluations, ai, access, custom_rules, backups, webhook, live):
    app.include_router(r.router)

DOCS_ASSETS = Path(__file__).parent / "static" / "docs"
app.mount("/docs-assets", StaticFiles(directory=DOCS_ASSETS), name="docs-assets")


@app.get("/docs", include_in_schema=False)
async def swagger_ui(request: Request) -> HTMLResponse:
    root = request.scope.get("root_path", "")
    return get_swagger_ui_html(openapi_url=root + app.openapi_url, title=f"{app.title} - API docs",
                               oauth2_redirect_url=root + "/docs/oauth2-redirect",
                               swagger_js_url=root + "/docs-assets/swagger-ui-bundle.js",
                               swagger_css_url=root + "/docs-assets/swagger-ui.css",
                               swagger_favicon_url=root + "/docs-assets/favicon-32x32.png")


@app.get("/docs/oauth2-redirect", include_in_schema=False)
async def swagger_ui_redirect() -> HTMLResponse:
    return get_swagger_ui_oauth2_redirect_html()


@app.get("/redoc", include_in_schema=False)
async def redoc(request: Request) -> HTMLResponse:
    root = request.scope.get("root_path", "")
    return get_redoc_html(openapi_url=root + app.openapi_url, title=f"{app.title} - API reference",
                          redoc_js_url=root + "/docs-assets/redoc.standalone.js",
                          redoc_favicon_url=root + "/docs-assets/favicon-32x32.png", with_google_fonts=False)

def cors_options(origins: list[str]) -> dict:
    """CORS is opt-in: only needed when a browser app (e.g. the web console on the Vite dev server,
    http://localhost:5173) calls the API from another origin. Behind a same-origin reverse proxy, leave
    api.cors_origins empty. No cookies are used (the admin token is a header): credentials stay off."""
    return dict(allow_origins=origins, allow_credentials=False,
                allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
                allow_headers=["Content-Type", "X-Admin-Token", "X-API-Key", "Accept", "Cache-Control", "Last-Event-ID"],
                expose_headers=["Retry-After", "Content-Disposition"],   # readable by the browser app
                max_age=3600)                                             # browsers cache the preflight 1 h


if get_settings().api.cors_origins:
    app.add_middleware(CORSMiddleware, **cors_options(get_settings().api.cors_origins))


@app.exception_handler(StoreUnavailable)
async def _store_unavailable(_req: Request, exc: StoreUnavailable):
    log.error("qdrant unavailable: %s", exc)
    return JSONResponse(status_code=503, content={"detail": "Qdrant unavailable, retry later"},
                        headers={"Retry-After": "5"})


@app.get("/health/live", tags=["health"])
def live():
    return {"status": "ok"}


@app.get("/health/ready", tags=["health"])
def ready():
    a = STATE.get("agent")
    if a is None:
        raise HTTPException(503, "loading")
    if not a.store.healthy():
        raise HTTPException(503, "Qdrant unreachable")
    return {"status": "ready", "version": __version__, "registry": a.state.version,
            "families": len(a.state.families), "references": a.state.ref_count,
            "embedder": a.embedder.name, "ocr": a.ocr.name, "vlm": bool(a.vlm and a.vlm.available),
            "runs_recorded": a.s.runs.enabled, "settings_overrides": bool(a.overrides)}


@app.get("/metrics", tags=["health"])
def metrics():
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)

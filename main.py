"""
main.py — FastAPI server for Autonomous AI Research System
"""

# ── OFFLINE FLAGS ──────────────────────────────────────────────────────────
import os
# os.environ["TRANSFORMERS_OFFLINE"] = "1"
# os.environ["HF_HUB_OFFLINE"] = "1"
# os.environ["HF_DATASETS_OFFLINE"] = "1"
# os.environ["HF_EVALUATE_OFFLINE"] = "1"
# os.environ["DATASETS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import asyncio
import logging
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

import json


# ── Platform modules ───────────────────────────────────────────────────────
from app.auth.routes import router as auth_router
from app.chat.routes import router as chat_router
from app.chat.stream import router as chat_stream_router
from app.usage.routes import router as usage_router
from app.admin.routes import router as admin_router

from app.auth.security import get_current_user
from app.auth.security import require_admin

from app.core.middleware import request_logger
from app.core.exceptions import global_exception_handler
from app.core.limits import limiter


# ── Monitoring (observability only — no business logic) ──────────────────
from monitoring.middleware import PrometheusMiddleware
from monitoring.health import router as monitoring_router
from monitoring.hooks import install_hooks


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)

log = logging.getLogger("Main")

_warmup_timings: dict = {}
_background_warmup_task = None

# Dedicated executor for background warmup (reranker, GraphAgent, Redis ping,
# LLM prime). Deliberately NOT the default asyncio executor: /query and
# /stream also dispatch onto the default executor (loop.run_in_executor(None,
# agent_pipeline, ...)), which is a small, shared pool. The LLM prime call in
# particular has no explicit timeout — if it ever hangs, it must not be able
# to permanently occupy a thread that would otherwise serve real requests.
# A single dedicated worker is all background warmup needs, since its steps
# already run sequentially inside warm_background().
_WARMUP_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bg-warmup")


# ── LIFESPAN ───────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):

    global _warmup_timings, _background_warmup_task

    # DB init
    log.info("Ensuring database tables exist...")

    try:

        from app.db.session import engine
        from app.db.base import Base
        from app.db import models  # noqa

        Base.metadata.create_all(bind=engine)

        log.info("Database tables ready.")

    except Exception as e:

        log.error(
            f"DB init failed: {e}"
        )

    # ── CRITICAL warmup (blocking) ──────────────────────────────────────
    # Only the components every request needs: FAISS index, id_map,
    # embedding model, BM25 (+ domain artifacts) — via ModelRegistry.
    # This is the only warmup phase allowed to delay accepting traffic.
    log.info(
        "Server starting — loading core retrieval engine..."
    )

    loop = asyncio.get_event_loop()

    from scripts.startup import warm_critical, warm_background

    critical_timings = (
        await loop.run_in_executor(
            None,
            warm_critical,
        )
    )

    _warmup_timings.update(critical_timings)

    log.info(
        "Core retrieval engine ready."
    )

    # ── Monitoring hooks (fail-open) ────────────────────────────────────
    try:

        install_hooks()

        log.info(
            "Monitoring hooks installed."
        )

    except Exception as _hook_exc:

        log.warning(
            "Monitoring hooks failed to install (non-fatal): %s",
            _hook_exc,
        )

    # ── BACKGROUND warmup (non-blocking) ────────────────────────────────
    # Reranker, GraphAgent, Redis connectivity, LLM connection prime — none
    # of these are required for a request to succeed (each already has its
    # own lazy-loading / fail-open behavior). Dispatched as a background
    # task so it runs concurrently with live traffic instead of delaying
    # server readiness. Results are merged into `_warmup_timings` as they
    # complete, so /health continues to expose the same fields — they just
    # populate progressively instead of all at once.
    async def _run_background_warmup():

        global _warmup_timings

        try:

            bg_timings = await loop.run_in_executor(
                _WARMUP_EXECUTOR,
                warm_background,
            )

            _warmup_timings.update(bg_timings)

            log.info(
                f"Background warmup complete: {bg_timings}"
            )

        except Exception as exc:

            log.warning(
                f"Background warmup failed (non-fatal): {exc}"
            )

    _background_warmup_task = asyncio.ensure_future(
        _run_background_warmup()
    )

    log.info(
        "Server ready — accepting traffic."
    )

    yield

    log.info(
        "Server shutting down."
    )

    if _background_warmup_task and not _background_warmup_task.done():
        _background_warmup_task.cancel()

    _WARMUP_EXECUTOR.shutdown(wait=False)


# ── APP ────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="ArXiv Vision RAG Agent",
    description=(
        "Perplexity-style academic research assistant."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi import _rate_limit_exceeded_handler

app.state.limiter = limiter

app.add_exception_handler(
    RateLimitExceeded,
    _rate_limit_exceeded_handler,
)

app.add_middleware(
    SlowAPIMiddleware
)


# ── MIDDLEWARE ─────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# Prometheus traffic + latency
app.add_middleware(
    PrometheusMiddleware
)

app.middleware("http")(
    request_logger
)

app.add_exception_handler(
    Exception,
    global_exception_handler,
)


# ── ROUTERS ────────────────────────────────────────────────────────────────
app.include_router(
    auth_router
)

app.include_router(
    chat_router
)

app.include_router(
    chat_stream_router
)

app.include_router(
    usage_router
)

app.include_router(
    admin_router
)

# Monitoring endpoints:
# /metrics
# /health
# /ready
app.include_router(
    monitoring_router
)


# ── CORE ROUTES ────────────────────────────────────────────────────────────
@app.get("/")
def root():

    return {

        "service": "ArXiv Vision RAG Agent",

        "status": "online",

        "version": "2.0.0",

    }


@app.get("/health")
async def health():

    return {

        "status": "ok",

        "warmup_done": bool(
            _warmup_timings
        ),

        "warmup_timings": (
            _warmup_timings
        ),
    }


@app.get("/ready")
async def ready(admin=Depends(require_admin),):

    from ai.retrieval_system import (
        get_registry,
    )

    reg = get_registry()

    return {

        "ready": reg._initialized,

        "reranker_loaded": (
            reg.reranker
            is not None
        ),

        "warmup_done": bool(
            _warmup_timings
        ),
    }


@app.get("/cache/stats")
async def cache_stats_endpoint(admin=Depends(require_admin),):

    from ai.cache import (
        cache_stats,
    )

    return cache_stats()


@app.get("/me")
def read_me(
    user=Depends(
        get_current_user
    )
):

    return {

        "id": str(
            user.id
        ),

        "email": user.email,

        "is_active": (
            user.is_active
        ),

        "is_admin": (
            user.is_admin
        ),
    }


@app.get("/stats")
def platform_stats(user = Depends(require_admin),):

    return {

        "cache": "Redis",

        "warmup_done": bool(
            _warmup_timings
        ),
    }


# ── DEV QUERY ENDPOINT ────────────────────────────────────────────────────
class QueryRequest(
    BaseModel
):
    query: str = Field(
        min_length=1,
        max_length=4000,
    )
    session_id: str | None = None


@limiter.limit("20/minute")
@app.post("/query")
async def query_endpoint(
    request: Request,
    req: QueryRequest
):

    query = (
        req.query.strip()
        if req.query
        else ""
    )

    if not query:

        return {

            "answer":
            "Please enter a valid question."

        }

    loop = (
        asyncio.get_event_loop()
    )

    from ai.agent import (
        agent_pipeline
    )

    result = (
        await loop.run_in_executor(
            None,
            agent_pipeline,
            query,
        )
    )

    return result.to_dict()


@limiter.limit("10/minute")
@app.get("/stream")
async def stream_endpoint(
    request: Request,
    q: str
):

    if not q.strip():

        raise HTTPException(
            status_code=400,
            detail="Empty query",
        )

    async def generator():

        yield (
            f"data: "
            f"{json.dumps({'type':'thinking'})}\n\n"
        )

        loop = (
            asyncio.get_event_loop()
        )

        from ai.agent import (
            agent_pipeline
        )

        future = (
            loop.run_in_executor(
                None,
                agent_pipeline,
                q.strip(),
            )
        )

        result = await future

        yield (
            f"data: "
            f"{json.dumps({'type':'done'})}\n\n"
        )

    return StreamingResponse(
        generator(),
        media_type="text/event-stream",
    )
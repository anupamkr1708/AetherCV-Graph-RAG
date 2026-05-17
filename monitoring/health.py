from __future__ import annotations

import logging
import os
import time
from typing import Any

from fastapi import APIRouter
from fastapi.responses import PlainTextResponse, JSONResponse

log = logging.getLogger("monitoring.health")

router = APIRouter(tags=["monitoring"])


# ── Prometheus text exposition ─────────────────────────────────────────────
try:
    from prometheus_client import (
        generate_latest,
        CONTENT_TYPE_LATEST,
    )

    _PROM_AVAILABLE = True

except ImportError:

    _PROM_AVAILABLE = False


# ────────────────────────────────────────────────────────────────────────────
# SUBSYSTEM CHECKS
# Never raise.
# Always fail-open.
# ────────────────────────────────────────────────────────────────────────────

def _check_redis() -> dict[str, Any]:

    t0 = time.perf_counter()

    try:

        redis_url = os.environ.get(
            "REDIS_URL",
            "redis://localhost:6379/0",
        )

        import redis as _redis

        client = _redis.from_url(
            redis_url,
            socket_connect_timeout=2,
            socket_timeout=2,
        )

        client.ping()

        return {
            "ok": True,
            "detail": "pong",
            "latency_ms": round(
                (time.perf_counter() - t0) * 1000,
                1,
            ),
        }

    except Exception as exc:

        return {
            "ok": False,
            "detail": str(exc)[:120],
            "latency_ms": round(
                (time.perf_counter() - t0) * 1000,
                1,
            ),
        }


def _check_embedding_model() -> dict[str, Any]:

    t0 = time.perf_counter()

    try:

        from ai.retrieval_system import get_registry

        reg = get_registry()

        loaded = (

            reg._initialized

            and

            getattr(
                reg,
                "embed_model",
                None,
            ) is not None
        )

        return {

            "ok": loaded,

            "detail": (
                "loaded"
                if loaded
                else "not initialised"
            ),

            "latency_ms": round(
                (
                    time.perf_counter()
                    - t0
                ) * 1000,
                1,
            ),
        }

    except Exception as exc:

        return {

            "ok": False,

            "detail": str(exc)[:120],

            "latency_ms": round(
                (
                    time.perf_counter()
                    - t0
                ) * 1000,
                1,
            ),
        }


def _check_reranker() -> dict[str, Any]:

    t0 = time.perf_counter()

    try:

        from ai.retrieval_system import get_registry

        reg = get_registry()

        loaded = (

            getattr(
                reg,
                "reranker",
                None,
            ) is not None
        )

        return {

            "ok": loaded,

            "detail": (
                "loaded"
                if loaded
                else "lazy (not yet warmed)"
            ),

            "latency_ms": round(
                (
                    time.perf_counter()
                    - t0
                ) * 1000,
                1,
            ),
        }

    except Exception as exc:

        return {

            "ok": False,

            "detail": str(exc)[:120],

            "latency_ms": round(
                (
                    time.perf_counter()
                    - t0
                ) * 1000,
                1,
            ),
        }


def _check_faiss() -> dict[str, Any]:

    t0 = time.perf_counter()

    try:

        from ai.retrieval_system import get_registry

        reg = get_registry()

        index = getattr(
            reg,
            "faiss_index",
            None,
        )

        loaded = (

            reg._initialized

            and

            index is not None
        )

        size = (

            index.ntotal
            if loaded
            else 0
        )

        return {

            "ok": loaded,

            "detail": (
                f"ntotal={size}"
                if loaded
                else "not initialised"
            ),

            "latency_ms": round(
                (
                    time.perf_counter()
                    - t0
                ) * 1000,
                1,
            ),
        }

    except Exception as exc:

        return {

            "ok": False,

            "detail": str(exc)[:120],

            "latency_ms": round(
                (
                    time.perf_counter()
                    - t0
                ) * 1000,
                1,
            ),
        }


def _check_graph_engine() -> dict[str, Any]:

    t0 = time.perf_counter()

    try:

        from ai.graph_agent import get_graph_agent

        ga = get_graph_agent()

        if ga is None:

            ready = False

            detail = "not initialised"

        else:

            ready = True

            detail = "available"

        return {

            "ok": ready,

            "detail": detail,

            "latency_ms": round(
                (
                    time.perf_counter()
                    - t0
                ) * 1000,
                1,
            ),
        }

    except Exception as exc:

        return {

            "ok": False,

            "detail": str(exc)[:120],

            "latency_ms": round(
                (
                    time.perf_counter()
                    - t0
                ) * 1000,
                1,
            ),
        }


# ────────────────────────────────────────────────────────────────────────────
# ENDPOINTS
# ────────────────────────────────────────────────────────────────────────────

@router.get(
    "/metrics",
    response_class=PlainTextResponse,
    include_in_schema=False,
)
async def metrics_endpoint():

    if not _PROM_AVAILABLE:

        return PlainTextResponse(
            "# prometheus_client not installed\n",
            status_code=200,
        )

    try:

        data = generate_latest()

        return PlainTextResponse(
            data,
            media_type=CONTENT_TYPE_LATEST,
        )

    except Exception as exc:

        log.error(
            "Metrics generation failed: %s",
            exc,
        )

        return PlainTextResponse(
            f"# error: {exc}\n",
            status_code=500,
        )


@router.get("/health")
async def health_endpoint():

    checks = {

        "redis": _check_redis(),

        "embedding_model": _check_embedding_model(),

        "reranker": _check_reranker(),

        "faiss_index": _check_faiss(),

        "graph_engine": _check_graph_engine(),
    }

    critical_ok = (

        checks["embedding_model"]["ok"]

        and

        checks["faiss_index"]["ok"]
    )

    overall = (

        "ok"
        if critical_ok
        else "degraded"
    )

    return JSONResponse(

        content={

            "status": overall,

            "checks": checks,
        },

        status_code=(
            200
            if critical_ok
            else 503
        ),
    )


@router.get("/ready")
async def ready_endpoint():

    checks = {

        "embedding_model": _check_embedding_model(),

        "faiss_index": _check_faiss(),

        "reranker": _check_reranker(),

        "graph_engine": _check_graph_engine(),
    }

    ready = (

        checks["embedding_model"]["ok"]

        and

        checks["faiss_index"]["ok"]

        and

        checks["reranker"]["ok"]
    )

    return JSONResponse(

        content={

            "ready": ready,

            "checks": checks,
        },

        status_code=(
            200
            if ready
            else 503
        ),
    )
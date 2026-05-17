"""
monitoring/middleware.py
─────────────────────────────────────────────────────────────────────────────
FastAPI ASGI middleware that instruments every HTTP request with Prometheus
traffic and latency metrics.
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import logging
import time
from typing import Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from monitoring.prometheus_metrics import (
    queries_total,
    successful_queries_total,
    failed_queries_total,
    query_latency_seconds,
    simple_queries_total,
    complex_queries_total,
    ood_queries_total,
)

log = logging.getLogger("monitoring.middleware")

# Paths that should never count as "queries"
_SKIP_PATHS = frozenset({"/metrics", "/health", "/ready", "/docs", "/openapi.json", "/favicon.ico"})


def _normalise_route(path: str) -> str:
    """
    Collapse numeric / UUID segments so Prometheus label cardinality stays bounded.
    e.g. /chat/conversations/123 → /chat/conversations/{id}
    """
    import re
    path = re.sub(r"/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", "/{uuid}", path)
    path = re.sub(r"/\d+", "/{id}", path)
    return path


class PrometheusMiddleware(BaseHTTPMiddleware):
    """
    Wraps every request to increment traffic counters and record latency.

    For query endpoints (/query, /chat/, /stream) it also:
      • Increments queries_total on entry.
      • Increments successful_queries_total / failed_queries_total on exit.
      • Observes query_latency_seconds with a normalised route label.

    Routing counters (simple / complex / ood) are populated separately by
    monitoring hooks inside agent.py (see monitoring/hooks.py).
    """

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        path = request.url.path

        if path in _SKIP_PATHS:
            return await call_next(request)

        is_query_path = path in {"/query", "/stream"} or path.startswith("/chat")
        route_label = f"http:{_normalise_route(path)}"

        if is_query_path:
            try:
                queries_total.inc()
            except Exception:
                pass

        start = time.perf_counter()
        status_code = 500
        try:
            response: Response = await call_next(request)
            status_code = response.status_code
            return response
        except Exception as exc:
            if is_query_path:
                try:
                    failed_queries_total.labels(error_type=type(exc).__name__).inc()
                except Exception:
                    pass
            raise
        finally:
            elapsed = time.perf_counter() - start
            try:
                query_latency_seconds.labels(route=route_label).observe(elapsed)
                if is_query_path:
                    if status_code < 400:
                        successful_queries_total.inc()
                    elif status_code >= 500:
                        failed_queries_total.labels(error_type=f"http_{status_code}").inc()
            except Exception:
                pass

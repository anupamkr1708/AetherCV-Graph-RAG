"""
monitoring/prometheus_metrics.py
─────────────────────────────────────────────────────────────────────────────
Single source-of-truth for every Prometheus metric in the ArXiv RAG stack.
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import logging
import os
from typing import Optional

log = logging.getLogger("monitoring.metrics")

# ── Optional import: prometheus_client may not be installed in dev ─────────
try:
    from prometheus_client import (
        Counter,
        Gauge,
        Histogram,
        CollectorRegistry,
        REGISTRY,
    )
    _PROM_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PROM_AVAILABLE = False
    log.warning("prometheus_client not installed — metrics are no-ops")


# ── Histogram buckets — configurable via env, sane defaults from spec ──────
def _buckets() -> list[float]:
    raw = os.environ.get("METRICS_LATENCY_BUCKETS", "1,2,5,10,20,30")
    try:
        return [float(x.strip()) for x in raw.split(",")]
    except ValueError:
        return [1.0, 2.0, 5.0, 10.0, 20.0, 30.0]


# ── Metric namespace — keep consistent across all exporters ────────────────
NS = os.environ.get("METRICS_NAMESPACE", "arxiv_rag")


def _counter(name: str, doc: str, labels: list[str] | None = None) -> object:
    if not _PROM_AVAILABLE:
        return _Noop()
    try:
        full = f"{NS}_{name}"
        return Counter(full, doc, labels or [])
    except Exception as exc:  # already registered on reload
        log.debug("Counter %s already registered (%s)", name, exc)
        return REGISTRY._names_to_collectors.get(f"{NS}_{name}_total", _Noop())


def _histogram(name: str, doc: str, labels: list[str] | None = None) -> object:
    if not _PROM_AVAILABLE:
        return _Noop()
    try:
        full = f"{NS}_{name}"
        return Histogram(full, doc, labels or [], buckets=_buckets())
    except Exception as exc:
        log.debug("Histogram %s already registered (%s)", name, exc)
        return REGISTRY._names_to_collectors.get(full, _Noop())


def _gauge(name: str, doc: str, labels: list[str] | None = None) -> object:
    if not _PROM_AVAILABLE:
        return _Noop()
    try:
        full = f"{NS}_{name}"
        return Gauge(full, doc, labels or [])
    except Exception as exc:
        log.debug("Gauge %s already registered (%s)", name, exc)
        return REGISTRY._names_to_collectors.get(full, _Noop())


# ─────────────────────────────────────────────────────────────────────────────
# NO-OP SHIM — used when prometheus_client is absent OR a metric fails to init
# ─────────────────────────────────────────────────────────────────────────────

class _Noop:
    """Silent drop-in when Prometheus is unavailable."""

    def labels(self, **_kw):  # noqa: ANN001
        return self

    def inc(self, _amount: float = 1) -> None:
        pass

    def observe(self, _value: float) -> None:
        pass

    def set(self, _value: float) -> None:
        pass

    def time(self):  # context manager shim
        import contextlib
        return contextlib.nullcontext()


# ═══════════════════════════════════════════════════════════════════════════
# TRAFFIC
# ═══════════════════════════════════════════════════════════════════════════

queries_total = _counter(
    "queries_total",
    "Total number of queries received by the agent pipeline.",
)

successful_queries_total = _counter(
    "successful_queries_total",
    "Queries that returned a grounded, non-error answer.",
)

failed_queries_total = _counter(
    "failed_queries_total",
    "Queries that raised an unhandled exception in the pipeline.",
    labels=["error_type"],
)

# ═══════════════════════════════════════════════════════════════════════════
# LATENCY
# ═══════════════════════════════════════════════════════════════════════════

query_latency_seconds = _histogram(
    "query_latency_seconds",
    "End-to-end query latency in seconds (agent_pipeline wall-clock).",
    labels=["route"],  # simple_rag | multi_step_agent | ood
)

# ═══════════════════════════════════════════════════════════════════════════
# CACHE
# ═══════════════════════════════════════════════════════════════════════════

cache_hits_total = _counter(
    "cache_hits_total",
    "Cache hits across all cache layers (L1 in-process + L2 Redis).",
    labels=["layer", "namespace"],  # layer: l1|l2  namespace: agent_out|ais_out|retrieval
)

cache_misses_total = _counter(
    "cache_misses_total",
    "Cache misses across all cache layers.",
    labels=["layer", "namespace"],
)

# ═══════════════════════════════════════════════════════════════════════════
# ROUTING
# ═══════════════════════════════════════════════════════════════════════════

simple_queries_total = _counter(
    "simple_queries_total",
    "Queries routed to simple_rag (low complexity score).",
)

complex_queries_total = _counter(
    "complex_queries_total",
    "Queries routed to multi_step_agent (high complexity score).",
)

ood_queries_total = _counter(
    "ood_queries_total",
    "Queries classified as out-of-domain (OOD) and short-circuited.",
)

# ═══════════════════════════════════════════════════════════════════════════
# RETRIEVAL
# ═══════════════════════════════════════════════════════════════════════════

retrieval_success_total = _counter(
    "retrieval_success_total",
    "retrieve_pipeline() calls that returned ≥1 chunk.",
    labels=["strategy"],  # definition_lookup | methodology_deep_dive | ...
)

retrieval_failure_total = _counter(
    "retrieval_failure_total",
    "retrieve_pipeline() calls that raised an exception.",
    labels=["error_type"],
)

empty_context_total = _counter(
    "empty_context_total",
    "retrieve_pipeline() calls that returned 0 chunks (topic gap).",
)

# ═══════════════════════════════════════════════════════════════════════════
# GRAPH
# ═══════════════════════════════════════════════════════════════════════════

graph_expansion_total = _counter(
    "graph_expansion_total",
    "GraphAgent.expand() calls that succeeded and returned ≥1 candidate.",
)

graph_failures_total = _counter(
    "graph_failures_total",
    "GraphAgent.expand() calls that raised an exception.",
    labels=["error_type"],
)

graph_timeout_total = _counter(
    "graph_timeout_total",
    "GraphAgent.expand() calls that exceeded the latency budget.",
)

# ═══════════════════════════════════════════════════════════════════════════
# AIS (Answer Intelligence System)
# ═══════════════════════════════════════════════════════════════════════════

grounded_answers_total = _counter(
    "grounded_answers_total",
    "AIS answers with is_grounded=True and verdict=pass.",
)

fallback_answers_total = _counter(
    "fallback_answers_total",
    "AIS answers that used general-knowledge fallback (is_grounded=False).",
)

hallucination_detected_total = _counter(
    "hallucination_detected_total",
    "AIS verifier detected hallucination_ratio > 0 in an answer.",
)

# ═══════════════════════════════════════════════════════════════════════════
# LLM
# ═══════════════════════════════════════════════════════════════════════════

llm_success_total = _counter(
    "llm_success_total",
    "call_llm() completions that returned a non-empty response.",
    labels=["model"],
)

llm_failure_total = _counter(
    "llm_failure_total",
    "call_llm() calls that raised an exception or returned empty.",
    labels=["model", "error_type"],
)

llm_timeout_total = _counter(
    "llm_timeout_total",
    "call_llm() calls that hit the request timeout.",
    labels=["model"],
)

llm_latency_seconds = _histogram(
    "llm_latency_seconds",
    "LLM call latency in seconds.",
    labels=["model"],
)

token_usage_total = _counter(
    "token_usage_total",
    "Total token consumption",
    labels=["type"],
)

active_users = _gauge(
    "active_users",
    "Active users today",
)

user_queries_total = _counter(
    "user_queries_total",
    "Queries by user",
    labels=["user"],
)

# ═══════════════════════════════════════════════════════════════════════════
# QUALITY
# ═══════════════════════════════════════════════════════════════════════════

confidence_score = _gauge(
    "confidence_score",
    "Most-recent verifier confidence score (0–1) for the last completed query.",
)

semantic_support = _gauge(
    "semantic_support",
    "Most-recent semantic support score (0–1) from the AIS verifier.",
)

# ─────────────────────────────────────────────────────────────────────────────
# CONVENIENCE HELPERS
# Callers import these instead of the raw metric objects so that all
# exception-swallowing lives in one place.
# ─────────────────────────────────────────────────────────────────────────────

def record_query_latency(seconds: float, route: str) -> None:
    try:
        query_latency_seconds.labels(route=route).observe(seconds)
    except Exception:
        pass


def record_cache_hit(layer: str, namespace: str) -> None:
    try:
        cache_hits_total.labels(layer=layer, namespace=namespace).inc()
    except Exception:
        pass


def record_cache_miss(layer: str, namespace: str) -> None:
    try:
        cache_misses_total.labels(layer=layer, namespace=namespace).inc()
    except Exception:
        pass


def record_llm_call(
    model: str,
    success: bool,
    latency: float,
    error_type: str = "unknown",
    timed_out: bool = False,
) -> None:
    try:
        llm_latency_seconds.labels(model=model).observe(latency)
        if timed_out:
            llm_timeout_total.labels(model=model).inc()
        elif success:
            llm_success_total.labels(model=model).inc()
        else:
            llm_failure_total.labels(model=model, error_type=error_type).inc()
    except Exception:
        pass

def record_tokens(prompt, completion, total=None):
    try:
        prompt = int(
            prompt or 0
        )

        completion = int(
            completion or 0
        )

        if total is None:
            total = prompt + completion
        else:
            total = int(
                total or 0
            )

        token_usage_total.labels(
            type="prompt"
        ).inc(prompt)

        token_usage_total.labels(
            type="completion"
        ).inc(completion)

        token_usage_total.labels(
            type="total"
        ).inc(total)

    except Exception:
        pass


def record_retrieval(
    strategy: str,
    chunk_count: int,
    error_type: Optional[str] = None,
) -> None:
    try:
        if error_type:
            retrieval_failure_total.labels(error_type=error_type).inc()
        elif chunk_count == 0:
            empty_context_total.inc()
        else:
            retrieval_success_total.labels(strategy=strategy).inc()
    except Exception:
        pass


def record_graph(success: bool, timed_out: bool = False, error_type: str = "unknown") -> None:
    try:
        if timed_out:
            graph_timeout_total.inc()
        elif success:
            graph_expansion_total.inc()
        else:
            graph_failures_total.labels(error_type=error_type).inc()
    except Exception:
        pass


def record_ais_output(
    is_grounded: bool,
    hallucination_ratio: float,
    confidence: float,
    semantic: float,
) -> None:
    try:
        if is_grounded:
            grounded_answers_total.inc()
        else:
            fallback_answers_total.inc()

        if hallucination_ratio > 0.0:
            hallucination_detected_total.inc()

        confidence_score.set(confidence)
        semantic_support.set(semantic)
    except Exception:
        pass

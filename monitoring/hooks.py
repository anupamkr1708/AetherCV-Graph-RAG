"""
monitoring/hooks.py
─────────────────────────────────────────────────────────────────────────────
Instrumentation hooks that wrap existing pipeline functions via patch calls
made at import time in main.py.  
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import functools
import logging
import time
from typing import Any, Callable

log = logging.getLogger("monitoring.hooks")

# ── lazy import so hooks.py is importable even without prometheus_client ───
from monitoring.prometheus_metrics import (
    queries_total,
    successful_queries_total,
    failed_queries_total,
    simple_queries_total,
    complex_queries_total,
    ood_queries_total,
    retrieval_success_total,
    retrieval_failure_total,
    empty_context_total,
    graph_expansion_total,
    graph_failures_total,
    graph_timeout_total,
    grounded_answers_total,
    fallback_answers_total,
    hallucination_detected_total,
    llm_success_total,
    llm_failure_total,
    llm_timeout_total,
    llm_latency_seconds,
    confidence_score,
    semantic_support,
    cache_hits_total,
    cache_misses_total,
    record_query_latency,
    record_ais_output,
    record_retrieval,
    record_graph,
    record_llm_call,
    record_cache_hit,
    record_cache_miss,
)

_installed = False


# ─────────────────────────────────────────────────────────────────────────────
# HOOK FACTORIES
# ─────────────────────────────────────────────────────────────────────────────

def _wrap_agent_pipeline(original: Callable) -> Callable:
    """
    Wraps agent.agent_pipeline to record:

      • query_latency_seconds (with route label)
      • simple_queries_total
      • complex_queries_total
      • ood_queries_total

    NOTE:
    Traffic counters:

      • queries_total
      • successful_queries_total
      • failed_queries_total

    are owned exclusively by HTTP middleware
    to avoid double-counting.
    """

    @functools.wraps(original)
    def wrapper(query: str, *args, **kwargs):

        t0 = time.perf_counter()

        try:

            result = original(
                query,
                *args,
                **kwargs,
            )

        except Exception as exc:

            try:

                record_query_latency(
                    time.perf_counter() - t0,
                    route="error",
                )

            except Exception:
                pass

            raise

        try:

            route = getattr(
                result,
                "mode",
                "unknown",
            )

            record_query_latency(
                time.perf_counter() - t0,
                route=route,
            )

            if route == "simple_rag":

                simple_queries_total.inc()

            elif route == "multi_step_agent":

                complex_queries_total.inc()

            elif route in ("ood", "out_of_domain"):

                ood_queries_total.inc()

        except Exception:

            pass

        return result

    return wrapper

def _wrap_retrieve_pipeline(original: Callable) -> Callable:
    """
    Wraps retrieval_system.retrieve_pipeline to record retrieval metrics.
    """
    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        strategy = kwargs.get("strategy", "unknown")
        try:
            result = original(*args, **kwargs)
        except Exception as exc:
            try:
                record_retrieval(strategy=strategy, chunk_count=0, error_type=type(exc).__name__)
            except Exception:
                pass
            raise

        try:
            chunks = getattr(result, "chunks", None) or []
            record_retrieval(strategy=strategy, chunk_count=len(chunks))
        except Exception:
            pass

        return result

    return wrapper


def _wrap_graph_expand(original: Callable) -> Callable:
    """
    Wraps GraphAgent.expand to record graph expansion metrics.
    The latency budget check is already inside graph_agent.py;
    we detect timeout via the returned candidate count vs seed count.
    """
    @functools.wraps(original)
    def wrapper(self, *args, **kwargs):
        try:
            result = original(self, *args, **kwargs)
        except Exception as exc:
            try:
                record_graph(success=False, error_type=type(exc).__name__)
            except Exception:
                pass
            raise

        try:
            candidates = result if isinstance(result, list) else []
            timed_out = getattr(self, "_last_expansion_timed_out", False)
            record_graph(success=bool(candidates), timed_out=timed_out)
        except Exception:
            pass

        return result

    return wrapper


def _wrap_answer_pipeline(original: Callable) -> Callable:
    """
    Wraps ais.answer_pipeline_json to record AIS output metrics.

    FIX:
    Supports both:

      1. Old dict-based returns
      2. Current AISOutput dataclass returns

    No business logic changed.
    Only monitoring extraction logic updated.
    """

    @functools.wraps(original)
    def wrapper(*args, **kwargs):

        try:
            result = original(*args, **kwargs)

        except Exception as exc:

            try:
                failed_queries_total.labels(
                    error_type=type(exc).__name__
                ).inc()
            except Exception:
                pass

            raise

        try:

            # ─────────────────────────────
            # BACKWARD COMPATIBILITY
            # dict return support
            # ─────────────────────────────
            if isinstance(result, dict):

                conf = result.get(
                    "confidence",
                    0.0,
                )

                sem = result.get(
                    "semantic_support",
                    0.0,
                )

                grnd = result.get(
                    "is_grounded",
                    False,
                )

                h_rat = result.get(
                    "hallucination_ratio",
                    0.0,
                )

            # ─────────────────────────────
            # CURRENT AISOutput support
            # ─────────────────────────────
            else:

                conf = getattr(
                    result,
                    "confidence",
                    0.0,
                )

                sem = getattr(
                    result,
                    "semantic_support",
                    0.0,
                )

                grnd = getattr(
                    result,
                    "is_grounded",
                    False,
                )

                h_rat = getattr(
                    result,
                    "hallucination_ratio",
                    0.0,
                )

            record_ais_output(
                is_grounded=grnd,
                hallucination_ratio=h_rat,
                confidence=conf,
                semantic=sem,
            )

        except Exception:
            pass

        return result

    return wrapper

def _wrap_call_llm(original: Callable) -> Callable:
    """
    Wraps llm_utils.call_llm to record LLM success/failure/latency.
    """
    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        model = kwargs.get("model", "unknown")
        if not model and args:
            model = "unknown"

        t0 = time.perf_counter()
        try:
            result = original(*args, **kwargs)
            elapsed = time.perf_counter() - t0
            success = bool(result and str(result).strip())
            record_llm_call(model=str(model), success=success, latency=elapsed)
            return result
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            is_timeout = "timeout" in str(exc).lower() or "timed out" in str(exc).lower()
            record_llm_call(
                model=str(model),
                success=False,
                latency=elapsed,
                error_type=type(exc).__name__,
                timed_out=is_timeout,
            )
            raise

    return wrapper


def _wrap_cache_get(original: Callable, namespace: str) -> Callable:
    """
    Wraps cache.get_cache to record L2 cache hits/misses.
    """
    @functools.wraps(original)
    def wrapper(ns: str, key: str, *args, **kwargs):
        result = original(ns, key, *args, **kwargs)
        try:
            if result is not None:
                record_cache_hit(layer="l2", namespace=ns)
            else:
                record_cache_miss(layer="l2", namespace=ns)
        except Exception:
            pass
        return result

    return wrapper


# ─────────────────────────────────────────────────────────────────────────────
# INSTALLER
# ─────────────────────────────────────────────────────────────────────────────

def install_hooks() -> None:
    """
    Monkey-patches module-level functions with instrumented wrappers.
    Safe to call multiple times (idempotent via _installed flag).
    Must be called AFTER warm_all() so all modules are imported.
    """
    global _installed
    if _installed:
        log.debug("Monitoring hooks already installed — skipping")
        return

    errors: list[str] = []

    # ── agent.agent_pipeline ───────────────────────────────────────────────
    try:
        from ai import agent as _agent_mod
        _agent_mod.agent_pipeline = _wrap_agent_pipeline(_agent_mod.agent_pipeline)
        log.info("Hook installed: agent.agent_pipeline")
    except Exception as exc:
        errors.append(f"agent_pipeline: {exc}")

    # Modules that imported agent_pipeline before hook installation keep a
    # direct function reference. Sync the alias so chat traffic is observed too.
    try:
        from ai import agent as _agent_mod
        from app.chat import service as _chat_service_mod
        _chat_service_mod.agent_pipeline = _agent_mod.agent_pipeline
        log.info("Hook alias synced: chat.service.agent_pipeline")
    except Exception as exc:
        errors.append(f"chat.service.agent_pipeline: {exc}")

    # ── retrieval_system.retrieve_pipeline ────────────────────────────────
    try:
        from ai import retrieval_system as _rs_mod
        _rs_mod.retrieve_pipeline = _wrap_retrieve_pipeline(_rs_mod.retrieve_pipeline)
        log.info("Hook installed: retrieval_system.retrieve_pipeline")
    except Exception as exc:
        errors.append(f"retrieve_pipeline: {exc}")

    # ── graph_agent.GraphAgent.expand ─────────────────────────────────────
    try:
        from ai.graph_agent import GraphAgent
        GraphAgent.expand = _wrap_graph_expand(GraphAgent.expand)
        log.info("Hook installed: GraphAgent.expand")
    except Exception as exc:
        errors.append(f"GraphAgent.expand: {exc}")

    # ── ais.answer_pipeline_json ──────────────────────────────────────────
    try:
        from ai import ais as _ais_mod
        _ais_mod.answer_pipeline_json = _wrap_answer_pipeline(_ais_mod.answer_pipeline_json)
        log.info("Hook installed: ais.answer_pipeline_json")
    except Exception as exc:
        errors.append(f"answer_pipeline_json: {exc}")

    # agent.py imports answer_pipeline_json directly, so patch that alias too.
    try:
        from ai import agent as _agent_mod
        from ai import ais as _ais_mod
        from app.chat import service as _chat_service_mod
        _agent_mod.answer_pipeline_json = _ais_mod.answer_pipeline_json
        _chat_service_mod.answer_pipeline_json = _ais_mod.answer_pipeline_json
        log.info("Hook alias synced: agent.answer_pipeline_json, chat.service.answer_pipeline_json")
    except Exception as exc:
        errors.append(f"agent.answer_pipeline_json: {exc}")

    # ── llm_utils.call_llm ────────────────────────────────────────────────
    try:
        from ai import llm_utils as _llm_mod
        _llm_mod.call_llm = _wrap_call_llm(_llm_mod.call_llm)
        log.info("Hook installed: llm_utils.call_llm")
    except Exception as exc:
        errors.append(f"call_llm: {exc}")

    # agent.py and ais.py import call_llm directly; sync aliases to avoid
    # bypassing the wrapped LLM metrics path.
    try:
        from ai import agent as _agent_mod
        from ai import ais as _ais_mod
        from ai import llm_utils as _llm_mod
        _agent_mod.call_llm = _llm_mod.call_llm
        _ais_mod.call_llm = _llm_mod.call_llm
        log.info("Hook aliases synced: agent.call_llm, ais.call_llm")
    except Exception as exc:
        errors.append(f"call_llm aliases: {exc}")

    # ── cache.get_cache ───────────────────────────────────────────────────
    try:
        from ai import cache as _cache_mod
        _cache_mod.get_cache = _wrap_cache_get(_cache_mod.get_cache, namespace="redis")
        log.info("Hook installed: cache.get_cache")
    except Exception as exc:
        errors.append(f"cache.get_cache: {exc}")

    if errors:
        log.warning("Some hooks failed to install (non-fatal): %s", "; ".join(errors))
    else:
        log.info("All monitoring hooks installed successfully")

    _installed = True

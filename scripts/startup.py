"""
startup.py — Single-pass model warmup for FastAPI lifespan.
All blocking loads happen here, before the server accepts any traffic.
"""
import logging
import time

log = logging.getLogger("Startup")


def warm_all() -> dict:
    """
    Loads all models in correct dependency order.
    Safe to call multiple times (idempotent via singletons).
    Returns timing dict for /health endpoint.
    """
    timings = {}

    # 1. ModelRegistry (FAISS + embed model + BM25) — ~10s
    t0 = time.perf_counter()
    from ai.retrieval_system import get_registry
    registry = get_registry()
    registry.warmup()
    timings["registry_s"] = round(time.perf_counter() - t0, 2)
    log.info(f"[Startup] ModelRegistry ready in {timings['registry_s']}s")

    # 2. Reranker (CrossEncoder) — ~4s — force NOW, not on first complex query
    t0 = time.perf_counter()
    try:
        registry.get_reranker()
        timings["reranker_s"] = round(time.perf_counter() - t0, 2)
        log.info(f"[Startup] Reranker ready in {timings['reranker_s']}s")
    except Exception as e:
        log.warning(f"[Startup] Reranker load failed (non-fatal): {e}")
        timings["reranker_s"] = -1

    # 3. GraphAgent singleton — ~0.5s
    t0 = time.perf_counter()
    try:
        from ai.graph_agent import get_graph_agent
        agent = get_graph_agent()
        timings["graph_s"] = round(time.perf_counter() - t0, 2)
        log.info(f"[Startup] GraphAgent ready in {timings['graph_s']}s | enabled={agent._enabled}")
    except Exception as e:
        log.warning(f"[Startup] GraphAgent load failed (non-fatal): {e}")
        timings["graph_s"] = -1

    # 4. Redis connection check
    t0 = time.perf_counter()
    try:
        from ai.cache import ping_cache
        ok = ping_cache()
        timings["redis_s"] = round(time.perf_counter() - t0, 2)
        log.info(f"[Startup] Redis {'connected' if ok else 'unavailable (cache disabled)'}")
    except Exception as e:
        log.warning(f"[Startup] Redis check failed: {e}")
        timings["redis_s"] = -1

    # 5. LLM connection prime (Groq cold-start on first HTTP call)
    t0 = time.perf_counter()
    try:
        from ai.llm_utils import call_llm
        call_llm("ping", max_tokens=3)
        timings["llm_s"] = round(time.perf_counter() - t0, 2)
        log.info(f"[Startup] LLM connection primed in {timings['llm_s']}s")
    except Exception as e:
        log.warning(f"[Startup] LLM prime failed (non-fatal): {e}")
        timings["llm_s"] = -1

    total = sum(v for v in timings.values() if v >= 0)
    log.info(f"[Startup] All systems ready | total={total:.1f}s | timings={timings}")
    return timings
"""
startup.py — Tiered model warmup for FastAPI lifespan.

Two phases, split along "required for every request" vs "optional / lazy":

  warm_critical()    — FAISS index, id_map, embedding model, BM25, domain
                        artifacts. These are loaded once via ModelRegistry
                        and are needed for EVERY retrieval call. Blocking —
                        call this before the server accepts traffic.

  warm_background()  — GraphAgent, Redis connectivity check, LLM (Groq)
                        connection prime, plus a query-embedding cache
                        pre-warm. None of these are required for a request
                        to succeed (all of them are already lazily-loaded /
                        fail-open inside ai.retrieval_system and
                        ai.graph_agent). Safe to run AFTER the server has
                        already started accepting traffic.

                        NOTE: this deliberately does NOT force-load the
                        CrossEncoder reranker. It used to (via
                        ModelRegistry.warmup()), which guaranteed a
                        ~1.1-1.5GB allocation on every single restart —
                        fatal on memory-constrained deployments (see the
                        OOM/502 incident report). The reranker now loads
                        purely on first real demand, or never at all if
                        AGENT_SKIP_RERANKER=1 is set.

warm_all() is kept as a thin convenience wrapper (critical + background, in
sequence) for any caller that wants the previous fully-synchronous,
all-in-one behavior (e.g. a CLI script or a test harness that imports this
module directly, outside of the FastAPI app). The FastAPI lifespan in
main.py now calls warm_critical() / warm_background() directly, so that
only the critical phase blocks traffic — see main.py for the scheduling
change.

No retrieval logic, scoring, ranking, thresholds, prompts, or cache
behavior is touched by this file. The only thing that changes is *when*
each already-existing, already-lazy component gets triggered.
"""
import logging
import time

log = logging.getLogger("Startup")


def warm_critical() -> dict:
    """
    Loads only what every request needs: FAISS index, id_map, embedding
    model, BM25, and domain artifacts — all handled by
    ModelRegistry.initialize() (unchanged), invoked via get_registry().

    Deliberately does NOT call ModelRegistry.warmup() here — that method
    also loads the CrossEncoder reranker, which is optional per-request.
    The reranker warmup now happens in warm_background() instead, so it
    can no longer add latency to the blocking startup path.

    Safe to call multiple times (idempotent — ModelRegistry.initialize()
    is itself idempotent via its internal `_initialized` flag, unchanged).

    Returns a timings dict for the /health endpoint.
    """
    timings = {}

    t0 = time.perf_counter()
    from ai.retrieval_system import get_registry
    get_registry()  # triggers ModelRegistry.initialize() exactly once
    timings["registry_s"] = round(time.perf_counter() - t0, 2)
    log.info(
        f"[Startup] Core retrieval engine ready in {timings['registry_s']}s "
        f"(FAISS + embedding model + BM25 + domain artifacts)"
    )

    return timings


def warm_background() -> dict:
    """
    Loads everything that is optional on a per-request basis. Every one of
    these already has its own lazy-loading and fail-open behavior in
    ai.retrieval_system / ai.graph_agent / ai.cache / ai.llm_utils — this
    function simply *triggers* that existing lazy loading eagerly, in the
    background, so that the first real request that happens to need one
    of these doesn't have to pay the cold-load cost itself. If any step
    fails, it is logged and skipped exactly as before (fail-open,
    unchanged); nothing here can take the server down since it now runs
    after traffic is already being accepted.

    Intended to be scheduled as a background task from the FastAPI
    lifespan, AFTER warm_critical() has already let the server start
    accepting traffic. Safe to call multiple times for the same reasons
    as warm_critical() (every step it calls is itself idempotent).

    Returns a timings dict for the /health endpoint.
    """
    timings = {}

    from ai.retrieval_system import get_registry
    registry = get_registry()  # already initialized by warm_critical(); no-op here

    # 1. Sample-query embedding cache pre-warm. Uses the already-resident
    #    embed model — NOT the reranker. registry.warmup() used to also
    #    force-load the CrossEncoder here; that call was removed (see
    #    ai/retrieval_system.py's ModelRegistry.warmup() and the OOM/502
    #    incident report) because it guaranteed a ~1.1-1.5GB allocation on
    #    every single restart, which is fatal on memory-constrained
    #    deployments. The reranker now loads only on first real demand from
    #    an actual complex+low-confidence query, or never if
    #    AGENT_SKIP_RERANKER=1 is set.
    t0 = time.perf_counter()
    try:
        registry.warmup()
        timings["sample_embed_s"] = round(time.perf_counter() - t0, 2)
        log.info(f"[Startup] Sample query cache warm in {timings['sample_embed_s']}s (background)")
    except Exception as e:
        log.warning(f"[Startup] Sample query warmup failed (non-fatal): {e}")
        timings["sample_embed_s"] = -1

    # 2. GraphAgent singleton
    t0 = time.perf_counter()
    try:
        from ai.graph_agent import get_graph_agent
        agent = get_graph_agent()
        timings["graph_s"] = round(time.perf_counter() - t0, 2)
        log.info(f"[Startup] GraphAgent ready in {timings['graph_s']}s (background) | enabled={agent._enabled}")
    except Exception as e:
        log.warning(f"[Startup] GraphAgent load failed (non-fatal): {e}")
        timings["graph_s"] = -1

    # 3. Redis connection check
    t0 = time.perf_counter()
    try:
        from ai.cache import ping_cache
        ok = ping_cache()
        timings["redis_s"] = round(time.perf_counter() - t0, 2)
        log.info(f"[Startup] Redis {'connected' if ok else 'unavailable (cache disabled)'} (background)")
    except Exception as e:
        log.warning(f"[Startup] Redis check failed: {e}")
        timings["redis_s"] = -1

    # 4. LLM connection prime (Groq cold-start on first HTTP call)
    t0 = time.perf_counter()
    try:
        from ai.llm_utils import call_llm
        call_llm("ping", max_tokens=3)
        timings["llm_s"] = round(time.perf_counter() - t0, 2)
        log.info(f"[Startup] LLM connection primed in {timings['llm_s']}s (background)")
    except Exception as e:
        log.warning(f"[Startup] LLM prime failed (non-fatal): {e}")
        timings["llm_s"] = -1

    total = sum(v for v in timings.values() if v >= 0)
    log.info(f"[Startup] Background warmup complete | total={total:.1f}s | timings={timings}")
    return timings


def warm_all() -> dict:
    """
    Convenience wrapper: runs both phases synchronously, in order, exactly
    like the previous single-function warm_all() did. Preserved for any
    caller outside the FastAPI lifespan (CLI scripts, notebooks, tests)
    that wants the old fully-blocking, all-in-one warmup.

    The FastAPI app itself no longer calls this function directly — see
    main.py's lifespan, which calls warm_critical() (blocking) and then
    schedules warm_background() as a non-blocking background task so only
    the critical phase delays "ready to serve traffic".
    """
    timings = warm_critical()
    timings.update(warm_background())
    return timings
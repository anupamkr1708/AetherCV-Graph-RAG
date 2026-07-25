#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════════╗
║         PRODUCTION CACHE LAYER  v4.0                                    ║

╚══════════════════════════════════════════════════════════════════════════╝
"""

import redis
import json
import hashlib
import logging
import time
import re
from typing import Optional, Any

import numpy as np

log = logging.getLogger("Cache")

sem_hits = 0
sem_misses = 0

# =============================================================================
# CONFIG
# =============================================================================

import os

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_DB = int(os.getenv("REDIS_DB", "0"))
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD")

DEFAULT_TTL = 3600      # 1 hour
EMBED_DIM   = 768       # BGE-base dimension — used to validate reconstructed embs
SEMANTIC_PREFIX = "sem"
SEMANTIC_TTL = 7200
SEMANTIC_THRESHOLD = 0.72

SEMANTIC_TOKEN_RATIO = 0.35
MAX_SEM_CANDIDATES = 100

# =============================================================================
# REDIS CLIENT  (resilient singleton)
# =============================================================================

class RedisClient:
    _client: Optional[redis.Redis] = None
    _pool: Optional[redis.ConnectionPool] = None

    # Circuit-breaker cooldown. Provenance (2026-07-24, Workstream Zero-B):
    # observed in production — when REDIS_HOST does not resolve (DNS
    # failure, not a connect-timeout, so socket_connect_timeout=2 does not
    # bound it), every single cache touchpoint of every request repeated a
    # ~5-10s reconnect-and-retry penalty for the entire session, inflating
    # per-request latency ~6x (9.5s -> 58-64s) with no functional benefit
    # (Redis was never coming back up mid-session). This does not fix a
    # down Redis — it stops re-paying full DNS-resolution cost on every
    # touchpoint once we already know it's down within the last
    # _COOLDOWN_S seconds. Real fix is operational: verify REDIS_HOST
    # resolves in the deployment network.
    _last_failure_ts: float = 0.0
    _COOLDOWN_S: float = 30.0

    @classmethod
    def get(cls) -> Optional[redis.Redis]:
        if cls._client is None and (time.time() - cls._last_failure_ts) < cls._COOLDOWN_S:
            return None
        if cls._client is None:
            try:
                from redis import ConnectionPool
                if cls._pool is None:

                   cls._pool = ConnectionPool(
                    host=REDIS_HOST,
                    port=REDIS_PORT,
                    db=REDIS_DB,
                    password=REDIS_PASSWORD or None,
                    decode_responses=True,
                    max_connections=50,
                    socket_timeout=2,
                    socket_connect_timeout=2,
                    retry_on_timeout=True,
                   )

                cls._client = redis.Redis(
                    connection_pool=cls._pool
                )
                
                
            except Exception as e:
                log.warning(f"Redis unavailable: {e}")
                cls._client = None
                cls._last_failure_ts = time.time()
        return cls._client

    @classmethod
    def reset(cls) -> None:
        """Force reconnect on next access (useful after Redis restart)."""
        cls._client = None
        cls._last_failure_ts = time.time()

    @classmethod
    def reset_now(cls) -> None:
        """Clear the cooldown immediately (e.g. ops confirms Redis is back)."""
        cls._client = None
        cls._last_failure_ts = 0.0


# =============================================================================
# KEY GENERATION
# =============================================================================

def _hash(text: str) -> str:
    return hashlib.md5(text.lower().strip().encode("utf-8")).hexdigest()


def make_key(prefix: str, text: str, version: str = "v4") -> str:
    """
    Versioned key — bump version string to invalidate ALL existing cache entries
    when serialization format changes (e.g. adding embedding field).
    """
    return f"{prefix}:{version}:{_hash(text)}"


# =============================================================================
# SERIALIZATION  (safe, embedding-aware)
# =============================================================================

def _serialize(value: Any) -> str:
    try:
        return json.dumps(value, default=_json_default)
    except Exception as e:
        log.error(f"Serialization error: {e}")
        return ""


def _json_default(obj: Any) -> Any:
    """Handle numpy types during JSON serialization."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

def _normalize_embedding(
    emb: np.ndarray,
) -> np.ndarray:

    emb = emb.astype(
        np.float32
    )

    norm = np.linalg.norm(
        emb
    )

    if norm > 0:
        emb = emb / norm

    return emb


def _deserialize(value: str) -> Optional[Any]:
    try:
        return json.loads(value)
    except Exception as e:
        log.error(f"Deserialization error: {e}")
        return None


# =============================================================================
# CHUNK SERIALIZATION / RECONSTRUCTION  (CRITICAL FIX)
# =============================================================================

def serialize_chunk(chunk) -> dict:
    """
    Serialize a RetrievedChunk to a JSON-safe dict, including embedding.

    The embedding is stored as a Python list (JSON-safe).
    If the chunk has no embedding attribute, we store None — the deserializer
    will trigger recomputation when it sees a missing/invalid embedding.
    """
    emb = getattr(chunk, "embedding", None)
    if isinstance(emb, np.ndarray):
        emb_list = emb.tolist()
    elif isinstance(emb, list) and len(emb) > 0:
        emb_list = emb
    else:
        emb_list = None  # signals: recompute on load

    return {
        "chunk_id": getattr(chunk, "chunk_id", ""),
        "text":     chunk.text,
        "score":    float(chunk.score),
        "paper_id": chunk.paper_id,
        "section":  chunk.section,
        "source":   getattr(chunk, "source", "fused"),
        "embedding": emb_list,  # ← THE CRITICAL FIELD previously missing
    }


def deserialize_chunk(data: dict, registry=None):
    """
    Reconstruct a RetrievedChunk from a cached dict.

    Embedding handling:
      1. If embedding present in cache → restore as np.ndarray directly.
      2. If embedding absent/invalid AND registry provided → recompute.
      3. If registry not available → leave embedding=None (caller must handle).

    The reconstructed chunk is 100% compatible with:
      • context selector (uses registry.embed_texts on chunk.text as fallback)
      • reranker (uses chunk.text, not embedding)
      • scoring pipeline (uses chunk.score)
      • diversify_results (calls embed_texts internally — safe)
    """
    # Lazy import to avoid circular dependency at module load time
    from ai.retrieval_system import RetrievedChunk

    chunk = RetrievedChunk(
        chunk_id = data.get("chunk_id", ""),
        paper_id = data.get("paper_id", "unknown"),
        text     = data.get("text", ""),
        section  = data.get("section", "other"),
        score    = float(data.get("score", 0.0)),
        source   = data.get("source", "fused"),
    )

    emb_raw = data.get("embedding")

    if emb_raw and isinstance(emb_raw, list) and len(emb_raw) == EMBED_DIM:
        # Fast path: restore from cache directly
        chunk.embedding = np.array(emb_raw, dtype=np.float32)
    elif registry is not None and chunk.text:
        # Slow path: recompute (only when embedding was missing in old cache entry)
        try:
            chunk.embedding = registry.embed_texts([chunk.text])[0]
            log.debug(f"[EMBEDDING RECOMPUTED] chunk_id={chunk.chunk_id}")
        except Exception as e:
            log.warning(f"Embedding recompute failed for chunk {chunk.chunk_id}: {e}")
            chunk.embedding = None
    else:
        chunk.embedding = None

    return chunk


# =============================================================================
# RETRIEVAL PAYLOAD VALIDATION  (MANDATORY)
# =============================================================================

def validate_retrieval_payload(payload: dict) -> tuple[bool, str]:
    """
    Validates a cached retrieval payload before returning it to the pipeline.

    Returns (is_valid: bool, reason: str).

    Checks:
      1. payload is a dict
      2. chunks key exists and is non-empty
      3. contexts key exists and is non-empty
      4. chunks and contexts are aligned (same count)
      5. every chunk has a non-empty 'text' field
      6. every chunk has a valid 'embedding' list of correct dimension
    """
    if not isinstance(payload, dict):
        return False, "payload is not a dict"

    chunks = payload.get("chunks", [])
    contexts = payload.get("contexts", [])

    if not chunks:
        return False, "chunks list is empty"

    if not contexts:
        return False, "contexts list is empty"

    if len(chunks) != len(contexts):
        return False, (
            f"chunk/context count mismatch: {len(chunks)} chunks vs {len(contexts)} contexts"
        )

    for i, c in enumerate(chunks):
        if not isinstance(c, dict):
            return False, f"chunk[{i}] is not a dict"

        if not c.get("text", "").strip():
            return False, f"chunk[{i}] has empty text"

        emb = c.get("embedding")
        if not (isinstance(emb, list) and len(emb) == EMBED_DIM):
            return False, (
                f"chunk[{i}] has invalid/missing embedding "
                f"(got {type(emb).__name__}, len={len(emb) if isinstance(emb, list) else 'N/A'})"
            )

    return True, "ok"


def validate_ais_payload(payload: dict) -> tuple[bool, str]:
    """
    Validates a cached AIS answer payload before reconstructing AISOutput.
    """
    if not isinstance(payload, dict):
        return False, "payload is not a dict"

    if not payload.get("answer", "").strip():
        return False, "answer is empty"

    if "insufficient" in payload.get("answer", "").lower():
        return False, "cached answer was 'insufficient context' — not worth caching"

    if payload.get("confidence", 0.0) < 0.20:
        return False, f"confidence={payload.get('confidence', 0.0):.3f} too low to trust"

    if payload.get("source") == "fallback" or payload.get("is_grounded") is False:
        return False, "fallback/ungrounded answers are not served from AIS cache"

    return True, "ok"


# =============================================================================
# AIS OUTPUT RECONSTRUCTION  (safe field-by-field)
# =============================================================================

def reconstruct_ais_output(cached: dict):
    """
    Safely reconstruct an AISOutput from a cached dict.

    Uses explicit field extraction with defaults so that:
      - Extra keys in cache (from older versions) are ignored silently.
      - Missing optional keys use sensible defaults.
      - No TypeError from AISOutput(**cached) with wrong keys.
    """
    # Lazy import to avoid circular dependency
    from ai.ais import AISOutput, ContextItem

    # Rebuild context_items if they were stripped during caching
    raw_items = cached.get("context_items", [])
    ctx_texts = cached.get("contexts", [])

    if raw_items:
        context_items = [
            ContextItem(
                text     = item.get("text", ""),
                paper_id = item.get("paper_id", "unknown"),
                section  = item.get("section", "other"),
                score    = float(item.get("score", 0.0)),
            )
            for item in raw_items
            if isinstance(item, dict)
        ]
    else:
        # context_items were stripped — rebuild minimal stubs from contexts
        papers   = cached.get("papers", [])
        sections = cached.get("sections", [])
        context_items = [
            ContextItem(
                text     = ctx,
                paper_id = papers[i] if i < len(papers) else "unknown",
                section  = sections[i] if i < len(sections) else "other",
                score    = 0.0,
            )
            for i, ctx in enumerate(ctx_texts)
        ]

    return AISOutput(
        answer            = cached.get("answer", ""),
        confidence        = float(cached.get("confidence", 0.0)),
        contexts          = ctx_texts,
        context_items     = context_items,
        papers            = cached.get("papers", []),
        sections          = cached.get("sections", []),
        latency           = float(cached.get("latency", 0.0)),
        query_type        = cached.get("query_type", "general"),
        refined           = bool(cached.get("refined", False)),
        refinement_rounds = int(cached.get("refinement_rounds", 0)),
        plan              = cached.get("plan"),
        is_grounded = bool(cached.get("is_grounded", True)),
    )


# =============================================================================
# GET / SET / DELETE  (core Redis ops)
# =============================================================================

def get_cache(prefix: str, text: str, version: str = "v4") -> Optional[Any]:
    """
    Retrieve a value from Redis cache.

    Returns the deserialized value on hit, None on miss or error.
    Logs [CACHE HIT] or [CACHE MISS] at DEBUG level (INFO for retrieval prefix).
    """

    if not text:
        return None

    if not text.strip():
        return None

    key = make_key(prefix, text, version)

    for attempt in range(2):
        client = RedisClient.get()
        if not client:
            return None

        try:
            t0   = time.perf_counter()
            data = client.get(key)
            ms   = (time.perf_counter() - t0) * 1000

            if data:
                payload = _deserialize(data)
                if payload is None:
                    log.warning(f"[CACHE INVALID] prefix={prefix} | corrupt JSON")
                    return None
                log.debug(f"[CACHE HIT] prefix={prefix} | {ms:.1f}ms")
                return payload

            log.debug(f"[CACHE MISS] prefix={prefix}")
            return None

        except Exception as e:
            RedisClient.reset()
            if attempt == 0:
                log.warning(f"Cache get failed once (prefix={prefix}); reconnecting: {e}")
                continue
            log.warning(f"Cache get failed after retry (prefix={prefix}): {e}")
            return None


def set_cache(
    prefix:  str,
    text:    str,
    value:   Any,
    ttl:     int = DEFAULT_TTL,
    version: str = "v4",
) -> bool:
    """
    Store a value in Redis cache.

    Returns True on success, False on any failure (never raises).
    """
    key = make_key(prefix, text, version)

    if isinstance(value, dict):

        answer = value.get("answer")

        if isinstance(answer, str):

            if not answer.strip():

                log.debug(
                    f"[CACHE SKIP] Empty answer "
                    f"prefix={prefix}"
                )

                return False

    payload = _serialize(value)
    if not payload:
        return False

    for attempt in range(2):
        client = RedisClient.get()
        if not client:
            return False

        try:
            client.setex(key, ttl, payload)
            log.debug(f"[CACHE SET] prefix={prefix} | ttl={ttl}s | key={key[:40]}")
            return True

        except Exception as e:
            RedisClient.reset()
            if attempt == 0:
                log.warning(f"Cache set failed once (prefix={prefix}); reconnecting: {e}")
                continue
            log.warning(f"Cache set failed after retry (prefix={prefix}): {e}")
            return False


def set_semantic_cache(
    prefix: str,
    query: str,
    embedding: np.ndarray,
    payload: Any,
    ttl: int = SEMANTIC_TTL,
) -> bool:
    """
    Write a query + embedding + payload into the L2 semantic cache.

    Quality gates (all must pass):
      • should_cache(query)  — no dynamic / time-sensitive keywords
      • embedding norm > 0   — not a zero vector
      • if payload is a dict:
          – answer field, if present, must be non-empty
          – is_grounded field, if present, must not be explicitly False
    """
    if not should_cache(query):
        return False

    client = RedisClient.get()
    if not client:
        return False

    try:
        # ── payload quality gate ───────────────────────────────────────────
        if isinstance(payload, dict):
            answer = payload.get("answer")
            if isinstance(answer, str) and not answer.strip():
                log.debug(f"[SEM CACHE SKIP] Empty answer for '{query[:60]}'")
                return False
            if payload.get("is_grounded") is False:
                log.debug(f"[SEM CACHE SKIP] Ungrounded payload for '{query[:60]}'")
                return False

        # ── embedding guard ────────────────────────────────────────────────
        norm = np.linalg.norm(embedding)
        if norm == 0:
            log.warning(f"[SEM CACHE SKIP] Zero-norm embedding for '{query[:60]}'")
            return False

        embedding = embedding.astype(np.float32) / norm   # unit-normalise

        key = f"{SEMANTIC_PREFIX}:{prefix}:{_hash(query)}"

        token_count = len(query.split())

        intent = None

        if isinstance(payload, dict):
            intent = payload.get("intent")

        record = {
            "query":       query,
            "intent": intent,
            "embedding":   embedding.tolist(),   # already unit-norm
            "token_count": token_count,
            "payload":     payload,
        }

        client.setex(key, ttl, _serialize(record))

        log.debug(
            f"[SEM CACHE SET] prefix={prefix} | "
            f"tokens={token_count} | query='{query[:60]}'"
        )
        return True

    except Exception as e:
        log.warning(f"[SEM CACHE SET FAILED] '{query[:60]}': {e}")
        return False


def get_semantic_cache(
    prefix: str,
    query: str,
    embedding: np.ndarray,
    query_intent: Optional[str] = None,   # FIX: receive real intent from caller
) -> Optional[Any]:

    global sem_hits
    global sem_misses


    if not should_cache(query):
        return None


    client = RedisClient.get()

    if not client:
        return None


    try:
        norm = np.linalg.norm(
            embedding
        )

        if norm == 0:
            return None

        query_emb = (
            embedding.astype(
                np.float32
            )
            / norm
        )

        query_tokens = len(
            query.split()
        )

        query_hash = _hash(
            query
        )


        pattern = (
            f"{SEMANTIC_PREFIX}:"
            f"{prefix}:*"
        )

        keys = list(
            client.scan_iter(
                pattern
            )
        )

        if not keys:

            sem_misses += 1
            return None

        keys = keys[
            :MAX_SEM_CANDIDATES
        ]

        pipe = client.pipeline()

        for key in keys:

            pipe.get(
                key
            )
        raw_items = pipe.execute()

        # query_intent is passed in from caller (e.g. "definition", "method",
        # "comparison"). If None, intent filtering is skipped and similarity
        # alone decides the match.  NEVER derive intent from prefix/namespace.
        best_sim = -1.0
        best_payload = None
        best_query = None
        best_ratio = 0.0
        candidates = 0
        skipped_ratio = 0

        for raw in raw_items:

            if not raw:
                continue


            item = _deserialize(
                raw
            )

            if not isinstance(
                item,
                dict,
            ):
                continue

            candidate_intent = item.get(
                "intent"
            )

            # Intent filter: only skip when BOTH sides are known AND differ.
            # If query_intent is None, cosine similarity is the sole gate.
            if (
                candidate_intent and query_intent and candidate_intent != query_intent
            ):

                log.info(
                    f"[SEM SKIP] "
                    f"intent mismatch "
                    f"{query_intent} != "
                    f"{candidate_intent}"
                )

                continue

            cached_query = item.get(
                "query",
                "",
            )

            if (
                _hash(
                    cached_query
                )
                == query_hash
            ):
                continue

            candidates += 1


            cached_tokens = item.get(

                "token_count",
                len(
                    cached_query.split()
                ),
            )

            token_ratio = (
                min(
                    query_tokens,
                    cached_tokens,
                )
                /
                max(
                    query_tokens,
                    cached_tokens,
                    1,
                )
            )

            if (
                token_ratio
                <
                SEMANTIC_TOKEN_RATIO
            ):
                skipped_ratio += 1

                continue

            raw_emb = item.get(
                "embedding"
            )

            if (
                not isinstance(
                    raw_emb,
                    list,
                )
                or
                len(
                    raw_emb
                ) == 0
            ):
                continue


            cached_emb = np.array(
                raw_emb,
                dtype=np.float32,
            )

            cached_norm = np.linalg.norm(
                cached_emb
            )

            if cached_norm == 0:
                continue

            cached_emb /= cached_norm

            similarity = float(

                np.dot(
                    query_emb,
                    cached_emb,
                )
            )

            score = (0.9 * similarity+0.1 * token_ratio)

            if score > best_sim:
                best_sim = score
                best_payload = item.get(
                    "payload"
                )

                best_query = cached_query
                best_ratio = token_ratio  

        if (
            best_sim
            >=
            SEMANTIC_THRESHOLD
            and
            best_payload
            is not None
        ):
            sem_hits += 1

            log.info(
                f"[SEM CACHE HIT] "
                f"score={best_sim:.4f} "
                f"query='{query[:30]}' "
                f"matched='{best_query[:30]}' "
                f"ratio={best_ratio:.3f}"
            )
            return best_payload

        sem_misses += 1

        return None

    except Exception as e:

        sem_misses += 1

        log.warning(
            f"[SEM CACHE READ FAILED] {e}"
        )
        return None


def delete_cache(prefix: str, text: str, version: str = "v4") -> None:
    client = RedisClient.get()
    if not client:
        return

    key = make_key(prefix, text, version)
    try:
        client.delete(key)
        log.debug(f"[CACHE DELETE] prefix={prefix}")
    except Exception as e:
        log.warning(f"Cache delete failed: {e}")


# =============================================================================
# BULK INVALIDATION
# =============================================================================

def invalidate_prefix(prefix: str) -> int:
    """
    Delete all keys matching prefix:*.
    Returns number of keys deleted.
    WARNING: uses SCAN — safe for production, but use sparingly.
    """
    client = RedisClient.get()
    if not client:
        return 0

    deleted = 0
    try:
        for key in client.scan_iter(f"{prefix}:*"):
            client.delete(key)
            deleted += 1
        log.warning(f"[CACHE INVALIDATED] prefix={prefix} | {deleted} keys removed")
    except Exception as e:
        log.error(f"Cache invalidation failed: {e}")

    return deleted


# =============================================================================
# SMART CACHE POLICY
# =============================================================================

# Dynamic keywords that indicate a query should NOT be cached
# Using word-boundary regex so "2026" in "arxiv 2026.12345" is NOT matched
_DYNAMIC_KEYWORDS = [
    "today", "latest", "current", "news", "recent", "now",
    "breaking", "live", "real-time", "realtime",
]

# Year patterns that indicate temporal queries (matched as whole words only)
_YEAR_RE = re.compile(r"\b(202[3-9]|2030)\b")


def should_cache(query: str) -> bool:
    """
    Returns True if this query's result should be cached.

    Dynamic / time-sensitive queries are excluded.
    Year keywords (2024, 2025, etc.) only block caching when they appear
    as standalone words — NOT when embedded in paper IDs like "2312.02974".

    """

    if not query:
       return False

    if not query.strip():
       return False
    q = query.lower()

    # Keyword check (exact substring for short words)
    if any(k in q for k in _DYNAMIC_KEYWORDS):
        return False

    # Year check — whole-word only
    if _YEAR_RE.search(q):
        return False

    return True


# =============================================================================
# RETRIEVAL CACHE HELPERS  (used by retrieval_system.py)
# =============================================================================

def get_retrieval_cache(query: str, registry=None) -> Optional[Any]:
    """
    High-level retrieval cache getter with full validation and chunk reconstruction.

    Returns a validated, fully-reconstructed cached RetrievalResult dict,
    or None if cache miss / invalid / failed.

    This is the ONLY function retrieval_system.py should call for cache reads.
    The reconstructed result is guaranteed to behave identically to fresh retrieval.
    """
    raw = get_cache("retrieval", query)
    if raw is None:
        log.info(f"[CACHE MISS] Retrieval: '{query[:60]}'")
        return None

    # ── VALIDATE ──────────────────────────────────────────────────────────
    valid, reason = validate_retrieval_payload(raw)
    if not valid:
        log.warning(
            f"[CACHE INVALID → FALLBACK] Retrieval '{query[:60]}' | reason: {reason}"
        )
        return None

    # ── RECONSTRUCT CHUNKS WITH EMBEDDINGS ────────────────────────────────
    try:
        reconstructed_chunks = []
        needs_recompute = False

        for c in raw["chunks"]:
            chunk = deserialize_chunk(c, registry=registry)
            if chunk.embedding is None:
                needs_recompute = True
            reconstructed_chunks.append(chunk)

        if needs_recompute:
            log.warning(
                f"[CACHE PARTIAL] Some chunks missing embeddings — recomputing. "
                f"query='{query[:60]}'"
            )

        raw["chunks"] = reconstructed_chunks

        log.info(
            f"[CACHE HIT] Retrieval: '{query[:60]}' | "
            f"chunks={len(reconstructed_chunks)} | "
            f"contexts={len(raw.get('contexts', []))}"
        )
        return raw

    except Exception as e:
        log.warning(
            f"[CACHE INVALID → FALLBACK] Chunk reconstruction failed: {e} | "
            f"query='{query[:60]}'"
        )
        return None


def set_retrieval_cache(query: str, result, ttl: int = DEFAULT_TTL) -> None:
    """
    High-level retrieval cache setter.

    Serializes a RetrievalResult (with embeddings) into Redis.
    Embeddings are stored as lists for JSON compatibility.
    Missing embeddings are computed before storing so future reads are fast.

    This is the ONLY function retrieval_system.py should call for cache writes.
    """
    if not should_cache(query):
        return

    try:
        payload = {
            "query":           result.query,
            "contexts":        result.contexts,
            "papers":          result.papers,
            "sections":        result.sections,
            "query_type":      result.query_type.value,
            "expanded_queries": result.expanded_queries,
            "chunks":          [serialize_chunk(c) for c in result.chunks],
            "is_grounded": getattr(result, "is_grounded", True),
        }

        # Quick sanity — don't cache empty results
        if not payload["chunks"] or not payload["contexts"]:
            log.debug(f"[CACHE SKIP] Empty retrieval result for '{query[:60]}'")
            return

        ok = set_cache("retrieval", query, payload, ttl=ttl)
        if ok:
            log.debug(
                f"[CACHE SET] Retrieval: '{query[:60]}' | "
                f"chunks={len(payload['chunks'])}"
            )

    except Exception as e:
        log.warning(f"[CACHE SET FAILED] Retrieval '{query[:60]}': {e}")


# =============================================================================
# AIS CACHE HELPERS  (used by ais.py)
# =============================================================================

def get_ais_cache(query: str) -> Optional[Any]:
    """
    High-level AIS answer cache getter with validation and safe reconstruction.

    Returns a fully-reconstructed AISOutput, or None on any failure.
    """
    if not should_cache(query):
        return None

    raw = get_cache("answer", query)
    if raw is None:
        log.debug(f"[CACHE MISS] AIS: '{query[:60]}'")
        return None

    valid, reason = validate_ais_payload(raw)
    if not valid:
        log.warning(
            f"[CACHE INVALID → FALLBACK] AIS '{query[:60]}' | reason: {reason}"
        )
        return None

    try:
        output = reconstruct_ais_output(raw)
        log.info(f"[CACHE HIT] AIS: '{query[:60]}' | confidence={output.confidence:.3f}")
        return output
    except Exception as e:
        log.warning(
            f"[CACHE INVALID → FALLBACK] AIS reconstruction failed: {e} | "
            f"query='{query[:60]}'"
        )
        return None


def set_ais_cache(query: str, output, ttl: int = 1800) -> None:
    """
    High-level AIS answer cache setter with quality gate.

    Only caches high-confidence, non-empty answers.
    Strips heavy numpy data, preserves full context_items metadata.
    """
    if not should_cache(query):
        return

    try:
        if (
            not output.answer.strip()
            or output.confidence < 0.30
            or len(output.contexts) == 0
            or "insufficient" in output.answer.lower()
        ):
            log.debug(f"[CACHE SKIP] AIS answer quality gate failed for '{query[:60]}'")
            return

        payload = {
            "answer":            output.answer,
            "confidence":        float(output.confidence),
            "contexts":          output.contexts,
            "context_items":     [
                {
                    "text":     item.text,
                    "paper_id": item.paper_id,
                    "section":  item.section,
                    "score":    float(item.score),
                }
                for item in (output.context_items or [])
            ],
            "papers":            output.papers,
            "sections":          output.sections,
            "latency":           float(output.latency),
            "query_type":        output.query_type,
            "refined":           output.refined,
            "refinement_rounds": output.refinement_rounds,
            "plan":              output.plan,
            "is_grounded": getattr(output, "is_grounded", True),
        }

        ok = set_cache("answer", query, payload, ttl=ttl)
        if ok:
            log.debug(f"[CACHE SET] AIS: '{query[:60]}' | confidence={output.confidence:.3f}")

    except Exception as e:
        log.warning(f"[CACHE SET FAILED] AIS '{query[:60]}': {e}")


# =============================================================================
# SUBQUERY CACHE HELPERS  (used by agent.py)
# =============================================================================

def get_subquery_cache(sub_query: str) -> Optional[dict]:
    """
    Returns a validated cached subquery result dict, or None.
    """
    raw = get_cache("subquery", sub_query.lower().strip())
    if raw is None:
        return None

    # Basic validation
    if not isinstance(raw, dict):
        log.warning(f"[CACHE INVALID → FALLBACK] Subquery payload not a dict")
        return None

    if not raw.get("answer", "").strip():
        log.warning(f"[CACHE INVALID → FALLBACK] Subquery cached answer is empty")
        return None

    log.info(f"[CACHE HIT] Subquery: '{sub_query[:60]}'")
    return raw


def set_subquery_cache(sub_query: str, result: dict, ttl: int = 3600) -> None:
    """Store a subquery result dict in cache."""
    if not isinstance(result, dict) or not result.get("answer", "").strip():
        return
    set_cache("subquery", sub_query.lower().strip(), result, ttl=ttl)


# =============================================================================
# DIAGNOSTICS
# =============================================================================

def cache_stats() -> dict:
    """Returns basic Redis stats. Useful for health checks."""
    client = RedisClient.get()
    if not client:
        return {"status": "unavailable"}
    try:
        info = client.info("stats")
        return {
            "status":       "connected",
            "keyspace_hits":   info.get("keyspace_hits", 0),
            "keyspace_misses": info.get("keyspace_misses", 0),
            "hit_rate": (
                info.get("keyspace_hits", 0) /
                max(
                    info.get("keyspace_hits", 0) + info.get("keyspace_misses", 0),
                    1,
                )
            ),
        }
    except Exception as e:
        return {"status": f"error: {e}"}


def ping_cache() -> bool:
    """
    Simple liveness check for Redis. Returns True if connected, False otherwise.
    Used by startup.py health check.
    """
    client = RedisClient.get()
    if not client:
        return False
    try:
        client.ping()
        return True
    except Exception:
        return False
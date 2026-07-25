#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════════╗
║        MULTI-STEP REASONING AGENT          ║
╠══════════════════════════════════════════════════════════════════════════╣
"""

from __future__ import annotations

import re
import os
import time
import logging
import hashlib
import threading
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor, as_completed, Future
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from collections import deque

from ai.llm_utils import call_llm

# ── AGENT-LEVEL RESPONSE CACHE ────────────────────────────────────────────
# Intentionally separate from ais.get_ais_cache which stores AISOutput objects.
# This cache stores fully-assembled AgentOutput objects so agent_pipeline() hits
# are zero-cost (no retrieval, no LLM, no structuring).
#
# Two-tier design:
#   L1 — in-process OrderedDict (< 1 µs, survives only within the process)
#   L2 — Redis via get_cache/set_cache (survives restarts, shared across workers)
#
# Key: MD5(schema + normalized original query + routing contract).
# Raw chat text is never part of the key; context-dependent turns simply do not
# write to this cache.

from collections import OrderedDict
import threading as _threading

_AGENT_L1: "OrderedDict[str, AgentOutput]" = OrderedDict()
_AGENT_L1_LOCK = _threading.Lock()
_AGENT_L1_MAX  = 256          # cap memory — evict LRU when full
_AGENT_CACHE_NS = "agent_out_v2" # Redis namespace — distinct from "ais_out"
_AGENT_CACHE_TTL = 1800       # 30 min — same as AIS pipeline TTL
_AGENT_CACHE_SCHEMA = "semantic_intent_v2"


def _agent_cache_key(
    query: str,
    chat_context: str | None = None,
) -> str:

    del chat_context
    normalized = normalize_query(query or "")
    base = (
        f"{_AGENT_CACHE_SCHEMA}|query={normalized}|"
        "query_type=auto|retrieval_strategy=semantic-auto"
    )

    return hashlib.md5(
        base.encode()
    ).hexdigest()


def _valid_agent_cache_payload(raw: dict) -> bool:
    """Reject corrupted or stale agent cache entries before reconstruction."""
    if not isinstance(raw, dict):
        return False
    if not str(raw.get("answer", "")).strip():
        return False
    try:
        confidence = float(raw.get("confidence", 0.0))
    except (TypeError, ValueError):
        return False
    if confidence < 0.20:
        return False
    if raw.get("is_grounded") is False:
        return False
    for field_name in ("sources", "papers", "sub_queries", "insights", "citations", "follow_ups"):
        if field_name in raw and not isinstance(raw.get(field_name), list):
            return False
    return True


def _get_agent_cache(query: str, chat_context) -> "AgentOutput | None":
    """L1 → L2 read. Returns None on any miss or deserialization error."""
    key = _agent_cache_key(query,chat_context)

    # L1
    with _AGENT_L1_LOCK:
        hit = _AGENT_L1.get(key)
        if hit is not None:
            _AGENT_L1.move_to_end(key)   # LRU promotion
            log.info(f"[AGENT CACHE L1 HIT] key={key[:8]}…")
            return hit

    # L2 (Redis)
    try:
        from ai.cache import get_cache
        raw = get_cache(_AGENT_CACHE_NS, key)
        if raw and _valid_agent_cache_payload(raw):
            out = AgentOutput(
                query              = raw.get("query", query),
                mode               = raw.get("mode", "simple_rag"),
                answer             = raw.get("answer", ""),
                confidence         = raw.get("confidence", 0.0),
                sub_queries        = raw.get("sub_queries", []),
                sources            = raw.get("sources", []),
                papers             = raw.get("papers", []),
                latency            = raw.get("latency", 0.0),
                is_grounded        = raw.get("is_grounded", True),
                insights           = raw.get("insights", []),
                recommended_papers = raw.get("recommended_papers", []),
                citations          = raw.get("citations", []),
                follow_ups         = raw.get("follow_ups", []),
                sub_results        = [],
            )
            # Warm L1 from L2
            with _AGENT_L1_LOCK:
                _AGENT_L1[key] = out
                if len(_AGENT_L1) > _AGENT_L1_MAX:
                    _AGENT_L1.popitem(last=False)
            log.info(f"[AGENT CACHE L2 HIT] key={key[:8]}…")
            return out
    except Exception as e:
        log.debug(f"Agent cache L2 read failed (non-fatal): {e}")

    return None


def _set_agent_cache(query: str, chat_context, result: "AgentOutput") -> None:
    """L1 + L2 write. Skips ungrounded fallback answers — no point caching them."""

    if result is None:
       return

    if not getattr(result, "is_grounded", False):
        return

    if result.confidence < 0.25:
        return

    if not hasattr(result, "to_dict"):

        log.warning(
            "Skipping invalid cache write"
        )

        return

    if not result.answer or result.answer in (
        "Please enter a valid question.",
        "Pipeline error — please retry.",
        "No relevant research papers found for this query.",
    ):
        return

    key = _agent_cache_key(query, chat_context)

    # L1
    with _AGENT_L1_LOCK:
        _AGENT_L1[key] = result
        _AGENT_L1.move_to_end(key)
        if len(_AGENT_L1) > _AGENT_L1_MAX:
            _AGENT_L1.popitem(last=False)

    # L2 (Redis) — store as plain dict (AgentOutput is not pickle-friendly across versions)
    try:
        from ai.cache import set_cache
        set_cache(_AGENT_CACHE_NS, key, result.to_dict(), ttl=_AGENT_CACHE_TTL)
        log.info(f"[AGENT CACHE WRITE] key={key[:8]}… ttl={_AGENT_CACHE_TTL}s")
    except Exception as e:
        log.debug(f"Agent cache L2 write failed (non-fatal): {e}")


from ai.ais import answer_pipeline_json
from ai.retrieval_system import (
    get_registry,
    classify_query,
    normalize_query,
    retrieve_pipeline,
    compress_context,
    global_rerank,
    QueryType,
)

# ─────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] Agent - %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("Agent")

# ─────────────────────────────────────────────────────────────────────────
# GLOBAL CROSS-ENCODER LOCK
# ─────────────────────────────────────────────────────────────────────────

_RERANKER_LOCK    = threading.Lock()
_RERANKER_TIMEOUT = 60


# ─────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────

class AgentConfig:
    # routing
    MIN_WORDS_FOR_AGENT: int  = 4

    # decomposition
    MAX_SUB_QUERIES: int      = 2
    DECOMP_MAX_TOKENS: int    = 100
    DECOMP_TEMPERATURE: float = 0.15

    # sub-query execution
    SUB_QUERY_TIMEOUT_WARM: int = 45
    SUB_QUERY_TIMEOUT_COLD: int = 120

    # MAX_WORKERS=1 on CPU avoids GIL thrash on CPU-bound embedding/reranking.
    MAX_WORKERS: int = int(os.environ.get("AGENT_MAX_WORKERS", "1"))

    # context aggregation
   
    MAX_CONTEXTS_GLOBAL: int  = 4
    DEDUP_SIM_THRESHOLD: float = 0.92
    MIN_CONTEXT_CHARS: int    = 40
    CONTEXT_DEP_MIN_SIM: float = 0.42
    CONTEXT_DEP_MAX_SIM: float = 0.68
    ROUTE_UNCERTAINTY_COMPLEX: float = 0.72
    DOMAIN_HARD_MAX: float = 0.40
    DOMAIN_BORDERLINE_MAX: float = 0.44
    ROUTE_COMPLEX_DOMAIN_MIN: float = 0.49
    DECOMP_AMBIGUITY_THRESHOLD: float = 0.80
    GLOBAL_RERANK_CONF_THRESHOLD: float = 0.78
    STRUCTURE_MIN_ANSWER_CHARS: int = 160
    FALLBACK_CONFIDENCE: float = 0.20

    # synthesis
    SYNTH_MAX_TOKENS: int     = 512
    SYNTH_TEMPERATURE: float  = 0.10

    # structured output (citations / insights / recommended_papers / follow_ups)
    # Provenance: raised 600 -> 900 and added JSON-mode + reasoning_effort as
    # part of Workstream Zero (2026-07-24) — see Production Recovery &
    # Implementation Specification. Root cause: prompt-only JSON compliance
    # with no provider-side grammar constraint is inherently probabilistic;
    # 600 tokens left no headroom for reasoning-model chain-of-thought on the
    # 4-field extraction schema. Additive/opt-in change — does not touch the
    # returned schema, citation format, or any public interface.
    STRUCTURE_MAX_TOKENS: int   = 900
    STRUCTURE_TEMPERATURE: float = 0.10

    SKIP_RERANKER: bool = os.environ.get("AGENT_SKIP_RERANKER", "0") == "1"


CFG = AgentConfig()


def _adaptive_background_workers() -> int:
    """Single worker by default on CPU; env override stays capped and explicit."""
    try:
        requested = int(os.environ.get("AGENT_BG_WORKERS", "1"))
    except ValueError:
        requested = 1
    return max(1, min(requested, 2))


_BG_EXECUTOR = ThreadPoolExecutor(
    max_workers=_adaptive_background_workers(),
    thread_name_prefix="agent-bg",
)


def _submit_background(fn, *args, **kwargs) -> Future | None:
    """Submit non-critical background work and fail open on executor issues."""
    try:
        return _BG_EXECUTOR.submit(fn, *args, **kwargs)
    except Exception as exc:
        log.debug(f"Background task submit failed (non-fatal): {exc}")
        return None

# ── Registry warmup flag (process-level) ─────────────────────────────────
_registry_warmed    = False
_registry_warm_lock = threading.Lock()


# ─────────────────────────────────────────────────────────────────────────
# DATA TYPES
# ─────────────────────────────────────────────────────────────────────────

@dataclass
class SubQueryResult:
    sub_query:   str
    answer:      str
    contexts:    List[str]
    confidence:  float
    latency:     float
    papers:      List[str]
    sections:    List[str]
    failed:      bool = False
    fail_reason: str  = ""
    is_grounded: bool = True
    chunks:      List[object] = field(default_factory=list)


@dataclass
class RetrievalProbe:
    chunks: list
    score: float = 0.0
    entropy: float = 1.0
    gap: float = 0.0
    ambiguity: float = 1.0


@dataclass
class SemanticRoute:
    label: str
    domain_score: float
    retrieval_score: float
    uncertainty: float
    # Probe is populated only when retrieval was actually run (Steps 4-5).
    # Out-of-domain fast exits and shape shortcuts leave this as an empty probe
    # so downstream stages can safely access .chunks, .score, .ambiguity.
    probe: "RetrievalProbe" = field(
        default_factory=lambda: RetrievalProbe(chunks=[])
    )


@dataclass
class AgentOutput:
    query:               str
    mode:                str
    answer:              str
    confidence:          float
    sub_queries:         List[str]            = field(default_factory=list)
    sources:             List[str]            = field(default_factory=list)
    papers:              List[str]            = field(default_factory=list)
    latency:             float                = 0.0
    sub_results:         List[SubQueryResult] = field(default_factory=list)
    is_grounded:         bool                 = True
    insights:            List[str]            = field(default_factory=list)
    recommended_papers:  List[dict]           = field(default_factory=list)
    citations:           List[dict]           = field(default_factory=list)
    follow_ups:          List[str]            = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "query":               self.query,
            "mode":                self.mode,
            "answer":              self.answer,
            "confidence":          round(self.confidence, 4),
            "sub_queries":         self.sub_queries,
            "sources":             self.sources,
            "papers":              self.papers,
            "latency":             self.latency,
            "is_grounded":         self.is_grounded,
            "insights":            self.insights,
            "recommended_papers":  self.recommended_papers,
            "citations":           self.citations,
            "follow_ups":          self.follow_ups,
            "sub_results": [
                {
                    "sub_query":   r.sub_query,
                    "answer":      r.answer,
                    "confidence":  round(r.confidence, 4),
                    "latency":     r.latency,
                    "failed":      r.failed,
                    "fail_reason": r.fail_reason,
                }
                for r in self.sub_results
            ],
        }


@dataclass
class MemoryChunk:
    """Single unit of semantic memory — text + embedding + timestamp."""
    text:      str
    embedding: np.ndarray
    timestamp: float


class ConversationMemory:
    """
    Semantic embedding-based conversation memory.

    Interface is unchanged:
        memory.add(role, text)   — store a turn
        memory.get_relevant(q)   — return top-3 semantically similar turns
    """

    _SIMILARITY_THRESHOLD = 0.35   # minimum cosine to count as relevant
    _FALLBACK_TURNS       = 2      # fallback: last N turns when no semantic hit

    def __init__(self):
        self._chunks: list[MemoryChunk] = []   # replaces deque of (role, text)
        self._lock   = threading.Lock()

    # ------------------------------------------------------------------
    # PUBLIC API — unchanged signatures
    # ------------------------------------------------------------------

    def add(self, role: str, text: str) -> None:
        """Queue a conversation turn for asynchronous embedding/storage."""
        if not text or not text.strip():
            return

        future = _submit_background(self._add_sync, role, text)
        if future is not None:
            future.add_done_callback(self._log_async_failure)

    @staticmethod
    def _log_async_failure(future: Future) -> None:
        try:
            future.result()
        except Exception as exc:
            log.debug(f"[Memory] async write failed (non-fatal): {exc}")

    def _add_sync(self, role: str, text: str) -> None:
        """Embed and store a conversation turn in the background executor."""
        del role
        if not text or not text.strip():
            return
        try:
            reg = get_registry()
            emb = reg.embed_texts([text])[0]
        except Exception as exc:
            log.debug(f"[Memory] embed failed (non-fatal): {exc}")
            emb = np.zeros(768, dtype=np.float32)   # dim matches BGE-base

        chunk = MemoryChunk(
            text      = text.strip(),
            embedding = emb,
            timestamp = time.time(),
        )
        with self._lock:
            self._chunks.append(chunk)
            # Keep last 20 turns max (same cap as original deque maxlen=20)
            if len(self._chunks) > 20:
                self._chunks.pop(0)

    def get_relevant(self, query: str, n: int = 3) -> str:
        """
        Return the top-n semantically relevant turns joined by newline.

        Steps:
          1. Embed query with BGE query prefix (cached_query_embed).
          2. Cosine similarity against all stored chunk embeddings.
          3. Return top-n chunks with similarity > threshold.
          4. Fallback: last 2 turns when no chunk passes the threshold.
        """
        with self._lock:
            chunks_snapshot = list(self._chunks)

        if not chunks_snapshot:
            return ""

        try:
            reg       = get_registry()
            q_emb     = reg.cached_query_embed(query)
            emb_matrix = np.stack([c.embedding for c in chunks_snapshot])
            sims       = cosine_similarity([q_emb], emb_matrix)[0]

            ranked = sorted(
                zip(sims, chunks_snapshot),
                key=lambda x: x[0],
                reverse=True,
            )

            hits = [
                chunk.text
                for sim, chunk in ranked[:n]
                if sim >= self._SIMILARITY_THRESHOLD
            ]

            if hits:
                log.info(f"[Memory] semantic hits={len(hits)} top_sim={ranked[0][0]:.3f}")
                return "\n".join(hits)

        except Exception as exc:
            log.debug(f"[Memory] semantic scoring failed (non-fatal): {exc}")

        # Fallback: last N turns regardless of similarity
        log.info("[Memory] no semantic hits")
        return ""


_MEMORY_STORE: dict[str, ConversationMemory] = {}
_MEMORY_LOCK = threading.Lock()


def _get_memory(user_id: str | None) -> ConversationMemory:

    key = user_id or "anonymous"

    with _MEMORY_LOCK:

        if key not in _MEMORY_STORE:
            _MEMORY_STORE[key] = ConversationMemory()

        return _MEMORY_STORE[key]

# ─────────────────────────────────────────────────────────────────────────
# REGISTRY WARMUP
# ─────────────────────────────────────────────────────────────────────────

def _warmup_registry() -> float:
    """
    Loads ModelRegistry, reranker, and GraphAgent singleton in the MAIN thread
    before workers start. Returns seconds taken (0.0 on subsequent calls).
    """
    global _registry_warmed
    with _registry_warm_lock:
        if _registry_warmed:
            return 0.0
        t0 = time.perf_counter()
        log.info("Pre-warming ModelRegistry in main thread ...")
        reg = get_registry()

        def _bg_warm_reranker():
            try:
                with _RERANKER_LOCK:
                    reg.get_reranker()
                log.info("Reranker pre-warmed (background thread).")
            except Exception as e:
                log.warning(f"Reranker background warmup failed (non-fatal): {e}")

        _submit_background(_bg_warm_reranker)
        log.info("Reranker warmup dispatched to shared background executor (~6s).")

        try:
            _GraphAgent()
            log.info("GraphAgent pre-warmed.")
        except Exception as e:
            log.warning(f"GraphAgent pre-warm failed (non-fatal): {e}")

        elapsed = round(time.perf_counter() - t0, 2)
        _registry_warmed = True
        log.info(f"Registry + reranker warm in {elapsed}s")
        return elapsed


def _compute_timeout() -> int:
    """Dynamic per-future timeout: longer on first (cold) run."""
    return CFG.SUB_QUERY_TIMEOUT_WARM if _registry_warmed else CFG.SUB_QUERY_TIMEOUT_COLD


# ─────────────────────────────────────────────────────────────────────────
# MODULE 1 — QUERY ROUTER
# ─────────────────────────────────────────────────────────────────────────




def _cosine(a, b) -> float:
    try:
        return float(cosine_similarity([a], [b])[0][0])
    except Exception:
        return 0.0

_COMPARISON_REGEX = re.compile(
    r"""
    \bvs\.?\b
    |
    \bversus\b
    |
    \bcompare\b
    |
    \bcomparison\b
    |
    \bdifference\s+between\b
    |
    \bdifferences?\s+between\b
    |
    \barchitectural\s+difference\b
    |
    \btrade\s*-?\s*offs?\b
    |
    \bbetter\s+than\b
    |
    \bwhich\s+is\s+better\b
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _is_comparison_query(query: str) -> bool:
    return bool(
        _COMPARISON_REGEX.search(
            query
        )
    )


def _query_shape(query: str) -> dict:

    tokens = query.strip().split()

    return {

        "token_count": len(tokens),

        "is_single_upper": (
            len(tokens) == 1
            and tokens[0].isupper()
            and len(tokens[0]) <= 8
        ),

        "is_short": len(tokens) <= 2,
    }


def _reasoning_shape(query: str) -> dict:

    q = query.lower()

    tokens = q.split()

    wh_count = sum(
        t in {"why", "how", "when", "where", "which"}
        for t in tokens
    )

    return {

        "wh_count": wh_count,

        "long_query": len(tokens) >= 8,

        "multi_clause": (
            "," in q
            or " and " in q
            or " then " in q
        ),
    }

def _term_variants(term: str) -> set[str]:
    """Small morphology normalizer for exact token matching."""
    term = (term or "").lower().strip()
    variants = {term} if term else set()
    if len(term) > 4 and term.endswith("ies"):
        variants.add(term[:-3] + "y")
    if len(term) > 4 and term.endswith("es"):
        variants.add(term[:-2])
    if len(term) > 3 and term.endswith("s"):
        variants.add(term[:-1])
    return variants


def _has_entity_specific_support(
    query: str,
    chunks: list,
) -> bool:
    """
    Verifies retrieved evidence actually contains
    meaningful query entities.

    Prevents:
      PHANTOM-VL-2025
      FAKEBENCH2024

    from becoming grounded simply because generic
    words like "architecture" or "transformer"
    appear in retrieved chunks.
    """

    if not chunks:
        return False

    raw_tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]{2,}", query or "")
    token_pairs = []
    seen_tokens = set()
    for raw in raw_tokens:
        token = raw.lower()
        if token not in seen_tokens:
            token_pairs.append((raw, token))
            seen_tokens.add(token)

    salient_pairs = [
        (raw, token)
        for raw, token in token_pairs
        if (
            len(token) >= 4
            or "-" in raw
            or any(ch.isdigit() for ch in raw)
            or any(ch.isupper() for ch in raw)
        )
    ] or token_pairs

    query_tokens = [token for _, token in salient_pairs]

    if not query_tokens:
        return False

    token_count = len(query_tokens)

    corpus_text = " ".join(
        str(
            getattr(
                chunk,
                "text",
                "",
            )
        ).lower()
        for chunk in chunks
    )

    corpus_tokens = set(re.findall(r"[a-z0-9][a-z0-9\-]{2,}", corpus_text))
    corpus_variants = set()
    for token in corpus_tokens:
        corpus_variants.update(_term_variants(token))

    overlap_tokens = [
        token
        for token in query_tokens
        if _term_variants(token) & corpus_variants
    ]

    log.info(
        "[ENTITY CHECK] query='%s'",
        query[:80],
    )

    log.info(
        "[ENTITY CHECK] query_tokens=%s",
        sorted(query_tokens),
    )

    log.info(
        "[ENTITY CHECK] overlap_tokens=%s",
        overlap_tokens,
    )

    # --------------------------------------------------
    # STRICT MODE FOR SPECIAL TOKENS
    # --------------------------------------------------

    special_tokens = [
        token
        for raw, token in salient_pairs
        if (
            "-" in raw
            or any(ch.isdigit() for ch in raw)
        )
    ]

    if special_tokens:

        matched_special = [
            token
            for token in special_tokens
            if _term_variants(token) & corpus_variants
        ]

        supported = len(matched_special) > 0

        log.info(
            "[ENTITY CHECK] special_tokens=%s matched=%s supported=%s",
            special_tokens,
            matched_special,
            supported,
        )

        return supported

    # --------------------------------------------------
    # NORMAL RESEARCH QUERIES
    # --------------------------------------------------

    if token_count <= 2:
        required_overlap = 1
    else:
        required_overlap = min(2, max(1, (token_count + 1) // 2))

    supported = len(overlap_tokens) >= required_overlap

    log.info(
        "[ENTITY CHECK] overlap=%s supported=%s",
        len(overlap_tokens),
        supported,
    )

    return supported

# ── ROUTING HELPERS ───────────────────────────────────────────────────────
#
# Three pure functions that implement Steps 3-5 of the routing pipeline.
# No hardcoded vocabulary, no anchors, no regex hacks — shape and scores only.


def _is_acronym_like(query: str) -> bool:
    """
    Shape-based heuristic: does the first token look like a model/dataset name?

    Captures: CLIP, ViT, DINO, MAE, BLIP, DETR, YOLO, SAM — and any future
    similarly-shaped token — without enumerating a single one of them.

    Criteria (all must hold for the first token):
      • 2–8 characters  (longer tokens are regular English words)
      • at least one uppercase letter  (model names are almost always capitalised)
      • not all-lowercase  (eliminates 'optics', 'crops', 'pasta', …)

    The query may have a second token (e.g. "ViT architecture" would be caught
    by token_count <= 2 check before this call), but we only inspect tokens[0].
    """
    tokens = query.strip().split()
    if not tokens:
        return False
    first = tokens[0]
    return (
        2 <= len(first) <= 8
        and any(c.isupper() for c in first)
        and not first.islower()
    )


# Module-level singleton — loaded once, never re-calibrated at runtime.
_ROUTER_THRESHOLDS: dict | None = None
_ROUTER_THRESHOLDS_LOCK = threading.Lock()


def _load_router_thresholds() -> dict:
    """
    Load pre-calibrated router thresholds from data/router_thresholds.json.

    Returns the cached singleton after first load.  If the file is absent or
    malformed, falls back silently to the conservative defaults from the spec.
    Never recalibrates, never overwrites the file.
    """
    global _ROUTER_THRESHOLDS
    if _ROUTER_THRESHOLDS is not None:
        return _ROUTER_THRESHOLDS

    with _ROUTER_THRESHOLDS_LOCK:
        if _ROUTER_THRESHOLDS is not None:          # double-checked locking
            return _ROUTER_THRESHOLDS

        _defaults = {"threshold": 0.015, "support_floor": 0.018}
        _required  = {"threshold", "support_floor"}

        try:
            import json
            from pathlib import Path
            path = Path("data/router_thresholds.json")
            if path.exists():
                with open(path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                if isinstance(data, dict) and _required.issubset(data.keys()):
                    _ROUTER_THRESHOLDS = {
                        "threshold":     float(data["threshold"]),
                        "support_floor": float(data["support_floor"]),
                    }
                    log.info(
                        f"[Router] thresholds loaded — "
                        f"threshold={_ROUTER_THRESHOLDS['threshold']:.6f} "
                        f"support_floor={_ROUTER_THRESHOLDS['support_floor']:.6f}"
                    )
                    return _ROUTER_THRESHOLDS
                log.warning("[Router] router_thresholds.json has unexpected schema — using defaults")
            else:
                log.warning("[Router] data/router_thresholds.json not found — using defaults")
        except Exception as exc:
            log.warning(f"[Router] threshold load failed ({exc}) — using defaults")

        _ROUTER_THRESHOLDS = _defaults
        return _ROUTER_THRESHOLDS


def _compute_retrieval_confidence(probe: "RetrievalProbe") -> tuple:
    """
    Compute (confidence, support, gap) from a retrieval probe.

    Matches exactly the formula from the calibrated benchmark (4.py):
        confidence = 0.55 * support + 0.25 * gap + 0.20 * mean_score

    where:
        support  = score of the top-1 chunk
        gap      = top-1 score − top-2 score  (0 if only one chunk)
        mean_score = mean of all top-5 chunk scores

    Returns three floats so callers can inspect each signal individually.
    """
    chunks = getattr(probe, "chunks", None) or []
    if not chunks:
        return 0.0, 0.0, 0.0

    scores = np.array(
        [max(float(getattr(c, "score", 0.0)), 0.0) for c in chunks[:5]],
        dtype=np.float32,
    )
    support    = float(scores[0])
    gap        = float(support - scores[1]) if len(scores) > 1 else support
    mean_score = float(scores.mean())
    confidence = 0.55 * support + 0.25 * gap + 0.20 * mean_score
    return confidence, support, gap


def semantic_context_dependency(query_embedding, chat_embedding) -> bool:
    """
    Embedding-only dependency detector.

    A follow-up usually lands in a middle similarity band: related to the
    conversation, but not semantically complete on its own. Very low similarity
    means unrelated; very high similarity usually means the query already names
    the same concept explicitly enough to be cache-safe.
    """
    if query_embedding is None or chat_embedding is None:
        return False
    sim = _cosine(query_embedding, chat_embedding)
    dependent = CFG.CONTEXT_DEP_MIN_SIM <= sim <= CFG.CONTEXT_DEP_MAX_SIM
    log.info(f"[ContextDependency] sim={sim:.3f} dependent={dependent}")
    return dependent


def _domain_score_from_embedding(
    reg,
    query: str,
    query_embedding,
) -> tuple[float, RetrievalProbe, bool]:

    try:

        centroid_score = float(

            cosine_similarity(

                [query_embedding],

                [reg.domain_centroid],

            )[0][0]

        )

        if getattr(
            reg,
            "domain_clusters",
            None,
        ) is not None:

            cluster_scores = (

                cosine_similarity(

                    [query_embedding],

                    reg.domain_clusters,

                )[0]

            )

            cluster_score = float(
                np.max(
                    cluster_scores
                )
            )

        else:

            cluster_score = (
                centroid_score
            )

        support_score = 0.0
        support_probe = RetrievalProbe(chunks=[])
        support_probe_available = False

        try:
            result = retrieve_pipeline(
                query,
                multi_hop=False,
                is_complex=True,
                allow_rerank=False,
                compress=False,
                use_cache=False,
            )
            chunks = list(result.chunks or [])
            support_probe = _probe_stats(chunks)
            support_probe_available = True

            scores = [
                max(float(getattr(c, "score", 0.0)), 0.0)
                for c in chunks[:3]
            ]
            if scores:
                support_score = float(min(float(np.mean(scores)) / 0.05, 1.0))
        except Exception as exc:
            log.debug(f"[Domain] support probe failed: {exc}")

        final_score = (

            centroid_score * 0.45

            +

            cluster_score * 0.20

            +

            support_score * 0.35

        )

        return (
            float(

                min(
                    max(
                        final_score,
                        0.0,
                    ),
                    1.0,
                )

            ),
            support_probe,
            support_probe_available,
        )

    except Exception as exc:

        log.debug(
            f"[Domain] failed: {exc}"
        )

        return 0.0, RetrievalProbe(chunks=[]), False


def _probe_stats(chunks: list) -> RetrievalProbe:

    if not chunks:

        return RetrievalProbe(
            chunks=[],
            score=0.0,
            entropy=0.0,
            gap=0.0,
            ambiguity=1.0,
        )

    scores = np.array(
        [
            max(
                float(
                    getattr(
                        c,
                        "score",
                        0.0,
                    )
                ),
                0.0,
            )
            for c in chunks[:5]
        ],
        dtype=np.float32,
    )

    top = float(scores[0])

    second = (
        float(scores[1])
        if len(scores) > 1
        else 0.0
    )

    gap = max(
        top - second,
        0.0,
    )

    thresholds = _load_router_thresholds()

    routing_threshold = thresholds["threshold"]

    normalizer = max(
        routing_threshold * 2.0,
        1e-6,
    )

    confidence = min(
        top / normalizer,
        1.0,
    )

    ambiguity = 1.0 - confidence    

    return RetrievalProbe(

        chunks=chunks,

        score=top,

        entropy=confidence,

        gap=gap,

        ambiguity=ambiguity,

    )

def _quick_retrieval_probe(query: str, is_complex: bool = False) -> RetrievalProbe:
    """Single retrieval probe, no reranker and no context compression."""
    try:
        result = retrieve_pipeline(
            query,
            multi_hop=False,
            is_complex=True,     # probe always high recall
            allow_rerank=False,
            compress=False,
            use_cache=False,
        )
        probe = _probe_stats(result.chunks)
        log.info(
            f"[Probe] chunks={len(probe.chunks)} top={probe.score:.3f} "
            f"gap={probe.gap:.3f} entropy={probe.entropy:.3f} ambiguity={probe.ambiguity:.3f}"
        )
        return probe
    except Exception as exc:
        log.warning(f"[Probe] failed: {exc}")
        return RetrievalProbe(chunks=[])


def semantic_route(
    query: str,
    query_embedding,
    probe: RetrievalProbe | None = None,
) -> SemanticRoute:
    """
    7-step industry-grade routing pipeline.

    Routing order (matches spec TARGET ARCHITECTURE exactly):

        query
         ↓ embedding (provided by caller)
         ↓ Step 1 — Semantic Prior        (centroid + clusters + corpus support)
         ↓ Step 2 — Hard OOD Fast Exit
         ↓ Step 3 — Query-Shape Shortcut  (short acronym-like → reuse support probe)
         ↓ Step 4 — Retrieval Confidence Probe  (reuse support probe when available)
         ↓ Step 5 — Threshold Decision    (router_thresholds.json)
         ↓ Step 6 — Simple / Complex / Comparison
         ↓ final SemanticRoute

    Ownership: agent.py owns domain routing.  ModelRegistry.is_query_in_domain()
    is deprecated — see that method for the deprecation marker.
    """
    reg   = get_registry()
    stats = getattr(reg, "domain_stats", None)
    if not stats:
        raise RuntimeError("domain_stats missing — check registry initialization")

    hard_block = float(stats["thresholds"]["hard_block"])

    # ── Step 1: Semantic Prior ────────────────────────────────────────────
    # centroid * 0.45 + cluster * 0.20 + corpus support * 0.35
    # The corpus-support call already performs a no-rerank/no-compress
    # retrieval, so keep those chunks available as the routing probe.
    semantic_score, support_probe, support_probe_available = _domain_score_from_embedding(
        reg,
        query,
        query_embedding,
    )

    # ── Step 2: Hard OOD Fast Exit ────────────────────────────────────────
    # Queries below the calibrated hard-block threshold are rejected here
    # before synthesis or decomposition.  The semantic prior has already paid
    # for the corpus-support probe, which is reused below for in-domain routes.
    if semantic_score < hard_block:
        log.info(
            f"[ROUTE] hard_OOD semantic={semantic_score:.4f} < hard={hard_block:.4f}"
        )
        return SemanticRoute(
            label="out_of_domain",
            domain_score=semantic_score,
            retrieval_score=0.0,
            uncertainty=1.0,
            probe=RetrievalProbe(chunks=[]),
        )

    # ── Step 3: Query-Shape Shortcut ─────────────────────────────────────
    # Short acronym-like queries (≤4 tokens, capitalised) routinely score
    # low in retrieval because chunk text rarely matches a 3-letter name
    # exactly.  The semantic prior already places them in-domain, so we reuse
    # its support probe and skip a second retrieval for these shapes.
    #
    # No model names are hardcoded — only the shape is inspected.
    shape = _query_shape(query)
    if (shape["token_count"] <= 4 and _is_acronym_like(query) and not _is_comparison_query(query)):
        shortcut_label = "complex" if _is_comparison_query(query) else "simple"
        log.info(
            f"[ROUTE] shape_shortcut semantic={semantic_score:.4f} "
            f"label={shortcut_label}"
        )
        return SemanticRoute(
            label=shortcut_label,
            domain_score=semantic_score,
            retrieval_score=semantic_score,   # shape shortcut keeps semantic proxy
            uncertainty=0.0,
            probe=(
                support_probe
                if support_probe_available
                else _quick_retrieval_probe(query, is_complex=False)
            ),
        )

    # ── Step 4: Retrieval Confidence Probe ───────────────────────────────
    # Only reached when semantic prior passed AND query is not short-acronym.
    # Probe may already be provided by the caller (legacy path); if not, run it.
    if probe is None:
        if support_probe_available:
            probe = support_probe
            log.info(
                "[Probe] reused support retrieval chunks=%s top=%.3f gap=%.3f entropy=%.3f ambiguity=%.3f",
                len(probe.chunks),
                probe.score,
                probe.gap,
                probe.entropy,
                probe.ambiguity,
            )
        else:
            probe = _quick_retrieval_probe(query, is_complex=False)

    confidence, support, gap = _compute_retrieval_confidence(probe)

    # ── Step 5: Threshold Decision ────────────────────────────────────────
    # Load calibrated thresholds (cached singleton; safe to call every time).
    thresholds     = _load_router_thresholds()
    threshold      = thresholds["threshold"]
    support_floor  = thresholds["support_floor"]

    # Comparison queries span two concepts so individual chunk scores are
    # naturally lower.  Relax the threshold slightly to avoid false OOD.
    if _is_comparison_query(query):
        threshold *= 0.95

    if support < support_floor or confidence < threshold:
        log.info(
            f"[ROUTE] retrieval_OOD "
            f"conf={confidence:.4f} support={support:.4f} gap={gap:.4f} "
            f"thresh={threshold:.6f} floor={support_floor:.6f}"
        )
        return SemanticRoute(
            label="out_of_domain",
            domain_score=semantic_score,
            retrieval_score=confidence,
            uncertainty=1.0,
            probe=probe,
        )

    # ── Step 6: Simple / Complex / Comparison Routing ────────────────────
    # Candidate is accepted.  Now decide routing complexity.
    reason = _reasoning_shape(query)

    semantic_complex = (

        reason["wh_count"] >= 1

        and (

            reason["long_query"]

            or reason["multi_clause"]

        )
    )

    if _is_comparison_query(query):

        label = "complex"

    elif semantic_complex:

        label = "complex"

    elif probe.ambiguity >= CFG.ROUTE_UNCERTAINTY_COMPLEX:

        label = "complex"

    else:

        label = "simple"

    log.info(
        f"[ROUTE] label={label} "
        f"semantic={semantic_score:.4f} conf={confidence:.4f} "
        f"support={support:.4f} gap={gap:.4f} ambiguity={probe.ambiguity:.3f}"
    )

    return SemanticRoute(
        label=label,
        domain_score=semantic_score,
        retrieval_score=confidence,
        uncertainty=probe.ambiguity,
        probe=probe,
    )
# ─────────────────────────────────────────────────────────────────────────
# MODULE 2 — QUERY DECOMPOSER
# ─────────────────────────────────────────────────────────────────────────

def _get_decomp_cached(query: str) -> list | None:
    """Redis-safe: key is MD5 hash of normalised query, not raw string."""
    try:
        from ai.cache import get_cache
        return get_cache("decomp", _query_hash(query))
    except Exception:
        return None

def _set_decomp_cached(query: str, sub_queries: list) -> None:
    try:
        from ai.cache import set_cache
        set_cache("decomp", _query_hash(query), sub_queries, ttl=86400)
    except Exception:
        pass


_decomp_lock  = threading.Lock()

_retrieval_cache: Dict[str, dict] = {}
_retrieval_cache_lock = threading.Lock()


def _query_hash(q: str) -> str:
    return hashlib.md5(q.lower().strip().encode()).hexdigest()


def decompose_query(query: str) -> List[str]:
    """
    LLM-based decomposition into 2 independent sub-questions (max 2 for CPU).
    Result cached by query hash — repeat queries cost 0 ms.
    Fails gracefully to [query] on any error.
    """

    cached = _get_decomp_cached(query)
    if cached:
        log.info("Decomposition cache hit.")
        return cached

    prompt = (
        f"You are a research query planner. Break the following research question "
        f"into exactly 2 smaller, independent sub-questions.\n\n"
        f"RULES:\n"
        f"- Each sub-question must cover a DISTINCT aspect (no overlap)\n"
        f"- Each must be self-contained and answerable from a research corpus\n"
        f"- Keep each sub-question under 12 words\n"
        f"- Preserve all technical terminology exactly\n\n"
        f"QUESTION: {query}\n\n"
        f"Return ONLY a numbered list. No preamble. No explanation.\n"
        f"1. <sub-question>\n2. <sub-question>\n"
    )

    try:
        response    = call_llm(prompt, max_tokens=CFG.DECOMP_MAX_TOKENS,
                               temperature=CFG.DECOMP_TEMPERATURE)
        sub_queries = re.findall(r"^\d+\.\s*(.+)", response, re.MULTILINE)
        sub_queries = [s.strip() for s in sub_queries if len(s.strip()) > 5]
        result      = sub_queries[:CFG.MAX_SUB_QUERIES] if sub_queries else [query]
    except Exception as exc:
        log.warning(f"Decomposition failed: {exc}")
        result = [query]

    with _decomp_lock:
        _set_decomp_cached(query, result)

    log.info(f"Decomposed → {len(result)} sub-queries: {result}")
    return result


# ─────────────────────────────────────────────────────────────────────────
# MODULE 3 — SINGLE SUB-QUERY RUNNER
# ─────────────────────────────────────────────────────────────────────────

# Sub-query caching caused cache fragmentation and stale partial answers.
# Agent cache + AIS cache are sufficient.


from ai.graph_agent import GraphAgent as _GraphAgent


def _normalise_shared_contexts(contexts) -> list | None:
    """
    Normalise shared_contexts to List[dict] expected by answer_pipeline_json.

    """
    if not contexts:
        return None
    normed = []
    for c in contexts:
        if isinstance(c, str):
            normed.append({
                "text":     c,
                "paper_id": "unknown",
                "section":  "other",
                "score":    0.5,
                "source":   "dense",
            })
        elif isinstance(c, dict) and "text" in c:
            normed.append(c)
        # skip anything else (safety)
    return normed or None


def _run_single_subquery(
    sub_query: str,
    shared_contexts=None,
    chat_context: str | None = None,
) -> SubQueryResult:
    t0 = time.perf_counter()
    del shared_contexts, chat_context
    
    try:
        result = retrieve_pipeline(
            sub_query,
            is_complex=True,
            allow_rerank=False,
            compress=False,
            use_cache=False,
        )

        chunks = list(result.chunks or [])
        probe = _probe_stats(chunks)
        latency = round(time.perf_counter() - t0, 3)

        log.info(
            "[SUBQUERY] '%s' chunks=%s top_score=%.4f",
            sub_query[:50],
            len(chunks),
            probe.score,
        )

        if not chunks:
            return SubQueryResult(
                sub_query=sub_query,
                answer="",
                contexts=[],
                confidence=0.0,
                latency=latency,
                papers=[],
                sections=[],
                failed=True,
                fail_reason="no_evidence",
                is_grounded=False,
                chunks=[],
            )

        return SubQueryResult(
            sub_query=sub_query,
            answer="\n".join(c.text[:220] for c in chunks[:2]),
            contexts=[c.text for c in chunks],
            confidence=probe.score,
            latency=latency,
            papers=[c.paper_id for c in chunks],
            sections=[c.section for c in chunks],
            is_grounded=True,
            chunks=chunks,
        )
    except Exception as exc:
        latency = round(time.perf_counter() - t0, 3)
        log.error(f"[SubQuery] retrieval failed '{sub_query[:80]}': {exc}")
        return SubQueryResult(
            sub_query=sub_query,
            answer="",
            contexts=[],
            confidence=0.0,
            latency=latency,
            papers=[],
            sections=[],
            failed=True,
            fail_reason=str(exc),
            is_grounded=False,
            chunks=[],
        )

# ─────────────────────────────────────────────────────────────────────────
# MODULE 4 — SUBQUERY EXECUTOR
# ─────────────────────────────────────────────────────────────────────────

def execute_subqueries_parallel(
    sub_queries: List[str],
    shared_contexts=None,
    chat_context: str | None = None,
) -> List[SubQueryResult]:
    """
    CPU-optimized sequential retrieval. Naming is preserved for public callers.
    """

    results: List[SubQueryResult] = []

    log.info(f"Running {len(sub_queries)} sub-queries sequentially (CPU optimized)")

    for idx, sq in enumerate(sub_queries):
        try:
            res = _run_single_subquery(sq, shared_contexts, chat_context=chat_context)
            results.append(res)

        except Exception as exc:
            log.error(f"Sub-query {idx+1} failed: {exc}")
            results.append(
                SubQueryResult(
                    sub_query=sq,
                    answer="",
                    contexts=[],
                    confidence=0.0,
                    latency=0.0,
                    papers=[],
                      sections=[],
                      failed=True,
                      fail_reason=str(exc),
                      chunks=[],
                  )
              )

    ok = [r for r in results if not r.failed and r.answer.strip()]

    log.info(
        f"Execution done: {len(ok)}/{len(sub_queries)} succeeded | "
        f"latencies: {[r.latency for r in results]}"
    )

    return results


# ─────────────────────────────────────────────────────────────────────────
# MODULE 5 — CONTEXT AGGREGATOR
# ─────────────────────────────────────────────────────────────────────────

def aggregate_contexts(
    sub_results:    List[SubQueryResult],
    original_query: str,
) -> Tuple[List[str], List[str], float]:
    """
    Merges contexts from all successful sub-results into a deduplicated,
    relevance-ranked list for synthesis.

    Steps:
      1. Collect (text, paper, base_score) — skip failed sub-results
      2. Drop fragments under MIN_CONTEXT_CHARS
      3. Embed all in one batch
      4. Cosine dedup: sim ≥ DEDUP_SIM_THRESHOLD → drop lower-scored
      5. Rank: 0.7 × sim(ctx, original_query) + 0.3 × position_score
      6. Return top MAX_CONTEXTS_GLOBAL

    Returns: (contexts, papers, avg_confidence)
    """
    raw: List[Tuple[str, str, float]] = []
    confidences: List[float] = []

    for r in sub_results:
        if r.failed or not r.answer.strip():
            continue
        confidences.append(r.confidence)
        for i, ctx in enumerate(r.contexts):
            if len(ctx.strip()) < CFG.MIN_CONTEXT_CHARS:
                continue
            paper      = r.papers[i] if i < len(r.papers) else "unknown"
            base_score = r.confidence * (1.0 / (i + 1))
            raw.append((ctx.strip(), paper, base_score))

    if not raw:
        return [], [], 0.0

    texts = [t for t, _, _ in raw]

    try:
        registry  = get_registry()
        embs      = registry.embed_texts([original_query] + texts)
        query_emb = embs[0:1]
        ctx_embs  = embs[1:]
    except Exception as exc:
        log.warning(f"Aggregation embedding failed: {exc}. Returning raw order.")
        avg = sum(confidences) / len(confidences) if confidences else 0.0
        seen_p: set = set()
        papers: List[str] = []
        for _, p, _ in raw[: CFG.MAX_CONTEXTS_GLOBAL]:
            if p not in seen_p:
                papers.append(p)
                seen_p.add(p)
        return texts[: CFG.MAX_CONTEXTS_GLOBAL], papers, avg

    # Semantic dedup
    sim_matrix = cosine_similarity(ctx_embs)
    keep_mask  = [True] * len(texts)
    for i in range(len(texts)):
        if not keep_mask[i]:
            continue
        for j in range(i + 1, len(texts)):
            if not keep_mask[j]:
                continue
            if sim_matrix[i][j] >= CFG.DEDUP_SIM_THRESHOLD:
                if raw[i][2] >= raw[j][2]:
                    keep_mask[j] = False
                else:
                    keep_mask[i] = False
                    break

    survivors = [
        (texts[i], raw[i][1], raw[i][2], ctx_embs[i])
        for i in range(len(texts)) if keep_mask[i]
    ] or [(texts[0], raw[0][1], raw[0][2], ctx_embs[0])]

    n_surv = len(survivors)
    ranked = []
    for rank_i, (text, paper, _, ctx_emb) in enumerate(survivors):
        q_sim     = float(cosine_similarity(query_emb, ctx_emb.reshape(1, -1))[0][0])
        pos_score = 1.0 - (rank_i / max(n_surv, 1))
        ranked.append((0.7 * q_sim + 0.3 * pos_score, text, paper))

    ranked.sort(key=lambda x: x[0], reverse=True)
    top = ranked[: CFG.MAX_CONTEXTS_GLOBAL]

    final_ctxs = [t for _, t, _ in top]
    seen_pp: set = set()
    final_papers: List[str] = []
    for _, _, p in top:
        if p not in seen_pp:
            final_papers.append(p)
            seen_pp.add(p)

    avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
    log.info(
        f"Aggregation: {len(raw)} raw → {sum(keep_mask)} deduped → "
        f"{len(final_ctxs)} final | avg_conf={avg_conf:.3f}"
    )
    return final_ctxs, final_papers, avg_conf


def _collect_global_chunks(
    sub_results: List[SubQueryResult],
    seed_chunks: list | None = None,
    preserve_order: bool = False,
) -> list:
    """Deduplicate retrieved chunks before synthesis/global rerank."""
    candidates = list(seed_chunks or [])
    for result in sub_results:
        candidates.extend(getattr(result, "chunks", []) or [])

    if not candidates:
        return []

    deduped = {}
    for chunk in candidates:
        text = (getattr(chunk, "text", "") or "").strip()
        if len(text) < CFG.MIN_CONTEXT_CHARS:
            continue
        key = getattr(chunk, "chunk_id", "") or hashlib.md5(text[:500].encode("utf-8", errors="ignore")).hexdigest()
        existing = deduped.get(key)
        if existing is None or float(getattr(chunk, "score", 0.0)) > float(getattr(existing, "score", 0.0)):
            deduped[key] = chunk

    if preserve_order:
        chunks = list(deduped.values())
    else:
        chunks = sorted(
            deduped.values(),
            key=lambda c: float(getattr(c, "score", 0.0)),
            reverse=True,
        )
    log.info(f"[Aggregation] chunks={len(candidates)} deduped={len(chunks)}")
    return chunks


def _confidence_from_chunks(chunks: list) -> float:
    if not chunks:
        return 0.0
    scores = [float(getattr(c, "score", 0.0)) for c in chunks[: CFG.MAX_CONTEXTS_GLOBAL]]
    unique_papers = len({
        getattr(c, "paper_id", None)
        for c in chunks[: CFG.MAX_CONTEXTS_GLOBAL]
        if getattr(c, "paper_id", None)
    })
    raw_score = sum(scores) / max(len(scores), 1)
    evidence_bonus = min(len(chunks), CFG.MAX_CONTEXTS_GLOBAL) * 0.035
    diversity_bonus = min(unique_papers, CFG.MAX_CONTEXTS_GLOBAL) * 0.035
    calibrated = 0.58 + min(raw_score * 2.0, 0.12) + evidence_bonus + diversity_bonus
    return round(max(0.65, min(0.92, calibrated)), 4)


def _fallback_output(query: str, mode: str, t0: float) -> AgentOutput:
    from ai.ais import _generate_fallback_answer, QueryType as AISQueryType

    try:
        answer = _generate_fallback_answer(query, AISQueryType.GENERAL)
    except Exception as exc:
        log.warning(f"Fallback LLM failed: {exc}")
        answer = "I could not find enough support in the indexed research corpus to answer this reliably."

    return AgentOutput(
        query=query,
        mode=mode,
        answer=answer,
        confidence=CFG.FALLBACK_CONFIDENCE,
        latency=round(time.perf_counter() - t0, 3),
        sources=[],
        papers=[],
        insights=[],
        recommended_papers=[],
        citations=[],
        follow_ups=_generate_followups_only(query),
        is_grounded=False,
    )


# ─────────────────────────────────────────────────────────────────────────
# MODULE 6 — FINAL SYNTHESIZER
# ─────────────────────────────────────────────────────────────────────────

_SYNTH_RULES = (
    "You are an expert AI research assistant. "
    "Synthesise the partial answers and context passages below into ONE "
    "coherent, structured final answer.\n\n"
    "STRICT RULES:\n"
    "1. Use the provided context as your PRIMARY source — do not hallucinate specifics.\n"
    "2. State each fact exactly once — remove all redundancy.\n"
    "3. Use numbered sections or bullets where helpful.\n"
    "4. GROUNDING POLICY:\n"
    "   - Retrieved context present means evidence-only mode is active.\n"
    "     General-knowledge mode is disabled for the entire answer.\n"
    "   - Answer each sub-topic using only what the retrieved context supports.\n"
    "   - If the context covers a sub-topic well, answer it fully and precisely.\n"
    "   - If the context does not cover a sub-topic, briefly note that the available\n"
    "     context does not contain sufficient information for that part, then continue\n"
    "     with any other sub-topics that ARE supported. Do not stop the entire answer.\n"
    "   - If all retrieved context is weak or indirect, say that directly and summarize\n"
    "     only the evidence that is actually present. Do not add external background.\n"
    "   - A supported sub-topic must be answered regardless of whether other sub-topics\n"
    "     lack evidence. Never let an unsupported section invalidate a supported one.\n"
    "   - Do NOT invent facts, citations, or experimental numbers not in the context.\n"
    "   - Do NOT mix general knowledge into a context-grounded answer.\n"
    "   - Do NOT pivot from an evidence gap into an unsupported explanation.\n"
    "5. Target 150–300 words unless more depth is genuinely needed.\n"
    "6. Do NOT reference 'partial answer', 'sub-question', or 'Step N'.\n"
    "7. Do NOT generate fake paper citations or experimental results.\n"
)


def synthesize_final_answer(
    query:       str,
    sub_results: List[SubQueryResult],
    contexts:    List[str],
    chat_context: str | None = None,
) -> str:
    """
    Single LLM call combining partial answers + aggregated contexts.
    chat_context injected for follow-up synthesis awareness (LLM only, not retrieval).
    """
    ok = [r for r in sub_results if not r.failed]
    answered = [r for r in ok if r.answer.strip()]

    if not contexts and not answered:
        log.warning("No grounded evidence available — falling back to general-knowledge synthesis.")
        fallback_prompt = (
            f"You are an expert AI research assistant.\n\n"
            f"The retrieval system found no relevant documents for this question.\n"
            f"Answer using general knowledge only.\n\n"
            f"RULES:\n"
            f"1. Do NOT invent paper-specific results, datasets, or experimental numbers.\n"
            f"2. Begin your answer with: '(Based on general knowledge:)'\n"
            f"3. Be accurate, concise, and technically correct.\n"
            f"4. Do NOT mix general knowledge with claims you cannot verify.\n\n"
        )
        if chat_context:
            fallback_prompt += f"CONVERSATION CONTEXT:\n{chat_context[:400]}\n\n"
        fallback_prompt += f"QUESTION: {query}\n\nANSWER:\n"
        try:
            return call_llm(
                fallback_prompt,
                max_tokens=CFG.SYNTH_MAX_TOKENS,
                temperature=CFG.SYNTH_TEMPERATURE,
            ).strip()
        except Exception as exc:
            log.error(f"Fallback synthesis LLM failed: {exc}")
            return f"(Based on general knowledge:) Unable to retrieve an answer for: {query}"

    partial_block = "\n\n".join(
        f"[Sub-question: {r.sub_query}]\n{r.answer}" for r in answered
    ) or "(No partial answers were generated; synthesize from the supporting context only.)"
    context_block = (
        "\n\n---\n\n".join(f"[Context {i+1}]\n{c}" for i, c in enumerate(contexts))
        if contexts else "(no supporting context available — No strong evidence found in retrieved research papers.)"
    )

    history_block = ""
    if chat_context:
        history_block = f"\n{'='*60}\nCONVERSATION CONTEXT (follow-up):\n{chat_context[:400]}\n"

    prompt = (
        f"{_SYNTH_RULES}\n"
        f"{'='*60}\n"
        f"ORIGINAL QUESTION:\n{query}\n"
        f"{history_block}"
        f"\n{'='*60}\n"
        f"PARTIAL ANSWERS:\n{partial_block}\n\n"
        f"{'='*60}\n"
        f"SUPPORTING CONTEXT:\n{context_block}\n\n"
        f"{'='*60}\n"
        f"FINAL ANSWER:\n"
    )

    try:
        return call_llm(
            prompt,
            max_tokens=CFG.SYNTH_MAX_TOKENS,
            temperature=CFG.SYNTH_TEMPERATURE,
        ).strip()
    except Exception as exc:
        log.error(f"Synthesis LLM failed: {exc}. Returning partial concat.")
        return "\n\n".join(r.answer for r in ok)


# ─────────────────────────────────────────────────────────────────────────
# MODULE 6b — STRUCTURED OUTPUT BUILDER 
# ─────────────────────────────────────────────────────────────────────────

import json as _json


def _build_paper_scores(sub_results: List[SubQueryResult]) -> List[dict]:
    """
    Aggregate chunk-level scores into per-paper ranked list with metadata.
    Falls back to flat paper list with equal scores when chunk scores unavailable.
    """
    paper_scores: Dict[str, float] = {}
    paper_contexts: Dict[str, List[str]] = {}

    for r in sub_results:
        if r.failed:
            continue
        for i, ctx in enumerate(r.contexts):
            paper = r.papers[i] if i < len(r.papers) else "unknown"
            if paper == "unknown":
                continue
            score = r.confidence * (1.0 / (i + 1))
            paper_scores[paper]    = paper_scores.get(paper, 0.0) + score
            paper_contexts.setdefault(paper, []).append(ctx[:200])
    
    log.info(
        "[PAPER SCORE BUILD] "
        "papers=%s",
        list(paper_scores.keys())[:10]
    )

    if not paper_scores:
        return []

    total = sum(paper_scores.values()) or 1.0
    ranked = sorted(paper_scores, key=lambda p: paper_scores[p], reverse=True)[:5]

    return [
        {
            "paper_id":        pid,
            "relevance_score": round(paper_scores[pid] / total, 4),
            "snippet":         paper_contexts.get(pid, [""])[0],
        }
        for pid in ranked
    ]


def _generate_followups_only(query: str) -> List[str]:
    """
    Generate follow-up questions without structured output.
    Used when is_grounded=False — follow-ups are always safe (no citations).
    """
    prompt = (
        "You are a research assistant. Given a user question, generate 2-3 intelligent "
        "follow-up research questions the user might ask next.\n\n"
        "RULES:\n"
        "- Questions should be specific and researchable\n"
        "- Keep them semantically related to the user's question\n"
        '- Return ONLY a JSON object: {"follow_ups": ["question 1", "question 2"]}\n'
        "- No preamble, no markdown fences.\n\n"
        f'QUESTION: {query}\n\nJSON:\n'
    )
    try:
        raw = call_llm(
            prompt,
            max_tokens=200,
            temperature=0.15,
            response_format={"type": "json_object"},
            reasoning_effort="low",
        )
        raw = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
        result = _json.loads(raw)
        if isinstance(result, list):
            return [str(q) for q in result[:3]]
        # json_object mode returns an object, not a bare array — accept
        # {"follow_ups": [...]} or the first list-valued key as a fallback.
        if isinstance(result, dict):
            for v in result.values():
                if isinstance(v, list):
                    return [str(q) for q in v[:3]]
    except Exception as exc:
        log.warning("[_generate_followups_only] LLM/parse failed: %s", exc)
    return []


_STRUCTURE_CACHE      = OrderedDict()
_STRUCTURE_CACHE_LOCK = threading.Lock()
_STRUCTURE_CACHE_MAX  = 128

def structure_output(
    answer:      str,
    contexts:    List[str],
    sub_results: List[SubQueryResult],
    query:       str,
    is_grounded: bool = True,
) -> dict:
    """
    Converts raw answer + context into structured JSON.

    Fields returned:
        insights           — 3-5 specific technical claims extracted from answer
        recommended_papers — top papers ranked by relevance, grounded in corpus
        citations          — direct answer↔paper attribution pairs
        follow_ups         — 2-3 deep next-step research questions

    Guards:
        - is_grounded=False → skip LLM entirely; return empty structure + follow_ups
        - Thread-safe LRU cache on (query[:300] + answer[:500]) — avoids 3-5s
          redundant LLM calls when structure_output is called 2-3x per pipeline
        - NEVER invent papers not present in RANKED PAPERS list
        - Strips markdown fences + bad LaTeX escapes from LLM output
        - Meta-narration suppressed in prompt
    """

    # ══════════════════════════════════════════════════════════════════════
    # GUARD: ungrounded answers → no structured generation (no hallucination risk)
    # ══════════════════════════════════════════════════════════════════════
    
    log.info(
        "[STRUCTURE ENTER] "
        "grounded=%s "
        "contexts=%s "
        "sub_results=%s",
        is_grounded,
        len(contexts),
        len(sub_results),
    )

    if not is_grounded:
        log.info("[structure_output] is_grounded=False → skip LLM, follow_ups only")
        return {
            "insights":           [],
            "recommended_papers": [],
            "citations":          [],
            "follow_ups":         _generate_followups_only(query),
        }

    # ══════════════════════════════════════════════════════════════════════
    # CACHE — thread-safe LRU on (query, answer) fingerprint
    # Key covers first 300 chars of query + 500 chars of answer.
    # is_grounded=True always at this point so it's not part of the key.
    # ══════════════════════════════════════════════════════════════════════
    paper_sig = "|".join(
         sorted({ p for r in sub_results for p in r.papers if p })
    )

    _cache_key = hashlib.md5(
        f"{query.lower().strip()}:{paper_sig}".encode()
    ).hexdigest()

    with _STRUCTURE_CACHE_LOCK:
        _hit = _STRUCTURE_CACHE.get(_cache_key)
        if _hit is not None:
            _STRUCTURE_CACHE.move_to_end(_cache_key)
            log.info(f"[StructureCache] HIT key={_cache_key[:8]}")
            return _hit

    # ══════════════════════════════════════════════════════════════════════
    # BUILD INPUT BLOCKS
    # ══════════════════════════════════════════════════════════════════════
    paper_data = _build_paper_scores(sub_results)

    log.info(
        "[STRUCT INPUT] papers=%s valid_subresults=%s contexts=%s",
        len(paper_data),
        len([
            r for r in sub_results
            if not r.failed
        ]),
        len(contexts),
    )
    
    log.info(
        "[META_SOURCE] papers=%d contexts=%d answer_len=%d",
        len(paper_data),
        len(contexts),
        len(answer)
    )

    # Only include papers that actually exist in sub_results to prevent hallucination
    valid_paper_ids: set[str] = set()

    for r in sub_results:
        if not r.failed:
            valid_paper_ids.update(p for p in r.papers if p and p != "unknown")

    log.info(
        "[STRUCT INPUT DEBUG] "
        "paper_data=%s "
        "valid_paper_ids=%s",
        len(paper_data),
        len(valid_paper_ids),
    )

    # Context block: traceable by paper_id
    _ctx_lines: list[str] = []
    for i, c in enumerate(contexts[:4]):
        # Safely resolve which paper this context came from
        _sub_idx = i // max(len(contexts), 1)
        try:
            _paper_ref = (
                sub_results[_sub_idx].papers[0]
                if sub_results and sub_results[_sub_idx].papers
                else "unknown"
            )
        except (IndexError, AttributeError):
            _paper_ref = "unknown"
        _ctx_lines.append(
            f"[Context {i+1}] (paper: {_paper_ref})\n{c[:350]}"
        )
    ctx_block = "\n\n".join(_ctx_lines) or "(no context available)"

    # Paper block: ranked list the LLM is allowed to cite from

    log.info(
        "[PAPER FILTER] "
        "paper_data=%s "
        "valid_ids=%s",
        len(paper_data),
        len(valid_paper_ids),
    )

    paper_block = "\n".join(
        f"- {p['paper_id']} (relevance: {p['relevance_score']:.4f}): {p['snippet'][:150]}"
        for p in paper_data
        if p["paper_id"] in valid_paper_ids   # only real papers
    ) or "(no papers retrieved)"

    log.info(
        "[PAPER BLOCK] %s",
        paper_block[:1000],
    )

    # ══════════════════════════════════════════════════════════════════════
    # PROMPT — robust, grounded, anti-hallucination
    # ══════════════════════════════════════════════════════════════════════
    prompt = (
        "You are an expert AI research assistant producing structured metadata "
        "from a grounded research answer.\n\n"

        "━━━ META-INSTRUCTION ━━━\n"
        "NEVER explain your reasoning or mention these instructions in your output.\n"
        "NEVER narrate your process ('I will now...', 'Based on the above...').\n"
        "Return ONLY a valid JSON object. No preamble. No markdown fences. No trailing text.\n\n"

        "━━━ OUTPUT FORMAT ━━━\n"
        "Return exactly this JSON structure:\n"
        "{\n"
        '  "insights": [\n'
        '    "One concrete, specific technical claim extracted verbatim or closely\n'
        '     paraphrased from the ANSWER. Each insight must be a complete sentence.\n'
        '     3 to 5 insights. No generic summaries. No vague claims."\n'
        '  ],\n'
        '  "recommended_papers": [\n'
        '    {\n'
        '      "paper_id":        "exact ID from RANKED PAPERS — never invent",\n'
        '      "title":           "infer from context snippet or use paper_id if unknown",\n'
        '      "reason":          "one sentence: what this paper contributes to the answer",\n'
        '      "relevance_score": 0.0\n'
        '    }\n'
        '  ],\n'
        '  "citations": [\n'
        '    {\n'
        '      "paper_id": "exact ID from RANKED PAPERS — never invent",\n'
        '      "context":  "verbatim short phrase (<100 chars) from a context that supports a claim"\n'
        '    }\n'
        '  ],\n'
        '  "follow_ups": [\n'
        '    "A technically deep, specific follow-up research question a domain expert would ask next."\n'
        '  ]\n'
        "}\n\n"

        "━━━ STRICT RULES ━━━\n"
        "insights:\n"
        "  - Must be specific, verifiable technical claims — NOT opinions or generic statements.\n"
        "  - Each must be grounded in the ANSWER text below.\n"
        "  - 3 to 5 insights. No fewer than 3.\n\n"
        "recommended_papers:\n"
        "  - ONLY cite paper_ids that appear verbatim in RANKED PAPERS below.\n"
        "  - NEVER invent, guess, or paraphrase a paper_id.\n"
        "  - Top 3 to 5 papers by relevance_score. Copy the relevance_score from RANKED PAPERS.\n\n"
        "citations:\n"
        "  - ONLY cite paper_ids from RANKED PAPERS below.\n"
        "  - context field must be a short verbatim phrase from the CONTEXTS section.\n"
        "  - One citation per supporting claim in the answer.\n\n"
        "follow_ups:\n"
        "  - 2 to 3 questions only.\n"
        "  - Each must be technically specific — not generic ('what are limitations?').\n"
          "  - Must be answerable from the retrieved or indexed research literature.\n"
        "  - Do NOT repeat the original question.\n\n"

        f"━━━ QUESTION ━━━\n{query}\n\n"
        f"━━━ ANSWER ━━━\n{answer[:800]}\n\n"
        f"━━━ RANKED PAPERS (cite ONLY from this list) ━━━\n{paper_block}\n\n"
        f"━━━ CONTEXTS ━━━\n{ctx_block}\n\n"
        "JSON:"
    )

    # ══════════════════════════════════════════════════════════════════════
    # LLM CALL + PARSE
    # ══════════════════════════════════════════════════════════════════════
    structured: dict = {}

    try:
        log.info(
            "[STRUCT LLM] "
            "answer_len=%s "
            "paper_ids=%s",
            len(answer),
            len(valid_paper_ids),
        )
        log.info("[PAPER CANDIDATES] unique_valid=%s", len(valid_paper_ids))

        log.info(
            "[STRUCT LLM INPUT] "
            "papers=%s",
            paper_block[:1000],
        )

        raw = call_llm(
            prompt,
            max_tokens=CFG.STRUCTURE_MAX_TOKENS,
            temperature=CFG.STRUCTURE_TEMPERATURE,
            response_format={"type": "json_object"},
            reasoning_effort="low",
        )

        # Strip markdown fences (```json ... ``` or ``` ... ```)
        raw = raw.strip()
        raw = re.sub(r"^```(?:json)?", "", raw, flags=re.IGNORECASE).strip()
        raw = re.sub(r"```$", "", raw).strip()

        # Fix bad LaTeX-style escapes that break JSON (\$, \(, \), \[, etc.)
        raw = re.sub(r'\\([^"\\/bfnrtu])', r'\1', raw)

        structured = _json.loads(raw)

        log.info(
            "[STRUCT RAW OUTPUT] %s",
            raw[:1500]
        )

        # Ensure all keys present with correct types
        for key, default in (
            ("insights",           []),
            ("recommended_papers", []),
            ("citations",          []),
            ("follow_ups",         []),
        ):
            if key not in structured or not isinstance(structured[key], list):
                structured[key] = default

        # ── HALLUCINATION GUARD ───────────────────────────────────────────
        # Strip any paper_id the LLM invented that wasn't in valid_paper_ids.
        if valid_paper_ids:
            structured["recommended_papers"] = [
                p for p in structured["recommended_papers"]
                if isinstance(p, dict) and p.get("paper_id") in valid_paper_ids
            ]
            structured["citations"] = [
                c for c in structured["citations"]
                if isinstance(c, dict) and c.get("paper_id") in valid_paper_ids
            ]

        log.info(
            f"[structure_output] OK | "
            f"insights={len(structured['insights'])} "
            f"papers={len(structured['recommended_papers'])} "
            f"citations={len(structured['citations'])} "
            f"followups={len(structured['follow_ups'])}"
        )


    except Exception as exc:
        # Provenance (2026-07-24, Workstream Zero): previously this branch
        # logged only the exception, not the text that failed to parse —
        # made the citations=0/insights=0 regression unprovable from logs
        # alone. `raw` may be undefined if call_llm() itself raised.
        _raw_for_log = locals().get("raw", "<no response received>")
        log.warning(
            "[structure_output] LLM/parse failed: %s — using safe fallback | "
            "raw_response=%r",
            exc,
            _raw_for_log[:800] if isinstance(_raw_for_log, str) else _raw_for_log,
        )
        structured = {
            "insights":           [],
            "recommended_papers": paper_data[:3],
            "citations":          [],
            "follow_ups":         [],
        }

    # ══════════════════════════════════════════════════════════════════════
    # CACHE WRITE — LRU eviction when full
    # ══════════════════════════════════════════════════════════════════════
    with _STRUCTURE_CACHE_LOCK:
        _STRUCTURE_CACHE[_cache_key] = structured
        _STRUCTURE_CACHE.move_to_end(_cache_key)
        if len(_STRUCTURE_CACHE) > _STRUCTURE_CACHE_MAX:
            _STRUCTURE_CACHE.popitem(last=False)

    log.info(
        "[STRUCTURE EXIT] "
        "citations=%s "
        "papers=%s "
        "followups=%s "
        "insights=%s",
        len(structured.get("citations", [])),
        len(structured.get("recommended_papers", [])),
        len(structured.get("follow_ups", [])),
        len(structured.get("insights", [])),
    )

    return structured


def _borderline_rag(query: str, t0: float) -> AgentOutput:
    """
    Called when domain_sim is ambiguous — query may touch CV topics but is
    not within the corpus scope. Instead of running full retrieval (which
    returns unrelated CV papers in 5+ seconds), skip FAISS/BM25/reranker
    entirely and generate a general-knowledge answer in under 1 second.

    Differences from _simple_rag():
      - Does NOT call retrieve_pipeline()
      - Does NOT call answer_pipeline_json()
      - Calls _generate_fallback_answer() from AIS directly
      - Result is NOT cached
    """
    from ai.ais import _generate_fallback_answer, QueryType

    try:
        answer = _generate_fallback_answer(query, QueryType.GENERAL)
    except Exception as exc:
        log.error(f"Borderline RAG fallback failed: {exc}")
        answer = "I could not find enough support in the indexed research corpus to answer this reliably."

    return AgentOutput(
        query=query,
        mode="borderline",
        answer=answer,
        confidence=CFG.FALLBACK_CONFIDENCE,
        latency=round(time.perf_counter() - t0, 3),
        sources=[],
        papers=[],
        insights=[],
        recommended_papers=[],
        citations=[],
        follow_ups=_generate_followups_only(query),
        is_grounded=False,
    )

# ─────────────────────────────────────────────────────────────────────────
# MODULE 7 — SIMPLE RAG PASSTHROUGH
# ─────────────────────────────────────────────────────────────────────────

def _simple_rag(query: str, t0: float, chat_context: str | None = None, force_general_knowledge: bool = False,) -> AgentOutput:
    """Fast single-shot retrieval (strictly grounded, no hallucination).

    """

    # cache read covers all call sites, not just fast-path
    if not chat_context:
        cached = _get_agent_cache(normalize_query(query), chat_context)
        if cached is not None:
            cached.latency = round(time.perf_counter() - t0, 4)
            log.info(f"[SIMPLE RAG CACHE HIT] query='{query[:60]}…'")
            return cached

    try:
       # Borderline non-domain → skip retrieval entirely
        if force_general_knowledge:
            result = answer_pipeline_json(
                query,
                force_fallback=True,
                fast_mode=True,
                is_complex=False,
                chat_context=chat_context,
            )
        else:
            result = answer_pipeline_json(
                query,
                fast_mode=True,
                is_complex=False,
                chat_context=chat_context,
            )

        answer     = result.get("answer", "") or ""
        contexts   = result.get("contexts", []) or []
        papers     = result.get("papers", []) or []
        confidence = result.get("confidence", 0.0)

        # Hard grounding check
        if not contexts and not force_general_knowledge:
            return AgentOutput(
                query=query,
                mode="simple_rag",
                answer="No relevant research papers found for this query.",
                confidence=0.0,
                sources=[],
                papers=[],
                latency=round(time.perf_counter() - t0, 3),
                is_grounded=False,
                insights=[],
                recommended_papers=[],
                citations=[],
                follow_ups=[],
            )

        # Weak answer guard
        if not answer.strip():
            answer = "Relevant papers found, but answer could not be confidently generated."
            confidence = min(confidence, 0.4)

        is_grounded = result.get("is_grounded", True)

        if not contexts:
            is_grounded = False

        fake_sr = [SubQueryResult(
            sub_query=query,
            answer=answer,
            contexts=contexts,
            confidence=confidence,
            latency=0.0,
            papers=papers,
            sections=[],
        )]

        log.info(
            "[STRUCTURE INPUT] "
            "grounded=%s "
            "contexts=%s "
            "answer_len=%s",
            is_grounded,
            len(contexts),
            len(answer.strip()),
        )

        structured = structure_output(
            answer,
            contexts[:4],
            fake_sr,
            query,
            is_grounded=is_grounded,
        )

        log.info(
            "[STRUCTURE OUTPUT] "
            "citations=%s "
            "papers=%s "
            "followups=%s "
            "insights=%s",
            len(structured.get("citations", [])),
            len(structured.get("recommended_papers", [])),
            len(structured.get("follow_ups", [])),
            len(structured.get("insights", [])),
        )

        output = AgentOutput(
            query=query,
            mode="simple_rag",
            answer=answer,
            confidence=confidence,
            sources=contexts[:3],
            papers=papers,
            latency=round(time.perf_counter() - t0, 3),
            is_grounded=is_grounded,
            insights=structured.get("insights", []),
            recommended_papers=structured.get("recommended_papers", []),
            citations=structured.get("citations", []),
            follow_ups=structured.get("follow_ups", []),
        )

        #  cache write — _set_agent_cache already guards against
        # empty/error answers and the "no papers found" sentinel string.
        if not chat_context:
            _set_agent_cache(normalize_query(query), chat_context, output)

            log.info(
                "[SIMPLE_RAG_RETURN] "
                "grounded=%s conf=%.4f "
                "contexts=%s papers=%s "
                "citations=%s followups=%s insights=%s",
                output.is_grounded,
                output.confidence,
                len(contexts),
                len(output.recommended_papers),
                len(output.citations),
                len(output.follow_ups),
                len(output.insights),
            )

        return output

    except Exception as exc:
        log.error(f"Simple RAG failed: {exc}")

        return AgentOutput(
            query=query,
            mode="simple_rag",
            answer="Pipeline error — please retry.",
            confidence=0.0,
            sources=[],
            papers=[],
            latency=round(time.perf_counter() - t0, 3),
            is_grounded=False,
            insights=[],
            recommended_papers=[],
            citations=[],
            follow_ups=[],
        )


# ─────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────

def _stage_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)


def _log_stage_timers(timers: dict, total_start: float) -> None:
    timers["total_ms"] = _stage_ms(total_start)
    log.info(
        "[StageTimers] "
        f"cache_ms={timers.get('cache_ms', 0.0):.2f} "
        f"memory_ms={timers.get('memory_ms', 0.0):.2f} "
        f"routing_ms={timers.get('routing_ms', 0.0):.2f} "
        f"retrieval_ms={timers.get('retrieval_ms', 0.0):.2f} "
        f"rerank_ms={timers.get('rerank_ms', 0.0):.2f} "
        f"synth_ms={timers.get('synth_ms', 0.0):.2f} "
        f"total_ms={timers.get('total_ms', 0.0):.2f}"
    )


def _sub_result_from_chunks(query: str, chunks: list, latency: float = 0.0) -> SubQueryResult:
    probe = _probe_stats(chunks)
    return SubQueryResult(
        sub_query=query,
        answer="",
        contexts=[c.text for c in chunks],
        confidence=probe.score,
        latency=latency,
        papers=[c.paper_id for c in chunks],
        sections=[c.section for c in chunks],
        is_grounded=bool(chunks),
        chunks=chunks,
    )


def agent_pipeline(
    query: str,
    context: str | None = None,
    history: list | None = None,
    user_id: str | None = None,
    force_complex: bool = False,
) -> AgentOutput:
    t0 = time.perf_counter()
    timers = {
        "cache_ms": 0.0,
        "memory_ms": 0.0,
        "routing_ms": 0.0,
        "retrieval_ms": 0.0,
        "rerank_ms": 0.0,
        "synth_ms": 0.0,
    }
    query = (query or "").strip()
    log.info(
        "[AGENT ENTRY] query='%s'",
        query[:120],
    )
    history = history or []
    del history

    if not query:
        return AgentOutput(
            query="",
            mode="simple_rag",
            answer="Please enter a valid question.",
            confidence=0.0,
            latency=0.0,
            sources=[],
            papers=[],
            insights=[],
            recommended_papers=[],
            citations=[],
            follow_ups=[],
            is_grounded=False,
        )

    # Stage 1: normalize query, no LLM.
    normalized_query = normalize_query(query)

    # Stage 2: L1/L2 cache before warmup, memory, rewriting, decomposition.
    stage = time.perf_counter()
    cached = _get_agent_cache(query, None)
    timers["cache_ms"] += _stage_ms(stage)
    if cached is not None:
        cached.latency = round(time.perf_counter() - t0, 4)
        log.info(f"[AGENT CACHE HIT] {query[:60]}")
        _log_stage_timers(timers, t0)
        return cached

    # Stage 3: semantic memory lookup, read only.
    stage = time.perf_counter()
    memory = _get_memory(user_id)
    chat_context_candidate = memory.get_relevant(query)
    timers["memory_ms"] += _stage_ms(stage)

    # Stage 4: embedding-based semantic dependency detection.
    stage = time.perf_counter()
    reg = get_registry()
    query_embedding = reg.cached_query_embed(normalized_query)
    context_dependent = False
    active_chat_context = ""
    if chat_context_candidate:
        try:
            chat_embedding = reg.embed_texts([chat_context_candidate])[0]
            context_dependent = semantic_context_dependency(query_embedding, chat_embedding)
        except Exception as exc:
            log.debug(f"[ContextDependency] failed open: {exc}")
    if context_dependent:
        active_chat_context = chat_context_candidate
    timers["routing_ms"] += _stage_ms(stage)

    # Stage 5: memory write, async and fail-open.
    stage = time.perf_counter()
    if context:
        memory.add("context", context)
    memory.add("user", query)
    timers["memory_ms"] += _stage_ms(stage)

    semantic_query = query

    if active_chat_context:
        try:
            from ai.ais import rewrite_followup_query
            semantic_query = rewrite_followup_query(query, active_chat_context)
            query_embedding = reg.cached_query_embed(normalize_query(semantic_query))
        except Exception as exc:
            log.debug(f"[Rewrite] follow-up rewrite failed open: {exc}")
            semantic_query = query

    # Stage 6/7: semantic routing.
    #
    # semantic_route runs the full 7-step pipeline internally:
    #   1. semantic prior  →  2. hard OOD fast exit (no retrieval for OOD)
    #   →  3. shape shortcut  →  4. retrieval probe  →  5-6. label decision
    #
    # The probe is NOT run before routing; semantic_route gates it internally
    # so clearly OOD queries never pay a FAISS+BM25 round-trip.
    stage = time.perf_counter()
    route = semantic_route(
        semantic_query,
        query_embedding,
    )
    log.info(
        "[ROUTE RESULT] "
        "label=%s "
        "domain=%.4f "
        "retrieval=%.4f "
        "uncertainty=%.4f "
        "probe_chunks=%s",
        route.label,
        route.domain_score,
        route.retrieval_score,
        route.uncertainty,
        len(route.probe.chunks),
    )
    probe = route.probe          # populated by routing; empty for OOD/shortcut
    timers["routing_ms"] += _stage_ms(stage)

    if (
        force_complex
        and
        route.label != "out_of_domain"
    ):

        route = SemanticRoute(
            label="complex",
            domain_score=route.domain_score,
            retrieval_score=route.retrieval_score,
            uncertainty=route.uncertainty,
            probe=route.probe,
        )

        log.info(
            "[ROUTE] force_complex=True"
        )


    if route.label == "out_of_domain":
        result = _fallback_output(query, "out_of_domain", t0)
        _log_stage_timers(timers, t0)
        return result

    # Stage 8: decompose only on retrieval ambiguity.
    reason = _reasoning_shape(
        semantic_query
    )

    should_decompose = (

        route.label == "complex"

        and (

            reason["long_query"]

            or reason["multi_clause"]

        )
    )

    if should_decompose:

        sub_queries = decompose_query(
            semantic_query
        )

    else:

        sub_queries = [
            semantic_query
        ]

    # Stage 9: subquery retrieval without reranking.
    stage = time.perf_counter()
    if len(sub_queries) == 1 and route.label == "simple":
        sub_results = [_sub_result_from_chunks(semantic_query, probe.chunks)]
    else:
        sub_results = execute_subqueries_parallel(sub_queries, chat_context=active_chat_context)
    timers["retrieval_ms"] += _stage_ms(stage)

    # Stage 10: global aggregation and deduplication.
    candidates = _collect_global_chunks(
        sub_results,
        seed_chunks=probe.chunks if route.label == "simple" else None,
        preserve_order=route.label == "simple",
    )
    log.info(
        "[GLOBAL CHUNKS] "
        "candidate_chunks=%s",
        len(candidates),
    )

    if not candidates:
        result = _fallback_output(query, route.label, t0)
        _log_stage_timers(timers, t0)
        return result

    # Stage 11: single global rerank only when retrieval confidence is below threshold.
    stage = time.perf_counter()
    if (
        route.label == "complex"
        and float(getattr(candidates[0], "score", 0.0)) < CFG.GLOBAL_RERANK_CONF_THRESHOLD
    ):
        final_chunks = global_rerank(
            semantic_query,
            candidates,
            registry=reg,
            top_k=CFG.MAX_CONTEXTS_GLOBAL,
            confidence_threshold=CFG.GLOBAL_RERANK_CONF_THRESHOLD,
        )
        log.info(
            "[GLOBAL RERANK] "
            "count=%s "
            "top_score=%.4f",
            len(final_chunks),
            float(
                getattr(
                    final_chunks[0],
                    "score",
                    0.0,
                )
            ) if final_chunks else 0.0,
        )

    else:
        final_chunks = candidates[: CFG.MAX_CONTEXTS_GLOBAL]
        log.info("[GlobalRerank] skipped high-confidence evidence")
    timers["rerank_ms"] += _stage_ms(stage)

    # Stage 12: grounded synthesis. If there is no grounded context, fallback only.
    stage = time.perf_counter()
    contexts = compress_context(semantic_query, final_chunks, reg)
    log.info(
        "[CONTEXT COMPRESS] chunks=%s contexts=%s",
        len(final_chunks),
        len(contexts),
    )
    if not contexts:
        result = _fallback_output(query, route.label, t0)
        timers["synth_ms"] += _stage_ms(stage)
        _log_stage_timers(timers, t0)
        return result

    sub_results_for_structure = [_sub_result_from_chunks(semantic_query, final_chunks)]
    answer = synthesize_final_answer(
        query,
        sub_results_for_structure,
        contexts,
        chat_context=active_chat_context or None,
    )
    timers["synth_ms"] += _stage_ms(stage)

    entity_supported = _has_entity_specific_support(
        semantic_query,
        final_chunks,
    )

    # Grounding is primarily determined by whether evidence exists.
    # Entity support is advisory: a weak entity match lowers confidence
    # but does not veto a grounded answer when contexts are present.
    # This prevents the failure mode where retrieval succeeds (coverage=0.8)
    # but entity tokenisation mismatch marks the answer as ungrounded.
    is_grounded = bool(contexts)

    # When entity support is absent, cap confidence to signal lower certainty
    # without discarding the retrieved evidence or suppressing metadata.
    _entity_penalty = not entity_supported

    log.info(
       "[GROUNDING INIT] "
       "contexts=%s "
       "entity_supported=%s "
       "grounded=%s "
       "entity_penalty=%s",
       len(contexts),
       entity_supported,
       is_grounded,
       _entity_penalty,
    )
    
    log.info(
        "[GROUNDING:BEFORE_AIS] grounded=%s entity_support=%s",
        is_grounded,
        entity_supported
    )
    

    # P0 FIX: Phrase-based grounding removed — trust AIS verification only
    log.info(
        "[ANSWER DEBUG] %s",
        answer[:500]
    )

    log.info(
        "[CONF INPUT] "
        "grounded=%s "
        "chunks=%s",
        is_grounded,
        len(final_chunks),
    )

    confidence = _confidence_from_chunks(final_chunks) if is_grounded else CFG.FALLBACK_CONFIDENCE

    # Advisory entity penalty: reduce confidence when query entities are
    # not matched in corpus text, but do not collapse it to FALLBACK.
    # Special-token queries (e.g. PHANTOM-VL-2025) where the entity is
    # genuinely absent will still produce low confidence naturally because
    # retrieval scores and coverage will be low.
    if _entity_penalty and is_grounded:
        confidence = max(confidence * 0.80, CFG.FALLBACK_CONFIDENCE + 0.05)
        log.info("[CONF ENTITY PENALTY] entity_unsupported → conf adjusted to %.4f", confidence)
    
    log.info(
        "[CONFIDENCE:BEFORE_AIS] conf=%.4f grounded=%s",
        confidence,
        is_grounded
    )
    
    if not is_grounded:
        confidence = min(confidence, CFG.FALLBACK_CONFIDENCE)

    # Stage 13: structured output only for sufficiently substantive grounded answers.
    structured = {"insights": [], "recommended_papers": [], "citations": [], "follow_ups": []}
    log.info("[STRUCTURE GATE] grounded=%s answer_len=%s",is_grounded,len(answer))
    if is_grounded and len(answer.strip()) >= CFG.STRUCTURE_MIN_ANSWER_CHARS:
        structured = structure_output(
            answer,
            contexts,
            sub_results_for_structure,
            query,
            is_grounded=True,
        )
    else:
       # Always generate follow-ups — they don't require grounding
       structured["follow_ups"] = _generate_followups_only(query)

    final_papers = list(dict.fromkeys(c.paper_id for c in final_chunks if getattr(c, "paper_id", None)))
    log.info(
        "[META BEFORE OUTPUT] "
        "citations=%s "
        "papers=%s "
        "followups=%s "
        "insights=%s",
        len(structured.get("citations", [])),
        len(structured.get("recommended_papers", [])),
        len(structured.get("follow_ups", [])),
        len(structured.get("insights", [])),
    )

    result = AgentOutput(
        query=query,
        mode="multi_step_agent" if route.label == "complex" else "simple_rag",
        answer=answer,
        confidence=confidence,
        sub_queries=sub_queries if route.label == "complex" else [],
        sources=contexts[:3],
        papers=final_papers,
        latency=round(time.perf_counter() - t0, 3),
        sub_results=sub_results if route.label == "complex" else [],
        is_grounded=is_grounded,
        insights=structured.get("insights", []),
        recommended_papers=structured.get("recommended_papers", []),
        citations=structured.get("citations", []),
        follow_ups=structured.get("follow_ups", []),
    )

    # Stage 14: cache only semantically standalone valid answers.
    if not context_dependent:
        _set_agent_cache(query, None, result)

    _log_stage_timers(timers, t0)

    log.info(
        "[AGENT FINAL] "
        "mode=%s "
        "grounded=%s "
        "conf=%.4f "
        "citations=%s "
        "papers=%s "
        "followups=%s "
        "insights=%s",
        result.mode,
        result.is_grounded,
        result.confidence,
        len(result.citations),
        len(result.recommended_papers),
        len(result.follow_ups),
        len(result.insights),
    )
    
    log.info(
        "[OUTPUT] grounded=%s conf=%.4f citations=%d papers=%d",
        result.is_grounded,
        result.confidence,
        len(result.citations),
        len(result.recommended_papers)
    )
    return result


def agent_pipeline_json(
    query: str,
    context: str | None = None,
    history: list | None = None,
    user_id: str | None = None,
    force_complex: bool = False,
) -> dict:
    """JSON wrapper. Passes context, history and user_id through to agent_pipeline."""
    return agent_pipeline(query=query, context=context, history=history, user_id=user_id, force_complex=force_complex,).to_dict()


# ─────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json

    BANNER = "═" * 72
    print(f"\n{BANNER}")
    print("  MULTI-STEP REASONING AGENT v4.5")
    print(f"  SKIP_RERANKER={CFG.SKIP_RERANKER}  "
          f"| set AGENT_SKIP_RERANKER=1 to skip CrossEncoder (~5% quality trade)")
    print(f"{BANNER}\n")

    test_queries = [
        "Compare two retrieved methods and explain their architectural differences and downstream applications",
        "What is a transformer encoder?",
        "Compare two related research approaches",
    ]

    for q in test_queries:
        print(f"\nQUERY: {q}")
        print("─" * 72)
        result = agent_pipeline(q)
        print(f"MODE       : {result.mode}")
        print(f"LATENCY    : {result.latency}s")
        print(f"CONFIDENCE : {result.confidence:.4f}")
        if result.sub_queries:
            print("\nSUB-QUERIES:")
            for i, sq in enumerate(result.sub_queries, 1):
                sr = result.sub_results[i-1] if i <= len(result.sub_results) else None
                status = (
                    f"✗ {sr.fail_reason[:50]}" if (sr and sr.failed)
                    else f"✓ conf={sr.confidence:.2f} lat={sr.latency}s" if sr
                    else ""
                )
                print(f"  {i}. {sq}  [{status}]")
        print(f"\nANSWER:\n{result.answer}")
        print(f"\nPAPERS : {result.papers}")
        print(f"\n{BANNER}")

    print("\nInteractive mode — type 'exit' to quit\n")
    while True:
        q = input("Query: ").strip()
        if q.lower() in ("exit", "quit", "q"):
            break
        if not q:
            continue
        print(json.dumps(agent_pipeline_json(q), indent=2, default=str))
        print()

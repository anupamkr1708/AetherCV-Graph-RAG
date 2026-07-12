#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════╗
║         PRODUCTION RETRIEVAL SYSTEM v3.2                        ║
║                                                                 ║
╠══════════════════════════════════════════════════════════════════╣
║  ✔ BGE query prefix — applied at retrieval layer ONLY          ║
║  ✔ Query normalisation (lower, punct-strip, whitespace)        ║
║  ✔ Multi-Query Expansion (type-aware, 4–6 diverse queries)     ║
║  ✔ Hybrid Dense (FAISS) + Sparse (BM25, regex tokenizer)       ║
║  ✔ Score normalisation before RRF fusion                       ║
║  ✔ RRF Fusion + Section-Aware Boosting (corpus-tuned)          ║
║  ✔ Diversity Filtering — max 3 chunks/paper, cosine gate       ║
║  ✔ Cross-Encoder Reranking — only complex AND low_conf         ║
║  ✔ Sentence-Level Context Compression (embedding-ranked)       ║
║  ✔ Iterative / Multi-Hop Retrieval (keyword-driven followup)   ║
║  ✔ Singleton ModelRegistry — models loaded once, cached        ║
║  ✔ Extensive logging for monitoring and debugging               ║
"""

import os

# ── OFFLINE MODE ─────────────────────────────────────────────────────────────
# os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
# os.environ.setdefault("HF_HUB_OFFLINE", "1")
# os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

# Emergency kill-switch for the CrossEncoder reranker on memory-constrained
# deployments. ai/agent.py's AgentConfig already defines AGENT_SKIP_RERANKER
# and prints it in CLI diagnostics ("set AGENT_SKIP_RERANKER=1 to skip
# CrossEncoder"), but nothing ever actually checked it — the flag was
# silently non-functional. Reading the same env var here (rather than
# importing ai.agent, which would create a circular import) keeps this a
# single, independent, honest toggle. Defaults to "0" — unless an operator
# explicitly opts in, behavior is unchanged.
SKIP_RERANKER = os.environ.get("AGENT_SKIP_RERANKER", "0") == "1"
# ─────────────────────────────────────────────────────────────────────────────

import faiss
import pickle
import numpy as np
import re
import time
import hashlib
import logging
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
from sklearn.metrics.pairwise import cosine_similarity
# graph_agent imported lazily inside functions to avoid circular import

_REGISTRY_LOCK = threading.Lock()

# ─────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("RetrievalSystem")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

INDEX_PATH     = "data/faiss_index.bin"
ID_MAP_PATH    = "data/id_map.pkl"
EMBED_MODEL    = "BAAI/bge-base-en-v1.5"
RERANKER_MODEL = "BAAI/bge-reranker-base"

# Documents were embedded WITHOUT this prefix.
# Queries MUST use it. Applied in embed_queries() ONLY.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

RRF_K            = 60
ITERATIVE_ROUNDS = 1

# ── FAST PATH (simple queries) ───────────────────────────────
FAST_TOP_K_FAISS     = 6
FAST_TOP_K_SPARSE    = 2
FAST_TOP_K_DIVERSITY = 3
FAST_TOP_K_RERANK    = 4

# ── DEEP PATH (complex queries) ──────────────────────────────
DEEP_TOP_K_FAISS     = 12
DEEP_TOP_K_SPARSE    = 6
DEEP_TOP_K_DIVERSITY = 6
DEEP_TOP_K_RERANK    = 5

# ── Shared defaults (backwards-compat) ───────────────────────
TOP_K_FAISS      = DEEP_TOP_K_FAISS
TOP_K_SPARSE     = DEEP_TOP_K_SPARSE
TOP_K_DIVERSITY  = DEEP_TOP_K_DIVERSITY
TOP_K_RERANK     = DEEP_TOP_K_RERANK

# ── v4.0: relaxed diversity — less aggressive filtering ───────
SIM_THRESHOLD    = 0.92
MAX_CHUNKS_PAPER = 3

# ── Reranker constraints ──────────────────────────────────────
# CrossEncoder on CPU: ~1.5–2s per pair. 3 pairs ≈ 4.5–6s vs 4 pairs ≈ 6–8s.
# Saves ~1.5s per rerank call with minimal quality impact.
MAX_RERANK_CANDIDATES  = 3

# Reranker gate: skip if top chunk score already exceeds this.
# Only run CE when BOTH complex AND top score < this threshold.
# This avoids paying 4.5–6s CE cost when retrieval is already high-confidence.
RERANK_SKIP_SCORE_GATE = 0.80

# ── Minimum context guarantee ────────────────────────────────
MIN_FINAL_CHUNKS = 4

# ── Section weights — tuned to corpus distribution ──────────
SECTION_WEIGHTS: dict[str, float] = {
    "abstract":        1.35,
    "introduction":    1.20,
    "conclusion":      1.18,
    "method":          1.15,
    "results":         1.12,
    "overview":        1.08,
    "implementation":  1.06,
    "ablation":        1.04,
    "discussion":      1.03,
    "related":         1.02,
    "limitations":     1.00,
    "future":          1.00,
    "supplementary":   0.75,
    "appendix":        0.70,
    "references":      0.40,
    "other":           1.00,   # neutral — do NOT penalise
}

_PUNCT_RE      = re.compile(r"[^\w\s]")
_WHITESPACE_RE = re.compile(r"\s+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_TOKEN_RE      = re.compile(r"\b[a-z0-9][a-z0-9]{2,}\b")

# ─────────────────────────────────────────────
# DATA TYPES
# ─────────────────────────────────────────────

class QueryType(Enum):
    DEFINITION   = "definition"
    METHOD       = "method"
    COMPARISON   = "comparison"
    APPLICATION  = "application"
    GENERAL      = "general"


@dataclass
class RetrievedChunk:
    chunk_id:  str
    paper_id:  str
    text:      str
    section:   str              = "other"
    score:     float            = 0.0
    source:    str              = "dense"
    embedding: Optional[object] = None


@dataclass
class RetrievalResult:
    query:            str
    chunks:           list[RetrievedChunk]
    contexts:         list[str]
    papers:           list[str]
    sections:         list[str]
    latency:          float
    query_type:       QueryType            = QueryType.GENERAL
    expanded_queries: list[str]            = field(default_factory=list)
    is_grounded:      bool                 = True   # False = no corpus hits

# ─────────────────────────────────────────────
# MODEL REGISTRY  (Singleton — loaded once)
# ─────────────────────────────────────────────

from functools import lru_cache

class ModelRegistry:
    _instance: Optional["ModelRegistry"] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

            cls._instance._initialized = False

        # ---- startup-safe defaults ----
            cls._instance.domain_centroid = None
            cls._instance.domain_clusters = None
            cls._instance.domain_cluster_weights = None
            cls._instance.domain_stats = None

        return cls._instance

    def initialize(self) -> None:
        if self._initialized:
            return

        with _REGISTRY_LOCK:
            if self._initialized:
                return

            if not hasattr(self, "faiss_index"):
                log.info("Loading FAISS index ...")
                self.faiss_index = faiss.read_index(INDEX_PATH)

            if not hasattr(self, "id_map"):
                log.info("Loading id_map ...")
                with open(ID_MAP_PATH, "rb") as f:
                    raw = pickle.load(f)

                if isinstance(raw, dict):
                    max_idx = max(raw.keys()) if raw else -1
                    id_list = [{}] * (max_idx + 1)
                    for k, v in raw.items():
                        id_list[k] = v if isinstance(v, dict) else {}
                    self.id_map = id_list
                elif isinstance(raw, list):
                    self.id_map = raw
                else:
                    raise TypeError("id_map must be list or dict")

            if not hasattr(self, "embed_model"):
                log.info("Loading embedding model ...")
                self.embed_model = SentenceTransformer(EMBED_MODEL)

            if not hasattr(self, "reranker"):
                log.info("Reranker deferred — loads on first use (lazy).")
                self.reranker = None
            if not hasattr(self, "_reranker_lock"):
                self._reranker_lock = threading.Lock()

            if not hasattr(self, "bm25"):
                log.info("Building BM25 ...")
                corpus_tokens = []

                for doc in self.id_map:
                    if not isinstance(doc, dict) or not doc:
                        corpus_tokens.append(["__pad__"])
                        continue

                    text = doc.get("clean_text") or doc.get("text", "")
                    tokens = _TOKEN_RE.findall(text.lower()) if text else []
                    corpus_tokens.append(tokens if tokens else ["__pad__"])

                self.bm25 = BM25Okapi(corpus_tokens)

            # ── TEXT CACHE (must be before centroid — embed_texts() uses it) ──
            if not hasattr(self, "_text_cache"):
                from collections import OrderedDict
                self._text_cache = OrderedDict()

            # ── DOMAIN CENTROID (load from disk, compute if missing) ─────────
            # PRODUCTION OPTIMIZATION: Pre-computed offline via compute_domain_centroid.py
            # Eliminates 4-5 minute startup time. Loads in < 10ms from .npy file.
            if getattr(self, "domain_centroid", None) is None:
                base_dir = os.path.dirname(os.path.dirname(__file__))

                centroid_path = os.path.join(base_dir, "data", "domain_centroid.npy")

                if os.path.exists(centroid_path):
                    # Load pre-computed centroid (FAST: < 10ms)
                    try:
                        self.domain_centroid = np.load(centroid_path)
                        log.info(f"Domain centroid loaded from cache ({centroid_path})")
                    except Exception as e:
                        log.warning(f"Failed to load cached centroid: {e} — will compute")
                        self.domain_centroid = None
                
                # If no cached centroid, compute on-the-fly (SLOW: 2-5 min)
                if self.domain_centroid is None:
                    log.warning("No cached centroid found — computing on startup (SLOW!)")
                    log.warning("Run: python compute_domain_centroid.py to pre-compute")
                    try:
                        sample_texts = []

                        for doc in self.id_map:
                            if isinstance(doc, dict):
                                text = doc.get("clean_text") or doc.get("text", "")
                                if text and len(text) > 50:
                                    sample_texts.append(text[:200])

                                if len(sample_texts) >= 2000:
                                    break

                        if sample_texts:
                            embs = self.embed_texts(sample_texts)
                            self.domain_centroid = embs.mean(axis=0)
                            norm = np.linalg.norm(self.domain_centroid)
                            if norm > 0:
                                self.domain_centroid /= norm
                            log.info(f"Domain centroid computed from {len(sample_texts)} docs.")
                            
                            # Save for next time
                            try:
                                os.makedirs(os.path.dirname(centroid_path), exist_ok=True)
                                np.save(centroid_path, self.domain_centroid)
                                log.info(f"Centroid cached to {centroid_path}")
                            except Exception as e:
                                log.warning(f"Failed to save centroid cache: {e}")
                        else:
                            self.domain_centroid = None
                            log.warning("No docs found for centroid.")

                    except Exception as e:
                        log.warning(f"Domain centroid failed: {e}")
                        self.domain_centroid = None 

            data_dir = os.path.join(base_dir,"data")

            clusters_path = os.path.join(data_dir, "domain_clusters.npy")

            if os.path.exists(clusters_path):
                self.domain_clusters = np.load(
                    clusters_path
                )

            else:
                self.domain_clusters = None

            weights_path = os.path.join(
                data_dir,
                "domain_cluster_weights.npy",
            )

            if os.path.exists(weights_path):

                self.domain_cluster_weights = np.load(
                    weights_path
                )

            else:
                self.domain_cluster_weights = None

            stats_path = os.path.join(
                data_dir,
                "domain_stats.json",
            )

            if os.path.exists(stats_path):

                import json

                with open(stats_path, "r", encoding="utf-8") as f:
                    self.domain_stats = json.load(f)

            else:
                self.domain_stats = {
                        "thresholds": {
                            "hard_block": 0.68,
                            "borderline": 0.73,
                        }
                    }

            log.info("Domain artifacts loaded.")

            self._initialized = True
            log.info("ModelRegistry ready.\n")

    def is_query_in_domain(self, query: str, threshold: float = 0.25) -> bool:
        # deprecated — agent.py owns domain routing
        # This method is preserved for backward compatibility only.
        # All routing decisions go through agent.semantic_route() which
        # implements the full 7-step pipeline (semantic prior + retrieval
        # confidence probe + threshold gating from router_thresholds.json).
        if getattr(self, "domain_centroid", None) is None:
            return True

        try:
            q_emb = self.cached_query_embed(query)
            score = float(np.dot(q_emb, self.domain_centroid))

            log.info(f"[DomainCheck] sim={score:.3f}")

            return score >= threshold

        except Exception as e:
            log.warning(f"Domain check failed: {e}")
            return True

    def get_reranker(self):
        """Double-checked locking — loads CrossEncoder ONCE per process."""
        if SKIP_RERANKER:
            raise RuntimeError(
                "Reranker disabled via AGENT_SKIP_RERANKER=1 — refusing to load CrossEncoder."
            )
        if self.reranker is None:
            with self._reranker_lock:
                if self.reranker is None:
                    log.info("Loading reranker ONCE (lazy, CPU) ...")
                    self.reranker = CrossEncoder(
                        RERANKER_MODEL,
                        device="cpu",
                    )
                    log.info("Reranker loaded and cached.")
        return self.reranker

    @lru_cache(maxsize=2000)
    def cached_query_embed(self, text: str):
        return self.embed_model.encode(
            [BGE_QUERY_PREFIX + text],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]

    def embed_queries(self, queries: list[str]) -> np.ndarray:
        return np.array([
            self.cached_query_embed(q) for q in queries
        ])

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return self._batch_encode(texts, self._text_cache)

    def _batch_encode(self, texts, cache):
        results = []
        to_encode_idx = []
        to_encode_txt = []

        for i, t in enumerate(texts):
            if len(t) > 500:
                t = t[:500]
            key = hashlib.md5(t.encode("utf-8", errors="ignore")).hexdigest()
            if key in cache:
                results.append((i, cache[key]))
            else:
                to_encode_idx.append(i)
                to_encode_txt.append(t)

        if to_encode_txt:
            vecs = self.embed_model.encode(
                to_encode_txt,
                normalize_embeddings=True,
                batch_size=32,
                show_progress_bar=False,
            )

            for pos, (orig_idx, txt) in enumerate(zip(to_encode_idx, to_encode_txt)):
                key = hashlib.md5(txt.encode("utf-8", errors="ignore")).hexdigest()
                cache[key] = vecs[pos]
                if len(cache) > 8000:              # hard cap — evict oldest 1000
                    for _ in range(1000):
                        cache.popitem(last=False)
                results.append((orig_idx, vecs[pos]))

        results.sort(key=lambda x: x[0])
        return np.array([r for _, r in results])

    def warmup(self):
        """
        Pre-warms the query-embedding cache using the already-resident embed
        model. Deliberately does NOT touch the reranker anymore (see the
        OOM/502 incident report) — forcing the CrossEncoder to construct on
        every single process start turns an occasional, request-triggered
        ~1.1-1.5GB allocation into a guaranteed one on every restart, which
        is fatal on memory-constrained deployments. The reranker now loads
        purely on first real demand from rerank()/global_rerank() below, or
        never at all if AGENT_SKIP_RERANKER=1 is set.
        """
        sample_queries = [
            "research concept overview",
            "model architecture method",
            "evaluation results analysis",
        ]
        for q in sample_queries:
            self.cached_query_embed(q)


# ─────────────────────────────────────────────
# MODULE 0 — QUERY NORMALISATION
# ─────────────────────────────────────────────

def normalize_query(query: str) -> str:
    q = query.lower()
    q = _PUNCT_RE.sub(" ", q)
    q = _WHITESPACE_RE.sub(" ", q).strip()
    return q


# ─────────────────────────────────────────────
# MODULE 1 — QUERY UNDERSTANDING
# ─────────────────────────────────────────────

# retrieval_system.py

import hashlib
import threading

_intent_cache: dict = {}
_intent_cache_lock = threading.Lock()

_INTENT_PROMPT = """Classify this research query into exactly ONE category.

Categories:
- DEFINITION: asking what something is, what it means, asking for an explanation of a concept
- METHOD: asking how something works, algorithm details, architecture, training procedures  
- COMPARISON: comparing two or more things, asking differences, trade-offs, pros/cons
- APPLICATION: asking about use cases, benchmarks, real-world performance, results
- GENERAL: everything else

Query: {query}

Reply with ONLY the category name. No explanation. No punctuation."""

def classify_query(query: str) -> QueryType:
    """
    LLM-based intent classifier. Result cached by query hash forever.
    Falls back to GENERAL on any failure — never crashes.
    """
    key = hashlib.md5(query.lower().strip().encode()).hexdigest()

    with _intent_cache_lock:
        if key in _intent_cache:
            return _intent_cache[key]

    # Try Redis cache too
    try:
        from ai.cache import get_cache
        cached = get_cache("intent", key)
        if cached:
            result = QueryType(cached)
            with _intent_cache_lock:
                _intent_cache[key] = result
            return result
    except Exception:
        pass

    # Call LLM
    try:
        from ai.llm_utils import call_llm
        raw = call_llm(
            _INTENT_PROMPT.format(query=query),
            max_tokens=5,
            temperature=0.0,   # deterministic
        ).strip().upper()

        # Map to QueryType
        _MAP = {
            "DEFINITION":  QueryType.DEFINITION,
            "METHOD":      QueryType.METHOD,
            "COMPARISON":  QueryType.COMPARISON,
            "APPLICATION": QueryType.APPLICATION,
            "GENERAL":     QueryType.GENERAL,
        }
        result = _MAP.get(raw, QueryType.GENERAL)


    except Exception as e:
        log.warning(f"Intent classifier LLM failed: {e} — defaulting to GENERAL")
        result = QueryType.GENERAL

    # Cache in memory + Redis
    with _intent_cache_lock:
        _intent_cache[key] = result
    try:
        from ai.cache import set_cache
        set_cache("intent", key, result.value, ttl=86400 * 7)  # 7 days
    except Exception:
        pass

    log.info(f"Intent classified: '{query[:50]}' → {result.value}")
    return result

# ─────────────────────────────────────────────
# MODULE 2 — MULTI-QUERY EXPANSION
# ─────────────────────────────────────────────

_EXPANSION_TEMPLATES: dict[QueryType, list[str]] = {
      QueryType.DEFINITION: [
          "{q}",
          "definition and concept of {q}",
          "{q} overview introduction background",
          "{q} explained formally",
          "what is {q} in research context",
      ],
    QueryType.METHOD: [
        "{q}",
        "{q} algorithm architecture design",
        "{q} training procedure implementation",
        "{q} methodology technical details",
        "how {q} works step by step",
        "{q} model components operations",
    ],
    QueryType.COMPARISON: [
        "{q}",
        "{q} comparison analysis",
        "{q} advantages disadvantages trade-offs",
        "{q} performance benchmark evaluation",
        "{q} differences similarities",
    ],
    QueryType.APPLICATION: [
        "{q}",
        "{q} real world applications use cases",
        "{q} experimental results performance",
        "{q} deployed systems evaluation",
        "{q} downstream tasks benchmarks",
    ],
    QueryType.GENERAL: [
        "{q}",
        "{q} overview explanation",
        "{q} method approach technique",
        "{q} results applications",
        "{q} comparison analysis evaluation",
    ],
}


def expand_query(query: str, query_type: QueryType, is_complex: bool = True) -> list[str]:
    """
    Generates 3–4 semantically diverse query variants (simple) or
    4–5 variants (complex). Input should be normalised. Deduplicates strictly.
    """
    templates = _EXPANSION_TEMPLATES.get(
        query_type, _EXPANSION_TEMPLATES[QueryType.GENERAL]
    )
    seen, unique = set(), []
    for t in templates:
        e = t.format(q=query)
        if e not in seen:
            seen.add(e)
            unique.append(e)
    if not is_complex:
        limit = 3
    else:
        limit = 5
    return unique[:limit]


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def _is_garbage(text: str) -> bool:
    if not text or len(text) < 40:
        return True
    return (sum(c.isalpha() for c in text) / len(text)) < 0.45


def _section_boost(section: str) -> float:
    sec = (section or "other").lower().strip()
    if sec in SECTION_WEIGHTS:
        return SECTION_WEIGHTS[sec]
    for key, weight in SECTION_WEIGHTS.items():
        if key in sec or sec in key:
            return weight
    return 1.0


def _normalize_scores(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Min-max normalise .score in-place. Safe for all-equal inputs."""
    if not chunks:
        return chunks
    scores = np.array([c.score for c in chunks], dtype=float)
    mn, mx = float(scores.min()), float(scores.max())
    rng = mx - mn
    for c, s in zip(chunks, scores):
        c.score = float((s - mn) / rng) if rng > 1e-9 else 1.0
    return chunks


# ─────────────────────────────────────────────
# MODULE 3 — DENSE RETRIEVAL (FAISS)
# ─────────────────────────────────────────────

def dense_retrieve(
    queries:  list[str],
    registry: ModelRegistry,
    top_k:    int = TOP_K_FAISS,
) -> list[RetrievedChunk]:
    embeddings = registry.embed_queries(queries)  # shape: (N, dim)

    # ONE batched search — not N searches
    D, I = registry.faiss_index.search(embeddings, top_k)

    seen_ids: set[str]             = set()
    results:  list[RetrievedChunk] = []

    for row_idx in range(len(embeddings)):
        for col_idx in range(top_k):
            idx   = int(I[row_idx, col_idx])
            score = float(D[row_idx, col_idx])
            if idx == -1 or idx >= len(registry.id_map):
                continue

            doc = registry.id_map[idx]
            if not isinstance(doc, dict):
                continue

            text = doc.get("clean_text") or doc.get("text", "")
            cid  = doc.get("chunk_id", str(idx))

            if cid in seen_ids or _is_garbage(text):
                continue

            seen_ids.add(cid)
            results.append(RetrievedChunk(
                chunk_id = cid,
                paper_id = doc.get("paper_id", "unknown"),
                text     = text,
                section  = doc.get("section") or "other",
                score    = score,
                source   = "dense",
            ))

    return _normalize_scores(results)


# ─────────────────────────────────────────────
# MODULE 4 — SPARSE RETRIEVAL (BM25)
# ─────────────────────────────────────────────

def sparse_retrieve(
    queries:  list[str],
    registry: ModelRegistry,
    top_k:    int = TOP_K_SPARSE,
) -> list[RetrievedChunk]:
    """
    BM25 retrieval using regex tokenizer (matches index build).
    Max-pools scores across all expanded queries.
    """
    aggregate: dict[int, float] = {}

    for q in queries:
        tokens = _TOKEN_RE.findall(q.lower())
        if not tokens:
            continue
        scores = registry.bm25.get_scores(tokens)
        for i, s in enumerate(scores):
            if s > 0:
                aggregate[i] = max(aggregate.get(i, 0.0), float(s))

    if not aggregate:
        return []

    top_idx = sorted(aggregate, key=aggregate.__getitem__, reverse=True)[:top_k]

    results: list[RetrievedChunk] = []
    for i in top_idx:
        doc = registry.id_map[i]
        if not isinstance(doc, dict):
            continue
        text = doc.get("clean_text") or doc.get("text", "")
        if _is_garbage(text):
            continue
        results.append(RetrievedChunk(
            chunk_id = doc.get("chunk_id", str(i)),
            paper_id = doc.get("paper_id", "unknown"),
            text     = text,
            section  = doc.get("section") or "other",
            score    = aggregate[i],
            source   = "sparse",
        ))

    return _normalize_scores(results)


# ─────────────────────────────────────────────
# MODULE 5 — RRF FUSION + SECTION BOOSTING
# ─────────────────────────────────────────────

def rrf_fusion(
    dense:  list[RetrievedChunk],
    sparse: list[RetrievedChunk],
    k:      int = RRF_K,
) -> list[RetrievedChunk]:
    """
    Reciprocal Rank Fusion: final_score = Σ 1/(k+rank) * section_boost
    'other' sections get 1.0 boost (neutral) — not penalised.
    """
    rrf_scores: dict[str, float]          = {}
    lookup:     dict[str, RetrievedChunk] = {}

    for rank, chunk in enumerate(dense):
        rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
        lookup[chunk.chunk_id]     = chunk

    for rank, chunk in enumerate(sparse):
        rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
        lookup.setdefault(chunk.chunk_id, chunk)

    fused: list[RetrievedChunk] = []
    for cid, rrf_score in rrf_scores.items():
        chunk        = lookup[cid]
        chunk.score  = rrf_score * _section_boost(chunk.section)
        chunk.source = "fused"
        fused.append(chunk)

    fused.sort(key=lambda c: c.score, reverse=True)
    return fused


# ─────────────────────────────────────────────
# MODULE 6 — DIVERSITY FILTER
# ─────────────────────────────────────────────

def diversify_results(
    chunks:        list[RetrievedChunk],
    registry:      ModelRegistry,
    max_out:       int   = TOP_K_DIVERSITY,
    sim_threshold: float = SIM_THRESHOLD,
    max_per_paper: int   = MAX_CHUNKS_PAPER,
) -> list[RetrievedChunk]:
    """
    Greedy MMR-style diversity filter:
    - Skips chunks with cosine(new, any_selected) >= sim_threshold
    - Caps per-paper chunks at max_per_paper
    """
    if not chunks:
        return []

    chunks = chunks[:10]
    embeddings = registry.embed_texts([c.text for c in chunks])

    selected:      list[RetrievedChunk] = []
    selected_embs: list[np.ndarray]     = []
    paper_count:   dict[str, int]       = {}

    for i, chunk in enumerate(chunks):
        if paper_count.get(chunk.paper_id, 0) >= max_per_paper:
            continue
        if selected_embs:
            sims = cosine_similarity([embeddings[i]], selected_embs)[0]
            if float(sims.max()) >= sim_threshold:
                continue

        diversity_bonus = 1.1 if chunk.paper_id not in paper_count else 1.0
        chunk.score *= diversity_bonus

        selected.append(chunk)
        selected_embs.append(embeddings[i])
        paper_count[chunk.paper_id] = paper_count.get(chunk.paper_id, 0) + 1

        if len(selected) >= max_out:
            break

    return selected


# ─────────────────────────────────────────────
# MODULE 7 — CROSS-ENCODER RERANKING
# ─────────────────────────────────────────────

def rerank(
    query: str,
    chunks: list[RetrievedChunk],
    registry: ModelRegistry,
    top_k: int = TOP_K_RERANK,
) -> list[RetrievedChunk]:
    """
    Cross-encoder reranking — CONDITIONAL and CAPPED.

    Called only when BOTH: is_complex AND top_score < RERANK_SKIP_SCORE_GATE.
    Candidates capped at MAX_RERANK_CANDIDATES=3 → ~25% speedup vs 4.
    """
    if not chunks:
        return []

    if len(chunks) <= top_k:
        return chunks

    if chunks[0].score > RERANK_SKIP_SCORE_GATE:
        log.debug(
            f"Reranker skipped: top chunk score={chunks[0].score:.3f} "
            f"> gate={RERANK_SKIP_SCORE_GATE}"
        )
        return chunks[:top_k]

    chunks = chunks[:MAX_RERANK_CANDIDATES]

    pairs = [
        (query, f"[{(chunk.section or 'other').upper()}] {chunk.text}")
        for chunk in chunks
    ]

    # In rerank() — replace the try block at line ~722:
    try:
        reranker = registry.get_reranker()          # ensures loaded
        scores   = reranker.predict(pairs, batch_size=4)   # use return value
    except Exception as e:
        log.warning(f"Reranker failed: {e} → fallback to dense ranking")
        return chunks[:top_k]

    ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
    return [c for c, _ in ranked[:top_k]]


def global_rerank(
    query: str,
    chunks: list[RetrievedChunk],
    registry: ModelRegistry | None = None,
    top_k: int = TOP_K_RERANK,
    confidence_threshold: float = RERANK_SKIP_SCORE_GATE,
) -> list[RetrievedChunk]:
    """
    Single global cross-encoder entrypoint for agent-level aggregation.

    It deduplicates candidates, skips on high confidence, and calls the
    CrossEncoder at most once.
    """
    if not chunks:
        return []

    registry = registry or get_registry()
    deduped: dict[str, RetrievedChunk] = {}
    for chunk in chunks:
        key = chunk.chunk_id or hashlib.md5(chunk.text[:500].encode("utf-8", errors="ignore")).hexdigest()
        existing = deduped.get(key)
        if existing is None or chunk.score > existing.score:
            deduped[key] = chunk

    ordered = sorted(deduped.values(), key=lambda c: c.score, reverse=True)
    if not ordered:
        return []

    if ordered[0].score >= confidence_threshold or len(ordered) < 2:
        log.info(
            f"[GlobalRerank] skipped | top_score={ordered[0].score:.3f} "
            f"threshold={confidence_threshold:.3f}"
        )
        return ordered[:top_k]

    candidates = ordered[:MAX_RERANK_CANDIDATES]
    pairs = [
        (query, f"[{(chunk.section or 'other').upper()}] {chunk.text}")
        for chunk in candidates
    ]

    try:
        reranker = registry.get_reranker()
        scores = reranker.predict(pairs, batch_size=4)
    except Exception as exc:
        log.warning(f"Global reranker failed: {exc} -> fallback to retrieval ranking")
        return ordered[:top_k]

    ranked_head = [c for c, _ in sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)]
    ranked_ids = {c.chunk_id for c in ranked_head}
    tail = [c for c in ordered if c.chunk_id not in ranked_ids]
    log.info(f"[GlobalRerank] executed once | candidates={len(candidates)}")
    return (ranked_head + tail)[:top_k]


# ─────────────────────────────────────────────
# MODULE 8 — CONTEXT COMPRESSION
# ─────────────────────────────────────────────

def compress_context(
    query:     str,
    chunks:    list[RetrievedChunk],
    registry:  ModelRegistry,
    max_sents: int = 2,
) -> list[str]:
    """
    Sentence-level context compression — kept LIGHT for latency.

    Uses registry.cached_query_embed() for query embedding (BGE prefix + lru_cache).
    Sentence candidates capped at 8. Diversity gate: skips sim > 0.90 to selected.
    max_sents=2 — quality/speed balance, preserves semantic order.
    """
    if not chunks:
        return []

    query_emb = registry.cached_query_embed(query)

    contexts: list[str] = []

    for chunk in chunks:
        text = chunk.text
        if not text:
            continue

        all_sents = [
            s.strip()
            for s in _SENT_SPLIT_RE.split(text)
            if len(s.strip()) > 30
        ]

        if not all_sents:
            contexts.append(text[:500])
            continue

        query_terms = {
            t for t in _TOKEN_RE.findall(normalize_query(query)) if len(t) >= 4
        } or set(_TOKEN_RE.findall(normalize_query(query)))

        candidate_indices = list(range(min(8, len(all_sents))))
        anchor_idx = None
        anchor_overlap = 0

        if query_terms:
            for idx, sent in enumerate(all_sents):
                sent_terms = set(_TOKEN_RE.findall(sent.lower()))
                overlap = len(query_terms & sent_terms)
                if overlap > anchor_overlap:
                    anchor_overlap = overlap
                    anchor_idx = idx

            if (
                anchor_idx is not None
                and anchor_overlap > 0
                and anchor_idx not in candidate_indices
            ):
                candidate_indices.append(anchor_idx)

        sents = [all_sents[i] for i in candidate_indices]

        sent_embs = registry.embed_texts(sents)
        sims = cosine_similarity([query_emb], sent_embs)[0]

        top_idx = np.argsort(sims)[::-1]

        selected = []
        selected_embs = []

        if anchor_idx is not None and anchor_overlap > 0 and anchor_idx in candidate_indices:
            anchor_pos = candidate_indices.index(anchor_idx)
            selected.append(anchor_pos)
            selected_embs.append(sent_embs[anchor_pos])

        for idx in top_idx:
            if len(selected) >= max_sents:
                break
            if idx in selected:
                continue

            if selected_embs:
                sim_to_selected = cosine_similarity(
                    [sent_embs[idx]], selected_embs
                )[0].max()

                if sim_to_selected > 0.90:
                    continue

            selected.append(idx)
            selected_embs.append(sent_embs[idx])

        selected = sorted(selected, key=lambda i: candidate_indices[i])
        compressed = " ".join(sents[i] for i in selected)
        contexts.append(compressed)

    return contexts


# ─────────────────────────────────────────────
# MODULE 9 — ITERATIVE / MULTI-HOP RETRIEVAL
# ─────────────────────────────────────────────

def _generate_followup_query(
    original:   str,
    top_chunks: list[RetrievedChunk],
) -> str:
    combined  = " ".join(c.text for c in top_chunks[:3])
    words     = re.findall(r"\b[a-z]{5,}\b", combined.lower())
    orig_set  = set(original.lower().split())

    freq: dict[str, int] = {}
    for w in words:
        if w not in orig_set:
            freq[w] = freq.get(w, 0) + 1

    top_terms = sorted(freq, key=freq.__getitem__, reverse=True)[:5]
    return f"{original} {' '.join(top_terms)}".strip()


# ─────────────────────────────────────────────
# LAZY GRAPH EXPANSION HELPER
# ─────────────────────────────────────────────

def _apply_graph_expansion_lazy(
    query:      str,
    chunks:     list,
    query_type: str,
    query_emb=None,
) -> list:
    """
    Lazily imports graph_agent at call time, never at module load.
    Passes pre-computed query_emb to avoid redundant re-encoding.
    """
    try:
        from ai.graph_agent import apply_graph_expansion  # noqa: PLC0415
        result = apply_graph_expansion(query, chunks, query_type, query_emb=query_emb)
        if isinstance(result, tuple):
            return result[0]
        return result
    except ImportError:
        log.warning("graph_agent not available — skipping graph expansion.")
        return chunks
    except Exception as exc:
        log.warning(f"Graph expansion failed: {exc} — returning original chunks.")
        return chunks


def iterative_retrieve(
    query: str,
    query_type: QueryType,
    registry: ModelRegistry,
    rounds: int = ITERATIVE_ROUNDS,
    is_complex: bool = True,
) -> list[RetrievedChunk]:

    all_chunks = []
    seen_ids = set()
    current_query = query

    for round_idx in range(rounds):
        log.debug(f"Multi-hop round {round_idx + 1}: '{current_query}'")

        norm_query = normalize_query(current_query)

        expanded = expand_query(norm_query, query_type, is_complex)[:3]

        faiss_k = DEEP_TOP_K_FAISS if is_complex else FAST_TOP_K_FAISS
        sparse_k = DEEP_TOP_K_SPARSE if is_complex else FAST_TOP_K_SPARSE

        dense = dense_retrieve(expanded, registry, top_k=faiss_k)

        if sparse_k > 0:
            sparse = sparse_retrieve(expanded, registry, top_k=sparse_k)
            fused = rrf_fusion(dense, sparse)
        else:
            fused = dense

        for c in fused[:25]:
            if c.chunk_id not in seen_ids:
                seen_ids.add(c.chunk_id)
                all_chunks.append(c)

        if round_idx < rounds - 1 and fused:
            current_query = _generate_followup_query(query, fused[:3])

    all_chunks.sort(key=lambda c: c.score, reverse=True)
    return all_chunks


# ─────────────────────────────────────────────
# PUBLIC API — MODEL REGISTRY ACCESS
# ─────────────────────────────────────────────

_registry: Optional[ModelRegistry] = None


def get_registry() -> ModelRegistry:
    """
    Returns the fully-initialized ModelRegistry singleton.
    Checks _initialized flag — prevents returning a half-initialized registry.
    Thread-safe: _REGISTRY_LOCK inside initialize().
    """
    global _registry
    if _registry is None:
        _registry = ModelRegistry()
    if not _registry._initialized:
        _registry.initialize()
    return _registry


# ─────────────────────────────────────────────
# PUBLIC API — MAIN RETRIEVAL PIPELINE
# ─────────────────────────────────────────────

from ai.cache import get_retrieval_cache, set_retrieval_cache

def retrieve_pipeline(
    query: str,
    multi_hop: bool = False,
    is_complex: bool = True,
    allow_rerank: bool = True,
    compress: bool = True,
    use_cache: bool = True,
) -> RetrievalResult:

    t0 = time.perf_counter()
    registry = get_registry()

    # ── CACHE (normalized key for better hit rate) ──
    norm_query = normalize_query(query)
    cache_key = f"{norm_query}|complex={is_complex}"

    log.info(
        "[RETRIEVAL ENTRY] query='%s' complex=%s cache=%s rerank=%s compress=%s",
        norm_query[:80],
        is_complex,
        use_cache,
        allow_rerank,
        compress,
    )

    cache_enabled = use_cache and allow_rerank and compress
    if cache_enabled:
        cached = get_retrieval_cache(cache_key, registry=registry)
        if cached is not None:
            try:
                return RetrievalResult(
                    query=cached["query"],
                    chunks=cached["chunks"],
                    contexts=cached["contexts"],
                    papers=cached["papers"],
                    sections=cached["sections"],
                    latency=0.0,
                    query_type=QueryType(cached["query_type"]),
                    expanded_queries=cached.get("expanded_queries", []),
                    is_grounded=cached.get("is_grounded", True),
                )
            except Exception:
                pass

    # ── QUERY TYPE (kept simple for stability) ──
    try:
        qtype = classify_query(query)
    except Exception as exc:
        log.warning(f"Intent classification failed: {exc}")
        qtype = QueryType.GENERAL

    path_label = "DEEP" if is_complex else "FAST"

    log.info(f"[{path_label}] complex={is_complex}")

    # ── EXPANSION ──
    expanded = expand_query(norm_query, qtype, is_complex)
    
    log.info(
        "[QUERY_EXPANSION] original='%s' expanded_count=%d",
        query[:80],
        len(expanded)
    )

    # ── PATH CONFIG ──
    if is_complex:
        faiss_k = DEEP_TOP_K_FAISS
        sparse_k = DEEP_TOP_K_SPARSE
        div_k = DEEP_TOP_K_DIVERSITY
    else:
        faiss_k = FAST_TOP_K_FAISS
        sparse_k = FAST_TOP_K_SPARSE
        div_k = FAST_TOP_K_DIVERSITY

    # ── EMBEDDING (once) ──
    query_emb = registry.cached_query_embed(norm_query)

    # ── DENSE ──
    dense = dense_retrieve(expanded, registry, top_k=faiss_k)

    log.info(
        "[DENSE] chunks=%s top=%.4f",
        len(dense),
        dense[0].score if dense else 0.0,
    )
    if dense:
        log.info(
            "[DENSE_TOP5] %s",
            [(c.paper_id, round(c.score, 3)) for c in dense[:5]]
        )

    # ── SPARSE GATING ──
    use_sparse = True
    if use_sparse:
        sparse = sparse_retrieve(expanded, registry, top_k=sparse_k)
        log.info(
            "[SPARSE] chunks=%s top=%.4f",
            len(sparse),
            sparse[0].score if sparse else 0.0,
        )
        if sparse:
            log.info(
                "[SPARSE_TOP5] %s",
                [(c.paper_id, round(c.score, 3)) for c in sparse[:5]]
            )
    else:
        sparse = []

    # ── FILTER LOW QUALITY ──
    dense = [c for c in dense if len(c.text) > 80]
    sparse = [c for c in sparse if len(c.text) > 80]

    # ── FUSION ──
    fused = rrf_fusion(dense, sparse)

    log.info(
        "[FUSION] chunks=%s top=%.4f",
        len(fused),
        fused[0].score if fused else 0.0,
    )
    if fused:
        log.info(
            "[RRF_TOP5] %s",
            [(c.paper_id, round(c.score, 3)) for c in fused[:5]]
        )

    # symbolic = re.findall(
    #     r"\b[A-Z0-9_-]{4,}\b",
    #     query.upper(),
    # )

    # if symbolic and fused:

    #     corpus = " ".join(
    #         c.text.upper()
    #         for c in fused[:8]
    #     )

    #     missing = [
    #         s for s in symbolic
    #         if s not in corpus
    #     ]

    #     if missing:

    #         log.info(
    #             f"[LexicalAnchor] missing={missing}"
    #         )

    #         fused = []

    if not fused:
        return RetrievalResult(
            query=query,
            chunks=[],
            contexts=[],
            papers=[],
            sections=[],
            latency=round(time.perf_counter() - t0, 3),
            query_type=qtype,
            expanded_queries=expanded,
            is_grounded=False,
        )

    # ── EARLY EXIT (FIXED — properly scoped) ──
    if fused[0].score > 0.85 and not is_complex:
        log.info("[EARLY EXIT] high confidence")

        top_chunks = fused[:3]
        contexts = compress_context(query, top_chunks, registry) if compress else []

        log.info(
            "[RETRIEVAL EXIT] chunks=%s contexts=%s papers=%s top_score=%.4f",
            len(top_chunks),
            len(contexts),
            len({
                getattr(c, "paper_id", None)
                for c in top_chunks
                if getattr(c, "paper_id", None)
            }),
            top_chunks[0].score if reranked else 0.0,
        )

        return RetrievalResult(
            query=query,
            chunks=top_chunks,
            contexts=contexts,
            papers=list(dict.fromkeys(c.paper_id for c in top_chunks)),
            sections=[c.section for c in top_chunks],
            latency=round(time.perf_counter() - t0, 3),
            query_type=qtype,
            expanded_queries=expanded,
            is_grounded=True,
        )

    # ── DIVERSITY ──
    diverse = diversify_results(
        fused,
        registry,
        max_out=div_k,
        sim_threshold=SIM_THRESHOLD,
        max_per_paper=MAX_CHUNKS_PAPER,
    )

    log.info(
        "[DIVERSITY] before=%s after=%s",
        len(fused),
        len(diverse),
    )
    if diverse:
        log.info(
            "[DIVERSITY_TOP5] %s",
            [(c.paper_id, round(c.score, 3)) for c in diverse[:5]]
        )

    if len(diverse) < MIN_FINAL_CHUNKS:
        diverse = fused[:MIN_FINAL_CHUNKS]

    # ── RERANK GATING ──
    low_conf = diverse and diverse[0].score < RERANK_SKIP_SCORE_GATE

    use_reranker = (
        allow_rerank
        and
        is_complex
        and low_conf
        and len(diverse) >= 3
    )

    if use_reranker:
        try:
            reranked = rerank(query, diverse[:MAX_RERANK_CANDIDATES], registry)
        except Exception:
            reranked = diverse[:TOP_K_RERANK]
    else:
        k = TOP_K_RERANK if is_complex else FAST_TOP_K_RERANK
        reranked = diverse[:k]

    if reranked:
        log.info(
            "[RERANK_TOP5] used=%s top5=%s",
            use_reranker,
            [(c.paper_id, round(c.score, 3)) for c in reranked[:5]]
        )

    # ── GRAPH (CONTROLLED) ──
    graph_should_run = (
        is_complex
        and reranked
        and reranked[0].score < 0.20
    )

    log.info(
        "[GRAPH GATE] complex=%s reranked=%s top_score=%.4f graph_run=%s",
        is_complex,
        len(reranked),
        reranked[0].score if reranked else 0.0,
        graph_should_run,
    )

    if graph_should_run and reranked:
        try:
            log.info(
                "[GRAPH RUN] activated query='%s'",
                query[:80],
            )

            reranked = _apply_graph_expansion_lazy(
                query, reranked, qtype.value, query_emb=query_emb
            )

            log.info(
                "[GRAPH RESULT] chunks_after=%s",
                len(reranked),
            )
        except Exception:
            pass

    
    query_terms = set(
        normalize_query(query).split()
    )

    evidence_terms = set(
        normalize_query(
            " ".join(
                c.text
                for c in reranked[:8]
            )
        ).split()
    )

    coverage = (
        len(query_terms & evidence_terms)
        / max(1, len(query_terms))
    )

    log.info(
        "[COVERAGE] query_terms=%s overlap=%s coverage=%.4f",
        len(query_terms),
        len(query_terms & evidence_terms),
        coverage,
    )

    if coverage < 0.10:

        log.info(
            f"[GroundingGuard] "
            f"coverage={coverage:.2f}"
        )
        log.info("[COVERAGE FAIL] query='%s'", query[:80],)

        reranked = []


    # ── CONTEXT ──
    contexts = compress_context(query, reranked, registry) if compress else []

    # ── EMBEDDINGS ──
    try:
        embs = registry.embed_texts([c.text for c in reranked])
        for c, e in zip(reranked, embs):
            c.embedding = e
    except Exception:
        pass

    latency = round(time.perf_counter() - t0, 3)

    result = RetrievalResult(
        query=query,
        chunks=reranked,
        contexts=contexts,
        papers=list(dict.fromkeys(c.paper_id for c in reranked)),
        sections=[c.section for c in reranked],
        latency=latency,
        query_type=qtype,
        expanded_queries=expanded,
        is_grounded=len(reranked) > 0,
    )

    log.info(
        "[FINAL_RETRIEVAL] chunks=%d papers=%d grounded=%s latency=%.3fs",
        len(reranked),
        len(result.papers),
        result.is_grounded,
        latency
    )

    if cache_enabled:
        set_retrieval_cache(cache_key, result)

    return result

def domain_support_score(
    query: str,
    top_k: int = 3,
) -> float:
    """
    Production semantic support.

    Measures whether query has
    real local support inside
    indexed CV manifold.

    No reranking.
    No compression.
    No caching.
    """

    try:

        result = retrieve_pipeline(

            query,

            multi_hop=False,

            is_complex=True,

            allow_rerank=False,

            compress=False,

            use_cache=False,

        )

        chunks = list(
            result.chunks or []
        )[:top_k]

        if not chunks:

            return 0.0

        scores = [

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

            for c in chunks

        ]

        raw = float(np.mean(scores))



        normalized = min(

            raw / 0.05,

            1.0,

        )

        return float(normalized)

    except Exception:

        return 0.0

# ─────────────────────────────────────────────
# CLI  (dev / debug)
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 65)
    print("  RETRIEVAL SYSTEM v3.2 — Interactive CLI")
    print("=" * 65)

    while True:
        raw = input("\nQuery (or 'exit'): ").strip()
        if raw.lower() == "exit":
            break
        if not raw:
            continue

        result = retrieve_pipeline(raw, multi_hop=True)

        print(f"\n{'─' * 65}")
        print(f"Query Type  : {result.query_type.value}")
        print(f"Expanded    : {result.expanded_queries}")
        print(f"Papers      : {result.papers}")
        print(f"Sections    : {result.sections}")
        print(f"Latency     : {result.latency}s")
        print(f"Chunks      : {len(result.chunks)}")
        print("\n-- COMPRESSED CONTEXTS --")
        for i, (ctx, chunk) in enumerate(
            zip(result.contexts, result.chunks), 1
        ):
            print(
                f"\n[{i}] [{chunk.section}] "
                f"paper={chunk.paper_id} score={chunk.score:.4f}\n"
                f"{ctx[:500]}"
            )
        print(f"{'─' * 65}")
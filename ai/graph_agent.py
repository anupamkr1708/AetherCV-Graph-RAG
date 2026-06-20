from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    TYPE_CHECKING, Deque, Dict, FrozenSet, List,
    Optional, Set, Tuple,
)

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

if TYPE_CHECKING:
    from ai.retrieval_system import ModelRegistry, RetrievedChunk

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────

log = logging.getLogger("GraphAgent")


# ─────────────────────────────────────────────────────────────────────────────
# LAZY RETRIEVAL-SYSTEM ACCESSOR  (breaks circular import)
# ─────────────────────────────────────────────────────────────────────────────

def _get_rs():
    """Return the retrieval_system module, imported lazily on first use."""
    from ai import retrieval_system as _rs # noqa: PLC0415
    return _rs




def normalize_id(pid: str) -> str:
    """Strip arXiv version suffix: '2301.00001v2' → '2301.00001'."""
    return pid.split("v")[0] if pid else pid


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

    # ── file ──────────────────────────────────────────────────────────────────

class GraphConfig:
    GRAPH_PATH: str = os.environ.get(
        "GRAPH_PATH",
        str( Path(__file__).resolve().parent.parent / "graph_data" / "graphs" / "hybrid_graph.json")
    )
    # ── expansion budget ──────────────────────────────────────────────────────
    MAX_HOPS:                int   = 2
    MAX_NEIGHBORS_PER_PAPER: int   = 3
    MAX_EXPANSION_PAPERS:    int   = 5
    MAX_CHUNKS_PER_PAPER:    int   = 1
    MAX_TOTAL_EXTRA_CHUNKS:  int   = 5

    # ── latency ───────────────────────────────────────────────────────────────
    
    LATENCY_BUDGET_MS: float = float(os.environ.get("GRAPH_BUDGET_MS", "2000"))

    # ── score calibration ─────────────────────────────────────────────────────
   
    EXPANSION_BASE_SCORE: float = 0.60

    DEFAULT_EDGE_WEIGHT: float  = 1.0

    EDGE_TYPE_WEIGHT: Dict[str, float] = {
        "semantic":    1.05,
        "co-citation": 1.00,
        "unweighted":  0.95,
        "unknown":     0.95,
    }

    # ── quality gates ─────────────────────────────────────────────────────────
    # v3.1 KEY CHANGE: 0.45 → 0.35.
    # Graph expansion surfaces RELATED papers, not direct query matches.
    # Their semantic sim to query is structurally lower than primary retrieval.
    # Terminal showed valid related chunks (3D scene/video) scoring 0.36–0.44
    # being dropped at 0.45. 0.35 keeps genuinely related content while still
    # blocking noise (< 0.30 typical for unrelated papers).
    # Override via env: SEM_THRESHOLD_OVERRIDE=0.40 to tune per corpus.
    SEM_RELEVANCE_THRESHOLD: float = float(
        os.environ.get("SEM_THRESHOLD_OVERRIDE", "0.42")
    )
    MIN_EDGE_WEIGHT:         float = 0.45
    MIN_TEXT_LENGTH:         int   = 40

    # ── section filtering ─────────────────────────────────────────────────────
    BLOCKED_SECTIONS: FrozenSet[str] = frozenset({
        "references", "appendix", "supplementary",
    })

    SECTION_PREFERENCE_BY_TYPE: Dict[str, List[str]] = {
        "definition":  ["abstract", "introduction", "overview"],
        "method":      ["method", "implementation", "ablation", "results"],
        "comparison":  ["abstract", "results", "conclusion", "discussion"],
        "application": ["results", "ablation", "conclusion", "implementation"],
        "general":     ["abstract", "introduction", "conclusion"],
    }

    # ── rolling stats window ──────────────────────────────────────────────────
    ROLLING_WINDOW: int = 1000


CFG = GraphConfig()


# ─────────────────────────────────────────────────────────────────────────────
# DATA TYPES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class GraphEdge:
    """Normalised edge representation regardless of source JSON schema."""
    neighbor_id: str
    weight:      float = 1.0
    edge_type:   str   = "unknown"


@dataclass
class GraphExpansionStats:
    """Telemetry emitted after every expand() call."""
    seed_papers:          int   = 0
    seed_graph_coverage:  float = 0.0
    candidate_papers:     int   = 0
    candidate_chunks_raw: int   = 0
    section_blocked:      int   = 0
    sem_filtered_out:     int   = 0
    dedup_filtered:       int   = 0
    text_dedup_filtered:  int   = 0
    final_chunks_added:   int   = 0
    latency_ms:           float = 0.0
    budget_exceeded:      bool  = False

    def log(self) -> None:
        lvl = logging.WARNING if self.budget_exceeded else logging.INFO
        log.log(
            lvl,
            "GraphExpansion | "
            f"seeds={self.seed_papers} (cov={self.seed_graph_coverage:.0%}) → "
            f"cand={self.candidate_papers}p/{self.candidate_chunks_raw}c | "
            f"sec_block={self.section_blocked} "
            f"sem_drop={self.sem_filtered_out} "
            f"dedup={self.dedup_filtered} "
            f"txt_dedup={self.text_dedup_filtered} "
            f"final={self.final_chunks_added} | "
            f"latency={self.latency_ms:.1f}ms"
            + (" ⚠ BUDGET EXCEEDED" if self.budget_exceeded else ""),
        )


# ─────────────────────────────────────────────────────────────────────────────
# ROLLING LATENCY TRACKER
# ─────────────────────────────────────────────────────────────────────────────

class _RollingStats:
    """Lock-protected rolling latency buffer."""

    def __init__(self, maxlen: int = CFG.ROLLING_WINDOW) -> None:
        self._buf:  Deque[float] = deque(maxlen=maxlen)
        self._lock: threading.Lock = threading.Lock()

    def record(self, value: float) -> None:
        with self._lock:
            self._buf.append(value)

    def percentiles(self) -> Dict[str, float]:
        with self._lock:
            if not self._buf:
                return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "n": 0}
            arr = sorted(self._buf)
            n   = len(arr)
            return {
                "p50": arr[int(n * 0.50)],
                "p95": arr[int(n * 0.95)],
                "p99": arr[min(int(n * 0.99), n - 1)],
                "n":   float(n),
            }


# ─────────────────────────────────────────────────────────────────────────────
# GRAPH SCHEMA NORMALISER
# ─────────────────────────────────────────────────────────────────────────────

def _parse_edges(raw_neighbors: object, paper_id: str) -> List[GraphEdge]:
    """
    Normalise raw graph neighbor data into List[GraphEdge].

    Supported schemas:
    A) list[str]              → ["2301.00001", "2301.00002"]
    B) list[dict] with score  → [{"id":"2301.00001", "score":0.82, "type":"semantic"}]
    C) list[dict] no score    → [{"id":"2301.00001"}]
    D) dict[str, float]       → {"2301.00001": 0.82}
    E) dict[str, dict]        → {"2301.00001": {"score":0.82, "type":"co-citation"}}

    Hybrid graph wrapper {"citations": [...], "semantic": [...], "all": [...]}
    is unwrapped in _load_and_index() BEFORE this function is called.
    """
    if not raw_neighbors:
        return []

    edges: List[GraphEdge] = []

    try:
        if isinstance(raw_neighbors, dict):
            for nid, val in raw_neighbors.items():
                if not isinstance(nid, str) or not nid.strip():
                    continue
                if isinstance(val, (int, float)):
                    w, etype = float(val), "weighted"
                elif isinstance(val, dict):
                    w     = float(val.get("score", val.get("weight",
                                  val.get("similarity", CFG.DEFAULT_EDGE_WEIGHT))))
                    etype = val.get("type", "unknown")
                else:
                    w, etype = CFG.DEFAULT_EDGE_WEIGHT, "unknown"
                edges.append(GraphEdge(
                    neighbor_id=normalize_id(nid.strip()),
                    weight=max(0.0, min(1.0, w)),
                    edge_type=etype,
                ))

        elif isinstance(raw_neighbors, list):
            for item in raw_neighbors:
                if isinstance(item, str) and item.strip():
                    edges.append(GraphEdge(
                        neighbor_id=normalize_id(item.strip()),
                        weight=CFG.DEFAULT_EDGE_WEIGHT,
                        edge_type="unweighted",
                    ))
                elif isinstance(item, dict):
                    nid = (item.get("id") or item.get("paper_id")
                           or item.get("arxiv_id") or "").strip()
                    if not nid:
                        log.debug(f"Neighbor dict has no id for paper {paper_id}: {item}")
                        continue
                    w     = float(item.get("score", item.get("weight",
                                  item.get("similarity", CFG.DEFAULT_EDGE_WEIGHT))))
                    etype = item.get("type", "unknown")
                    edges.append(GraphEdge(
                        neighbor_id=normalize_id(nid),
                        weight=max(0.0, min(1.0, w)),
                        edge_type=etype,
                    ))
                else:
                    log.debug(f"Skipping unexpected neighbor type {type(item)} for {paper_id}")
        else:
            log.warning(
                f"Unrecognised neighbors structure for paper {paper_id}: "
                f"{type(raw_neighbors).__name__}. Skipping."
            )

    except Exception as exc:
        log.warning(f"Edge parse error for paper {paper_id}: {exc}")

    result: List[GraphEdge] = []
    for e in edges:
        multiplier = CFG.EDGE_TYPE_WEIGHT.get(e.edge_type, 0.95)
        e.weight   = max(0.0, min(1.0, e.weight * multiplier))
        if e.weight >= CFG.MIN_EDGE_WEIGHT:
            result.append(e)

    return result


# ─────────────────────────────────────────────────────────────────────────────
# PAPER INDEX  (O(1) lookup at query time)
# ─────────────────────────────────────────────────────────────────────────────

_SECTION_QUALITY: Dict[str, int] = {
    "abstract": 10, "introduction": 9, "overview": 8,
    "results": 7, "method": 7, "conclusion": 6,
    "implementation": 5, "ablation": 5, "discussion": 4,
    "related work": 3, "other": 2,
}


def _build_paper_index(id_map: list) -> Dict[str, List[int]]:
    """
    Build a reverse index: normalized_paper_id → [idx into id_map, ...].
    Chunks pre-sorted by section quality within each paper.
    """
    rs         = _get_rs()
    _is_garbage = getattr(rs, "_is_garbage", lambda t: len(t.strip()) < 10)

    raw_index: Dict[str, List[Tuple[int, int]]] = {}

    for idx, doc in enumerate(id_map):
        if not isinstance(doc, dict):
            continue
        pid  = normalize_id((doc.get("paper_id") or "").strip())
        text = doc.get("clean_text") or doc.get("text", "")
        if not pid or _is_garbage(text):
            continue
        section  = (doc.get("section") or "other").lower().strip()
        priority = _SECTION_QUALITY.get(section, 2)
        raw_index.setdefault(pid, []).append((priority, idx))

    index: Dict[str, List[int]] = {
        pid: [idx for _, idx in sorted(chunks, key=lambda x: -x[0])]
        for pid, chunks in raw_index.items()
    }
    log.info(
        f"Paper index built: {len(index)} papers | "
        f"{len(id_map)} id_map entries"
    )
    return index


# ─────────────────────────────────────────────────────────────────────────────
# TEXT FINGERPRINT  (chunk-level dedup)
# ─────────────────────────────────────────────────────────────────────────────

def _text_fingerprint(text: str) -> str:
    """SHA-1 of first 512 chars (lowercased, whitespace-collapsed)."""
    normalised = " ".join(text[:512].lower().split())
    return hashlib.sha1(normalised.encode("utf-8", errors="ignore")).hexdigest()[:16]


# ─────────────────────────────────────────────────────────────────────────────
# GRAPH AGENT  —  main class
# ─────────────────────────────────────────────────────────────────────────────

class GraphAgent:
    """
    Thread-safe singleton. One instance per process.
    All public methods safe to call from any thread without external locking.
    """

    _instance:  Optional["GraphAgent"] = None
    _init_lock: threading.Lock          = threading.Lock()

    def __new__(cls, graph_path: str = CFG.GRAPH_PATH) -> "GraphAgent":
        """Double-checked locking singleton — thread-safe."""
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    inst        = super().__new__(cls)
                    inst._ready = False
                    cls._instance = inst
        return cls._instance

    def __init__(self, graph_path: str = CFG.GRAPH_PATH) -> None:
        if getattr(self, "_ready", False):
            return
        with self._init_lock:
            if getattr(self, "_ready", False):
                return
            self._graph_path:   str                       = graph_path
            self._graph:        Dict[str, List[GraphEdge]] = {}
            self._paper_index:  Dict[str, List[int]]       = {}
            self._enabled:      bool                       = False
            self._rolling:      _RollingStats              = _RollingStats()
            self._load_and_index()
            self._ready = True

    # ─────────────────────────────────────────────────────────────────────────
    # INIT  —  load graph + build paper index
    # ─────────────────────────────────────────────────────────────────────────

    def _load_and_index(self) -> None:
        """Load graph JSON, normalise schema, build paper→chunk index."""
        path = Path(self._graph_path)

        if not path.exists():
            log.warning(
                f"Graph file not found: '{self._graph_path}'. "
                f"GraphAgent will pass through all chunks unmodified."
            )
            return

        try:
            t0     = time.perf_counter()
            raw    = json.loads(path.read_text(encoding="utf-8"))
            load_s = time.perf_counter() - t0

            if not isinstance(raw, dict):
                raise TypeError(f"Graph JSON root must be a dict, got {type(raw).__name__}")

            total_edges = 0
            skipped     = 0

            for paper_id, node in raw.items():
                norm_pid = normalize_id(str(paper_id).strip())
                if not norm_pid:
                    skipped += 1
                    continue

                all_edges: List[GraphEdge] = []

                try:
                    if isinstance(node, dict) and (
                        "citations" in node or "semantic" in node
                    ):
                        cit_edges = _parse_edges(node.get("citations", []), norm_pid)
                        sem_edges = _parse_edges(node.get("semantic",  []), norm_pid)
                        if "all" in node and node["all"]:
                            all_edges = _parse_edges(node["all"], norm_pid)
                        else:
                            merged: Dict[str, GraphEdge] = {}
                            for e in cit_edges + sem_edges:
                                if e.neighbor_id == norm_pid:
                                    continue
                                existing = merged.get(e.neighbor_id)
                                if existing is None or e.weight > existing.weight:
                                    merged[e.neighbor_id] = e
                            all_edges = sorted(merged.values(), key=lambda e: -e.weight)
                    else:
                        all_edges = _parse_edges(node, norm_pid)

                    cleaned: List[GraphEdge] = []
                    seen_nids: Set[str] = set()
                    for e in all_edges:
                        if e.neighbor_id == norm_pid:
                            continue
                        if e.neighbor_id in seen_nids:
                            continue
                        seen_nids.add(e.neighbor_id)
                        cleaned.append(e)

                    if cleaned:
                        self._graph[norm_pid] = cleaned
                        total_edges += len(cleaned)

                except Exception as exc:
                    log.warning(f"Failed parsing graph node '{paper_id}': {exc}")
                    skipped += 1
                    continue

            log.info(
                f"Graph loaded: {len(self._graph)} papers | "
                f"{total_edges} edges | "
                f"{skipped} skipped | "
                f"load={load_s * 1000:.0f}ms"
            )

            if not self._graph:
                log.error("Graph is empty after parsing — expansion disabled.")
                return

        except json.JSONDecodeError as exc:
            log.error(f"Graph JSON parse error: {exc}. Expansion disabled.")
            return
        except Exception as exc:
            log.error(f"Graph load failed: {exc}. Expansion disabled.")
            return

        try:
            registry          = _get_rs().get_registry()
            self._paper_index = _build_paper_index(registry.id_map)
        except Exception as exc:
            log.error(
                f"Paper index build failed: {exc}. "
                f"Expansion disabled — retrieval system may not be ready."
            )
            return

        self._enabled = bool(self._graph) and bool(self._paper_index)
        if self._enabled:
            overlap = len(set(self._graph) & set(self._paper_index))
            log.info(
                f"GraphAgent READY | "
                f"graph={len(self._graph)}p | "
                f"index={len(self._paper_index)}p | "
                f"overlap={overlap}p ({overlap/max(len(self._graph),1):.0%})"
            )
        else:
            log.warning(
                f"GraphAgent DISABLED | "
                f"graph={len(self._graph)} | "
                f"index={len(self._paper_index)}"
            )
        
    # ─────────────────────────────────────────────────────────────────────────
    # MULTI-HOP BFS EXPANSION
    # ─────────────────────────────────────────────────────────────────────────

    def _bfs_expand(
        self,
        seed_paper_ids: Set[str],
        budget_deadline: float,
    ) -> Dict[str, float]:
        """
        BFS from seed_paper_ids for CFG.MAX_HOPS hops.
        Score: hop-1 = edge_weight, hop-2 = edge_weight × 0.75 (HOP_DECAY).
        Max-pool across multiple paths. Seeds excluded from results.
        """
        HOP_DECAY = 0.75

        visited:  Set[str]        = {normalize_id(p) for p in seed_paper_ids}
        scores:   Dict[str, float] = {}
        # 🔥 LIMIT seeds (CRITICAL)
        # visited = set(list(visited)[:3])
        frontier = set(list(visited)[:5])

        for hop in range(1, CFG.MAX_HOPS + 1):
            if time.perf_counter() > budget_deadline:
                log.debug(f"BFS stopped at hop {hop} due to latency budget")
                break

            decay         = HOP_DECAY ** (hop - 1)
            next_frontier: Set[str] = set()

            for pid in frontier:
                edges = self._graph.get(pid, [])
                top_edges = sorted(edges, key=lambda e: -e.weight)
                top_edges = top_edges[: CFG.MAX_NEIGHBORS_PER_PAPER]

                for edge in top_edges:
                    nid = edge.neighbor_id
                    if edge.weight < CFG.MIN_EDGE_WEIGHT:
                        continue
                    if nid in visited:
                        continue
                    hop_score = edge.weight * decay

                   # 🔥 boost nodes closer to seed importance
                    if pid in seed_paper_ids:
                        hop_score *= 1.1

                    if hop_score > scores.get(nid, 0.0):
                        scores[nid] = hop_score
                    next_frontier.add(nid)
                    visited.add(nid)

            frontier = next_frontier
            if not frontier:
                break

        top = sorted(scores.items(), key=lambda x: -x[1])
        return dict(top[: CFG.MAX_EXPANSION_PAPERS])

    # ─────────────────────────────────────────────────────────────────────────
    # CHUNK FETCHER
    # ─────────────────────────────────────────────────────────────────────────

    def _fetch_paper_chunks(
        self,
        paper_scores: Dict[str, float],
        registry,
        query_type:   str,
        stats:        GraphExpansionStats,
    ) -> List[Tuple]:
        """
        For each expanded paper, fetch up to MAX_CHUNKS_PER_PAPER chunks using
        O(1) paper index. Chunks pre-sorted by section quality.
        """
        rs              = _get_rs()
        _is_garbage     = getattr(rs, "_is_garbage", lambda t: len(t.strip()) < 10)
        SECTION_WEIGHTS = getattr(rs, "SECTION_WEIGHTS", {})
        RetrievedChunk  = rs.RetrievedChunk

        preferred_secs = set(
            CFG.SECTION_PREFERENCE_BY_TYPE.get(query_type, [])
        )
        results: List[Tuple] = []

        for raw_pid, graph_score in paper_scores.items():
            paper_id      = normalize_id(raw_pid)
            chunk_indices = self._paper_index.get(paper_id, [])

            if not chunk_indices:
                log.debug(f"Graph paper '{paper_id}' not in chunk index.")
                continue

            per_paper = 0
            for idx in chunk_indices:
                if per_paper >= CFG.MAX_CHUNKS_PER_PAPER:
                    break

                doc     = registry.id_map[idx]
                text    = doc.get("clean_text") or doc.get("text", "")
                section = (doc.get("section") or "other").lower().strip()

                if len(text.strip()) < CFG.MIN_TEXT_LENGTH or _is_garbage(text):
                    continue
                if section in CFG.BLOCKED_SECTIONS:
                    stats.section_blocked += 1
                    continue

                sec_boost  = SECTION_WEIGHTS.get(section, 1.0)
                pref_boost = 1.15 if section in preferred_secs else 1.0
                calibrated = graph_score * sec_boost * pref_boost

                # 🔥 DROP weak graph nodes
                if graph_score < 0.45:
                    continue

                chunk = RetrievedChunk(
                    chunk_id=doc.get("chunk_id", str(idx)),
                    paper_id=paper_id,
                    text=text,
                    section=section,
                    score=calibrated,
                    source="graph",
                )
                results.append((chunk, calibrated))
                per_paper += 1

        return results

    # ─────────────────────────────────────────────────────────────────────────
    # SEMANTIC RELEVANCE FILTER
    # ─────────────────────────────────────────────────────────────────────────

    def _semantic_filter(
        self,
        query:      str,
        candidates: List[Tuple],
        registry,
        stats:      GraphExpansionStats,
        query_emb:  Optional[np.ndarray] = None,
    ) -> List[Tuple]:
        """
        Compute cosine similarity between query and each candidate chunk.
        Chunks below SEM_RELEVANCE_THRESHOLD (v3.1: 0.35, was 0.45) are dropped.
        Final score = EXPANSION_BASE_SCORE × graph_score × semantic_sim.

        v3.1: Threshold lowered to 0.35 to pass more graph chunks through.
        Graph chunks are related-but-not-identical to query — their sim is
        structurally lower than primary retrieval chunks. 0.45 was discarding
        valid related content (3D/video chunks for CLIP/rendering queries).
        """
        if not candidates:
            return []

        texts = [c.text for c, _ in candidates]

        try:
            if query_emb is None:
                query_emb = registry.cached_query_embed(query)
            qvec = np.array(query_emb, dtype=np.float32).reshape(1, -1)

            ctx_embs = registry.embed_texts(texts)
            sims     = cosine_similarity(qvec, ctx_embs)[0]

        except Exception as exc:
            log.warning(
                f"Semantic filter embedding failed: {exc}. "
                f"Returning all candidates unfiltered."
            )
            return candidates

        filtered: List[Tuple] = []
        # 🔥 Dynamic threshold (SMART)
        threshold = max(CFG.SEM_RELEVANCE_THRESHOLD, 0.50 if len(candidates) > 5 else 0.45)

        for (chunk, graph_score), sim in zip(candidates, sims):
            sim_f = float(sim)
            if sim_f < threshold:
                stats.sem_filtered_out += 1
                log.debug(
                    f"sem-drop: {chunk.paper_id} [{chunk.section}] "
                    f"sim={sim_f:.3f} < {threshold}"
                )
                continue

            final_score  = CFG.EXPANSION_BASE_SCORE * graph_score * sim_f
            chunk.score  = round(final_score, 6)
            filtered.append((chunk, final_score))

        return filtered

    # ─────────────────────────────────────────────────────────────────────────
    # PUBLIC API  —  expand()
    # ─────────────────────────────────────────────────────────────────────────

    def expand(
        self,
        query:      str,
        chunks:     List,
        query_type: str                    = "general",
        query_emb:  Optional[np.ndarray]  = None,
    ) -> Tuple[List, GraphExpansionStats]:
        """
        Given the base retrieval result `chunks`, expand via graph traversal
        and return an augmented chunk list. Original chunk scores are preserved.

        Args:
            query:      User query string (for semantic gate).
            chunks:     RetrievedChunk list from retrieve_pipeline().
            query_type: QueryType.value string for section preference boosts.
            query_emb:  Optional pre-computed query embedding (avoids re-encode).

        Returns: (augmented_chunks, GraphExpansionStats)
        No-ops when graph not loaded, chunks empty, or all candidates filtered.
        """

        log.info("[GRAPH EXEC] ENTERED")


        t0     = time.perf_counter()
        stats  = GraphExpansionStats()

        log.info(
            "[GRAPH EXEC] query='%s' input_chunks=%s",
            query[:100],
            len(chunks),
        )

        if not self._enabled or not chunks:
            return chunks, stats

        # budget_deadline = t0 + CFG.LATENCY_BUDGET_MS / 1000.0

        # 🔥 adaptive budget
        budget_ms = 1200 if len(chunks) > 6 else 1800 if len(chunks) > 3 else 1000
        budget_deadline = t0 + budget_ms / 1000.0

        # Step 1: seeds + existing chunk fingerprints
        seed_papers   = {normalize_id(c.paper_id) for c in chunks}
        existing_cids = {c.chunk_id for c in chunks}
        existing_fps  = {_text_fingerprint(c.text) for c in chunks}
        stats.seed_papers = len(seed_papers)

        seeds_in_graph = sum(1 for p in seed_papers if p in self._graph)
        stats.seed_graph_coverage = seeds_in_graph / max(len(seed_papers), 1)

        log.info(
            "[GRAPH EXEC] seed_papers=%s",
            len(seed_papers)
        )

        # 🔥 SMART SKIP: strong retrieval → skip graph
        if chunks and getattr(chunks[0], "score", 0) > 0.85:
            log.info("Strong retrieval → skipping graph expansion")
            return chunks, stats

        if seeds_in_graph == 0:
            log.debug("No seed papers found in graph — no expansion possible.")
            return chunks, stats

        # Step 2: BFS expansion
        paper_scores = self._bfs_expand(seed_papers, budget_deadline)
        stats.candidate_papers = len(paper_scores)

        if not paper_scores:
            log.debug("BFS found no neighbors for seed papers.")
            return chunks, stats

        if time.perf_counter() > budget_deadline:
            stats.budget_exceeded = True
            stats.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            stats.log()
            return chunks, stats

        # Step 3: fetch candidate chunks
        try:
            registry   = _get_rs().get_registry()
        except Exception as exc:
            log.warning(f"Registry unavailable during expansion: {exc}")
            return chunks, stats

        candidates = self._fetch_paper_chunks(
            paper_scores, registry, query_type, stats
        )
        stats.candidate_chunks_raw = len(candidates)

        if not candidates:
            log.debug("No candidate chunks after section filtering.")
            stats.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            return chunks, stats

        # Step 4: chunk_id dedup
        pre_dedup  = len(candidates)
        candidates = [(c, s) for c, s in candidates if c.chunk_id not in existing_cids]
        stats.dedup_filtered = pre_dedup - len(candidates)

        # Step 5: text-level dedup
        pre_txt = len(candidates)
        seen_fps: Set[str] = set(existing_fps)
        deduped_txt: List[Tuple] = []
        for c, s in candidates:
            fp = _text_fingerprint(c.text)
            if fp not in seen_fps:
                seen_fps.add(fp)
                deduped_txt.append((c, s))
        candidates = deduped_txt
        stats.text_dedup_filtered = pre_txt - len(candidates)

        if not candidates:
            log.debug("All candidates were duplicates.")
            stats.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            return chunks, stats

        # Step 6: semantic relevance gate
        if time.perf_counter() > budget_deadline:
            stats.budget_exceeded = True
        else:
            candidates = self._semantic_filter(
                query, candidates, registry, stats, query_emb=query_emb
            )

        if not candidates:
            log.debug("All candidates failed semantic gate.")
            stats.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            return chunks, stats

        # Step 7: rank + hard cap
        candidates.sort(key=lambda x: x[1], reverse=True)
        candidates = candidates[: CFG.MAX_TOTAL_EXTRA_CHUNKS]

        # Score dampening: keep graph as supplementary signal (×0.9)
        for chunk, _ in candidates:
            chunk.score = round(chunk.score * 0.9, 6)
        candidates = [(c, c.score) for c, _ in candidates]

        # Step 8: merge with originals
        extra  = [c for c, _ in candidates]
        merged = chunks + extra

        # Telemetry
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        if elapsed_ms > CFG.LATENCY_BUDGET_MS:
            stats.budget_exceeded = True

        stats.final_chunks_added = len(extra)
        stats.latency_ms         = elapsed_ms
        stats.log()
        self._rolling.record(elapsed_ms)

        log.info(
            "[GRAPH EXIT] before=%s after=%s added=%s latency=%.2fms",
            len(chunks),
            len(merged),
            stats.final_chunks_added,
            stats.latency_ms,
        )

        return merged, stats

    # ─────────────────────────────────────────────────────────────────────────
    # DIAGNOSTICS
    # ─────────────────────────────────────────────────────────────────────────

    def describe(self) -> Dict:
        overlap = len(set(self._graph) & set(self._paper_index))
        return {
            "enabled":          self._enabled,
            "graph_papers":     len(self._graph),
            "index_papers":     len(self._paper_index),
            "graph_index_overlap": overlap,
            "graph_path":       self._graph_path,
            "latency_rolling":  self._rolling.percentiles(),
            "config": {
                "max_hops":                CFG.MAX_HOPS,
                "max_neighbors_per_paper": CFG.MAX_NEIGHBORS_PER_PAPER,
                "max_expansion_papers":    CFG.MAX_EXPANSION_PAPERS,
                "max_chunks_per_paper":    CFG.MAX_CHUNKS_PER_PAPER,
                "max_total_extra_chunks":  CFG.MAX_TOTAL_EXTRA_CHUNKS,
                "latency_budget_ms":       CFG.LATENCY_BUDGET_MS,
                "sem_relevance_threshold": CFG.SEM_RELEVANCE_THRESHOLD,
                "min_edge_weight":         CFG.MIN_EDGE_WEIGHT,
                "expansion_base_score":    CFG.EXPANSION_BASE_SCORE,
                "blocked_sections":        sorted(CFG.BLOCKED_SECTIONS),
                "edge_type_weights":       CFG.EDGE_TYPE_WEIGHT,
            },
        }


# ─────────────────────────────────────────────────────────────────────────────
# SINGLETON ACCESSOR
# ─────────────────────────────────────────────────────────────────────────────

def get_graph_agent(graph_path: str = CFG.GRAPH_PATH) -> GraphAgent:
    """Return the process-level GraphAgent singleton."""
    return GraphAgent(graph_path=graph_path)


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC INTEGRATION HELPER
# ─────────────────────────────────────────────────────────────────────────────

def apply_graph_expansion(
    query:      str,
    chunks:     List,
    query_type: str                    = "general",
    query_emb:  Optional[np.ndarray]  = None,
) -> Tuple[List, GraphExpansionStats]:
    """
    Drop-in integration for retrieve_pipeline().

    Usage (inside retrieval_system.retrieve_pipeline()):
        reranked = rerank(query, diverse, registry)
        reranked, g_stats = apply_graph_expansion(
            query, reranked, qtype.value, query_emb=query_embedding
        )
        contexts = compress_context(query, reranked, registry)

    Returns (augmented_chunk_list, GraphExpansionStats).
    If graph is disabled, returns (original_chunks, empty_stats).
    """
    return get_graph_agent().expand(query, chunks, query_type, query_emb=query_emb)


# ─────────────────────────────────────────────────────────────────────────────
# CLI  /  DEV DIAGNOSTIC TOOL
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    print("=" * 72)
    print("  GRAPH AGENT v3.1 — Diagnostic CLI")
    print("=" * 72)

    agent = get_graph_agent()
    print("\nAgent state:")
    print(json.dumps(agent.describe(), indent=2))

    if not agent._enabled:
        print(
            "\n⚠  Graph expansion DISABLED.\n"
            f"  Expected file: {CFG.GRAPH_PATH}\n"
            "  Supported schemas (any of):\n"
            '    Flat unweighted:  {"2301.00001": ["2301.00002", ...], ...}\n'
            '    Flat weighted:    {"2301.00001": {"2301.00002": 0.82, ...}, ...}\n'
            '    Flat list-dict:   {"2301.00001": [{"id":"2301.00002","score":0.82}]}\n'
            '    Hybrid:           {"2301.00001": {"citations":[...], "semantic":[...]}}\n'
        )
        sys.exit(0)

    from ai.retrieval_system import retrieve_pipeline  # noqa: PLC0415

    print("\nInteractive graph expansion test. Type 'exit' to quit.\n")
    while True:
        q = input("Query > ").strip()
        if q.lower() in ("exit", "quit", "q"):
            break
        if not q:
            continue

        print("  Running base retrieval...")
        result = retrieve_pipeline(q)
        print(f"  Base: {len(result.chunks)} chunks | {result.papers} papers")

        qt = (
            result.query_type.value
            if hasattr(result.query_type, "value")
            else str(result.query_type)
        )
        augmented, stats = agent.expand(q, result.chunks, qt)
        extra = augmented[len(result.chunks):]

        print(
            f"\n  Graph added {len(extra)} chunks from "
            f"{len({c.paper_id for c in extra})} new papers\n"
        )
        for i, c in enumerate(extra, 1):
            print(
                f"  [{i}] {c.paper_id} [{c.section}] score={c.score:.4f}\n"
                f"      {c.text[:120].replace(chr(10), ' ')}…\n"
            )
        print(f"  Stats: {json.dumps(stats.__dict__, indent=4)}\n")
        print(f"  Rolling latency: {agent.describe()['latency_rolling']}\n")
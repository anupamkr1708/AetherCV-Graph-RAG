#!/usr/bin/env python3

from __future__ import annotations

# ─────────────────────────────────────────────────────────────────────────────
# INSTALL DEPENDENCIES (Colab cell — comment out if running locally)
# ─────────────────────────────────────────────────────────────────────────────
# Uncomment these lines when running in Google Colab:
# import subprocess
# subprocess.run(["pip", "install", "-q", "sentence-transformers", "faiss-cpu"], check=True)

import json
import logging
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("SemanticGraphBuilder")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

INPUT_PATH  = "DATA_COLLECTION/knowledge_base_final_v6.jsonl"  # upload this to Colab
OUTPUT_PATH = "graphs/semantic_graph.json"

# Embedding model
EMBED_MODEL  = "BAAI/bge-base-en-v1.5"   # 768-dim, excellent for research text
BATCH_SIZE   = 32                          # safe for T4 GPU; raise to 64 for A100

# Text aggregation
MAX_CHUNKS_PER_PAPER = 5      # top N chunks aggregated per paper
PRIORITY_SECTIONS    = [      # sections ordered by importance
    "abstract", "introduction", "method", "results",
    "conclusion", "related work", "overview",
]
BLOCKED_SECTIONS     = {"references", "appendix", "supplementary"}
MAX_TEXT_CHARS       = 2000   # truncate aggregated text to avoid token overflow

# FAISS retrieval
TOP_K             = 8      # retrieve K+1 candidates (we remove self)
MIN_SIM_THRESHOLD = 0.75   # cosine similarity gate
MAX_NEIGHBORS     = 5      # final edges per paper

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: LOAD & AGGREGATE PAPER-LEVEL TEXT
# ─────────────────────────────────────────────────────────────────────────────

def section_priority(section: str) -> int:
    """Lower number = higher priority for embedding."""
    s = section.lower().strip()
    for i, prio_sec in enumerate(PRIORITY_SECTIONS):
        if prio_sec in s:
            return i
    return len(PRIORITY_SECTIONS)


def load_and_aggregate(path: str) -> Tuple[List[str], List[str]]:
    """
    Load clean JSONL and aggregate top chunks per paper into a single text.
    Returns:
        paper_ids:   ordered list of paper IDs
        paper_texts: corresponding aggregated texts
    """
    if not os.path.exists(path):
        log.error(f"Input not found: {path}")
        sys.exit(1)

    # ── 1. Read all chunks ────────────────────────────────────────────────
    paper_chunks: Dict[str, List[Dict]] = defaultdict(list)
    error_count = 0
    total_chunks = 0

    log.info(f"Loading chunks from: {path}")
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                doc = json.loads(line)
            except json.JSONDecodeError as e:
                log.warning(f"Line {lineno}: JSON error – {e}")
                error_count += 1
                continue

            meta = doc.get("metadata", {})
            pid = meta.get("paper_id", "").strip()
            if not pid:
                error_count += 1
                continue

            text = doc.get("text", "").strip()
            if not text:
                continue

            section = meta.get("section", "").lower().strip()
            if section in BLOCKED_SECTIONS:
                continue

            paper_chunks[pid].append({
                "text":     text,
                "section":  section,
                "priority": section_priority(section),
                "chunk_idx": meta.get("chunk_index", 9999),
            })
            total_chunks += 1

    log.info(f"Loaded {total_chunks} valid chunks, {len(paper_chunks)} papers, "
             f"{error_count} errors")

    if not paper_chunks:
        log.error("No valid chunks loaded. Aborting.")
        sys.exit(1)

    # ── 2. Aggregate: sort by priority then chunk_index, take top N ───────
    paper_ids   = []
    paper_texts = []

    for pid, chunks in paper_chunks.items():
        chunks.sort(key=lambda c: (c["priority"], c["chunk_idx"]))
        selected = chunks[:MAX_CHUNKS_PER_PAPER]
        aggregated = " ".join(c["text"] for c in selected)
        aggregated = aggregated[:MAX_TEXT_CHARS]  # truncate

        if len(aggregated.strip()) < 50:
            log.warning(f"Paper {pid} has very short aggregated text, skipping")
            continue

        paper_ids.append(pid)
        paper_texts.append(aggregated)

    log.info(f"Aggregated text for {len(paper_ids)} papers")
    return paper_ids, paper_texts


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: GENERATE EMBEDDINGS
# ─────────────────────────────────────────────────────────────────────────────

def embed_texts(texts: List[str]) -> np.ndarray:
    """
    Generate normalized embeddings using sentence-transformers.
    Returns float32 array of shape (N, embedding_dim).
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        log.error("sentence-transformers not installed. Run:")
        log.error("  pip install sentence-transformers faiss-cpu")
        sys.exit(1)

    log.info(f"Loading embedding model: {EMBED_MODEL}")
    model = SentenceTransformer(EMBED_MODEL)

    # Check GPU availability
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"Embedding device: {device}")
    if device == "cpu":
        log.warning("Running on CPU — this will be slower. Consider T4 GPU on Colab.")

    log.info(f"Embedding {len(texts)} texts (batch_size={BATCH_SIZE})...")
    t0 = time.perf_counter()

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,   # L2 normalize for cosine via inner product
        show_progress_bar=True,
        convert_to_numpy=True,
        device=device,
    )

    elapsed = time.perf_counter() - t0
    log.info(f"Embedding done in {elapsed:.1f}s — shape: {embeddings.shape}")

    # Verify normalization
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-5):
        log.warning("Embeddings not fully normalized — re-normalizing...")
        embeddings = embeddings / (norms[:, np.newaxis] + 1e-10)

    return embeddings.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: BUILD FAISS INDEX + QUERY
# ─────────────────────────────────────────────────────────────────────────────

def build_faiss_index(embeddings: np.ndarray) -> "faiss.IndexFlatIP":
    """Build FAISS inner-product index (= cosine sim for normalized vectors)."""
    try:
        import faiss
    except ImportError:
        log.error("faiss not installed. Run: pip install faiss-cpu")
        sys.exit(1)

    dim = embeddings.shape[1]
    log.info(f"Building FAISS IndexFlatIP (dim={dim}, {len(embeddings)} vectors)...")

    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    log.info(f"FAISS index ready: {index.ntotal} vectors")
    return index


def retrieve_neighbors(
    index: "faiss.IndexFlatIP",
    embeddings: np.ndarray,
    paper_ids: List[str],
) -> Dict[str, List[Dict]]:
    """
    For each paper, retrieve top_k similar papers from FAISS.
    Filters: exclude self, sim >= MIN_SIM_THRESHOLD, max MAX_NEIGHBORS.
    Returns: {paper_id: [{"id": ..., "score": ...}]}
    """
    import faiss  # already installed

    k = min(TOP_K + 1, len(paper_ids))   # +1 because self always appears
    N = len(paper_ids)

    log.info(f"Querying FAISS index: {N} papers, k={k}...")
    t0 = time.perf_counter()

    # Batch all queries at once (most efficient)
    scores_matrix, indices_matrix = index.search(embeddings, k)

    elapsed = time.perf_counter() - t0
    log.info(f"FAISS search done in {elapsed:.3f}s")

    graph: Dict[str, List[Dict]] = {}

    for i, pid in enumerate(paper_ids):
        neighbors = []
        for rank, j in enumerate(indices_matrix[i]):
            if j < 0 or j >= N:
                continue  # invalid FAISS result
            neighbor_id = paper_ids[j]
            sim = float(scores_matrix[i][rank])

            # ── Filters ───────────────────────────────────────────────────
            if neighbor_id == pid:
                continue  # skip self
            if sim < MIN_SIM_THRESHOLD:
                continue  # below quality gate
            neighbors.append({"id": neighbor_id, "score": round(sim, 4), "type": "semantic"})

        # ── Cap at MAX_NEIGHBORS ──────────────────────────────────────────
        neighbors = neighbors[:MAX_NEIGHBORS]

        if neighbors:
            graph[pid] = neighbors

    return graph


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def validate_graph(graph: Dict[str, List[Dict]], all_ids: set) -> bool:
    log.info("=== Running Graph Validation ===")
    errors = 0

    # No empty nodes
    empty = [pid for pid, nbrs in graph.items() if not nbrs]
    if empty:
        log.error(f"FAIL: {len(empty)} empty nodes")
        errors += 1
    else:
        log.info("  ✔ No empty nodes")

    # No self-loops
    self_loops = [pid for pid, nbrs in graph.items() if any(nb["id"] == pid for nb in nbrs)]
    if self_loops:
        log.error(f"FAIL: {len(self_loops)} self-loops")
        errors += 1
    else:
        log.info("  ✔ No self-loops")

    # Valid IDs
    invalid = [(pid, nb["id"]) for pid, nbrs in graph.items() for nb in nbrs if nb["id"] not in all_ids]
    if invalid:
        log.error(f"FAIL: {len(invalid)} invalid neighbor IDs")
        errors += 1
    else:
        log.info("  ✔ All neighbor IDs valid")

    # Score range
    bad = [(pid, nb) for pid, nbrs in graph.items() for nb in nbrs if not (0.0 <= nb["score"] <= 1.0)]
    if bad:
        log.error(f"FAIL: {len(bad)} out-of-range scores")
        errors += 1
    else:
        log.info("  ✔ All scores in [0.0, 1.0]")

    log.info(f"Validation: {errors} errors")
    return errors == 0


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: STATS
# ─────────────────────────────────────────────────────────────────────────────

def print_stats(graph: Dict[str, List[Dict]]) -> None:
    total_nodes = len(graph)
    total_edges = sum(len(nbrs) for nbrs in graph.values())
    avg_nbrs    = total_edges / max(total_nodes, 1)
    all_scores  = [nb["score"] for nbrs in graph.values() for nb in nbrs]

    print("\n" + "═"*60)
    print("  SEMANTIC GRAPH STATS")
    print("═"*60)
    print(f"  Total nodes (papers):    {total_nodes}")
    print(f"  Total directed edges:    {total_edges}")
    print(f"  Avg neighbors/paper:     {avg_nbrs:.2f}")
    if all_scores:
        print(f"  Score range:             [{min(all_scores):.3f}, {max(all_scores):.3f}]")
        print(f"  Score mean:              {sum(all_scores)/len(all_scores):.3f}")

    print("\n  SAMPLE NODES:")
    sample = random.sample(list(graph.keys()), min(5, len(graph)))
    for pid in sample:
        print(f"\n  [{pid}]")
        for nb in graph[pid][:3]:
            print(f"    → {nb['id']}  score={nb['score']:.4f}")
    print("═"*60 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    t_start = time.perf_counter()
    log.info("=" * 60)
    log.info("  Semantic Graph Builder — Part 2 (Colab GPU)")
    log.info("=" * 60)

    # ── Step 1: Load + aggregate ──────────────────────────────────────────
    paper_ids, paper_texts = load_and_aggregate(INPUT_PATH)

    if len(paper_ids) < 2:
        log.error("Need at least 2 papers. Aborting.")
        sys.exit(1)

    # ── Step 2: Embed ─────────────────────────────────────────────────────
    embeddings = embed_texts(paper_texts)

    # Sanity check shapes
    assert embeddings.shape[0] == len(paper_ids), \
        f"Shape mismatch: {embeddings.shape[0]} embeddings vs {len(paper_ids)} papers"

    # ── Step 3: FAISS index + query ───────────────────────────────────────
    index = build_faiss_index(embeddings)
    graph = retrieve_neighbors(index, embeddings, paper_ids)

    if not graph:
        log.warning("Graph is empty — no paper pairs met the similarity threshold.")
        log.warning(f"Current MIN_SIM_THRESHOLD={MIN_SIM_THRESHOLD}. Try lowering it.")

    # ── Step 4: Validate ─────────────────────────────────────────────────
    all_ids = set(paper_ids)
    validate_graph(graph, all_ids)

    # ── Step 5: Stats ─────────────────────────────────────────────────────
    print_stats(graph)

    # ── Step 6: Save ─────────────────────────────────────────────────────
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(graph, f, indent=2, ensure_ascii=False)

    total_time = time.perf_counter() - t_start
    size_kb = os.path.getsize(OUTPUT_PATH) / 1024
    log.info(f"Saved: {OUTPUT_PATH}  ({size_kb:.1f} KB)")
    log.info(f"Total time: {total_time:.1f}s")
    log.info("Done ✔  — Download semantic_graph.json from the Colab Files panel")


if __name__ == "__main__":
    main()
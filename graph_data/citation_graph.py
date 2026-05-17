#!/usr/bin/env python3
from __future__ import annotations

import json
import logging
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

INPUT_PATH   = "DATA_COLLECTION/knowledge_base.jsonl"       # raw JSONL
OUTPUT_DIR   = "graphs"
OUTPUT_PATH  = "graphs/paper_graph.json"

# Co-citation thresholds
MIN_JACCARD          = 0.30    # minimum Jaccard similarity to create an edge
MIN_SHARED_CITATIONS = 3       # must share at least N citation indices
MAX_NEIGHBORS        = 5       # max edges per paper (keep highest Jaccard)
MIN_CITATIONS_PER_PAPER = 3    # papers with fewer citations are skipped

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("CitationGraphBuilder")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: LOAD & AGGREGATE PER-PAPER CITATION SETS
# ─────────────────────────────────────────────────────────────────────────────

def load_paper_citations(path: str) -> Tuple[Dict[str, Set[int]], Dict[str, str]]:
    """
    Read raw JSONL. For each paper, union all citation indices across chunks.
    Returns:
        paper_citations: {paper_id: frozenset_of_citation_indices}
        paper_titles:    {paper_id: title}
    """
    if not os.path.exists(path):
        log.error(f"Input file not found: {path}")
        sys.exit(1)

    paper_citations: Dict[str, Set[int]] = defaultdict(set)
    paper_titles: Dict[str, str] = {}
    chunk_count = 0
    error_count = 0

    log.info(f"Loading citations from: {path}")
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                doc = json.loads(line)
            except json.JSONDecodeError as e:
                log.warning(f"Line {lineno}: JSON parse error – {e}")
                error_count += 1
                continue

            # ── extract paper_id ──────────────────────────────────────────
            meta = doc.get("metadata", {})
            pid = meta.get("paper_id", "").strip()
            if not pid:
                log.warning(f"Line {lineno}: missing paper_id, skipping")
                error_count += 1
                continue

            # ── extract citations (numeric indices) ───────────────────────
            raw_citations = meta.get("citations", [])
            if not isinstance(raw_citations, list):
                log.warning(f"Line {lineno}: citations not a list for {pid}, skipping")
                continue

            valid_cits = []
            for c in raw_citations:
                if isinstance(c, int) and c >= 0:
                    valid_cits.append(c)
                elif isinstance(c, float) and c == int(c):
                    valid_cits.append(int(c))
                # skip strings or negative values

            paper_citations[pid].update(valid_cits)

            # ── capture title (first occurrence) ─────────────────────────
            if pid not in paper_titles:
                title = meta.get("paper_title", "")
                paper_titles[pid] = title

            chunk_count += 1

    log.info(f"Loaded {chunk_count} chunks, {len(paper_citations)} unique papers, "
             f"{error_count} parse errors")

    # Filter papers with too few citations (noisy or incomplete)
    before = len(paper_citations)
    paper_citations = {
        pid: cits for pid, cits in paper_citations.items()
        if len(cits) >= MIN_CITATIONS_PER_PAPER
    }
    dropped = before - len(paper_citations)
    if dropped:
        log.info(f"Dropped {dropped} papers with < {MIN_CITATIONS_PER_PAPER} citation indices")

    return paper_citations, paper_titles


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: BUILD CO-CITATION SIMILARITY GRAPH
# ─────────────────────────────────────────────────────────────────────────────

def jaccard(a: Set[int], b: Set[int]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter < MIN_SHARED_CITATIONS:
        return 0.0
    return inter / len(a | b)


def build_cocitation_graph(
    paper_citations: Dict[str, Set[int]],
) -> Dict[str, List[Dict]]:
    """
    For each pair of papers, compute Jaccard similarity on citation index sets.
    Returns sparse graph: {paper_id: [{"id": neighbor_id, "score": float, "type": "co-citation"}]}

    Complexity: O(N^2) on pairs but N=238 here → trivially fast.
    For N>10000 use MinHash LSH instead.
    """
    paper_ids = list(paper_citations.keys())
    N = len(paper_ids)
    log.info(f"Computing co-citation similarities for {N} papers "
             f"({N*(N-1)//2} pairs)...")

    t0 = time.perf_counter()
    # Store all raw similarities before filtering
    raw_edges: Dict[str, List[Tuple[str, float]]] = defaultdict(list)

    for i in range(N):
        pid_a = paper_ids[i]
        cits_a = paper_citations[pid_a]
        for j in range(i + 1, N):
            pid_b = paper_ids[j]
            cits_b = paper_citations[pid_b]
            sim = jaccard(cits_a, cits_b)
            if sim >= MIN_JACCARD:
                raw_edges[pid_a].append((pid_b, sim))
                raw_edges[pid_b].append((pid_a, sim))

    elapsed = time.perf_counter() - t0
    log.info(f"Pairwise computation done in {elapsed:.2f}s")

    # ── Trim to MAX_NEIGHBORS per paper ──────────────────────────────────────
    graph: Dict[str, List[Dict]] = {}
    total_edges = 0

    for pid in paper_ids:
        neighbors = raw_edges.get(pid, [])
        # Sort by similarity descending, keep top MAX_NEIGHBORS
        neighbors.sort(key=lambda x: -x[1])
        neighbors = neighbors[:MAX_NEIGHBORS]

        if not neighbors:
            continue  # skip isolated nodes

        graph[pid] = [
            {"id": nb_id, "score": round(score, 4), "type": "co-citation"}
            for nb_id, score in neighbors
        ]
        total_edges += len(neighbors)

    log.info(f"Graph built: {len(graph)} nodes, {total_edges} directed edges, "
             f"avg {total_edges/max(len(graph),1):.1f} neighbors/paper")

    return graph


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def validate_graph(
    graph: Dict[str, List[Dict]],
    all_paper_ids: Set[str],
) -> bool:
    """Run all validation checks. Returns True if graph passes all checks."""
    log.info("=== Running Graph Validation ===")
    errors = 0
    warnings = 0

    # 1. No empty nodes
    empty_nodes = [pid for pid, nbrs in graph.items() if not nbrs]
    if empty_nodes:
        log.error(f"FAIL: {len(empty_nodes)} empty nodes: {empty_nodes[:5]}")
        errors += 1
    else:
        log.info("  ✔ No empty nodes")

    # 2. No self-loops
    self_loops = [
        pid for pid, nbrs in graph.items()
        if any(nb["id"] == pid for nb in nbrs)
    ]
    if self_loops:
        log.error(f"FAIL: {len(self_loops)} self-loops: {self_loops[:5]}")
        errors += 1
    else:
        log.info("  ✔ No self-loops")

    # 3. All neighbor IDs are valid paper IDs in graph
    invalid_refs = []
    for pid, nbrs in graph.items():
        for nb in nbrs:
            if nb["id"] not in all_paper_ids:
                invalid_refs.append((pid, nb["id"]))
    if invalid_refs:
        log.warning(f"WARN: {len(invalid_refs)} neighbor IDs not in known papers: "
                    f"{invalid_refs[:3]}")
        warnings += 1
    else:
        log.info("  ✔ All neighbor IDs valid")

    # 4. Score range
    bad_scores = [
        (pid, nb) for pid, nbrs in graph.items()
        for nb in nbrs if not (0.0 <= nb["score"] <= 1.0)
    ]
    if bad_scores:
        log.error(f"FAIL: {len(bad_scores)} edges with out-of-range scores")
        errors += 1
    else:
        log.info("  ✔ All scores in [0.0, 1.0]")

    # 5. Symmetry check (co-citation graphs should be symmetric)
    asymmetric = 0
    for pid, nbrs in graph.items():
        for nb in nbrs:
            nid = nb["id"]
            if nid in graph:
                back_ids = {n["id"] for n in graph[nid]}
                if pid not in back_ids:
                    asymmetric += 1
    if asymmetric:
        log.warning(f"WARN: {asymmetric} asymmetric edges (possible due to MAX_NEIGHBORS trim)")
        warnings += 1
    else:
        log.info("  ✔ Graph is symmetric")

    log.info(f"Validation complete: {errors} errors, {warnings} warnings")
    return errors == 0


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: STATS + SAMPLE CHECK
# ─────────────────────────────────────────────────────────────────────────────

def print_stats(graph: Dict[str, List[Dict]], paper_titles: Dict[str, str]) -> None:
    total_nodes = len(graph)
    total_edges = sum(len(nbrs) for nbrs in graph.values())
    avg_neighbors = total_edges / max(total_nodes, 1)
    all_scores = [nb["score"] for nbrs in graph.values() for nb in nbrs]

    print("\n" + "═"*60)
    print("  CITATION GRAPH STATS")
    print("═"*60)
    print(f"  Total nodes (papers):    {total_nodes}")
    print(f"  Total directed edges:    {total_edges}")
    print(f"  Avg neighbors/paper:     {avg_neighbors:.2f}")
    if all_scores:
        print(f"  Score range:             [{min(all_scores):.3f}, {max(all_scores):.3f}]")
        print(f"  Score mean:              {sum(all_scores)/len(all_scores):.3f}")

    # Distribution of neighbor counts
    from collections import Counter
    dist = Counter(len(nbrs) for nbrs in graph.values())
    print(f"  Neighbor count dist:     {dict(sorted(dist.items()))}")

    # Sample 5 random papers
    print("\n  SAMPLE NODES:")
    sample_pids = random.sample(list(graph.keys()), min(5, len(graph)))
    for pid in sample_pids:
        nbrs = graph[pid]
        title = paper_titles.get(pid, "Unknown")[:50]
        print(f"\n  [{pid}] {title}")
        for nb in nbrs[:3]:
            nb_title = paper_titles.get(nb["id"], "Unknown")[:40]
            print(f"    → {nb['id']} ({nb_title}) score={nb['score']:.4f}")
    print("═"*60 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    t_start = time.perf_counter()
    log.info("=" * 60)
    log.info("  Citation Graph Builder — Part 1")
    log.info("=" * 60)

    # ── Create output directory ───────────────────────────────────────────
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    # ── Step 1: Load citations ────────────────────────────────────────────
    paper_citations, paper_titles = load_paper_citations(INPUT_PATH)

    if len(paper_citations) < 2:
        log.error("Not enough papers to build a graph. Aborting.")
        sys.exit(1)

    # ── Step 2: Build graph ───────────────────────────────────────────────
    graph = build_cocitation_graph(paper_citations)

    if not graph:
        log.error("Graph is empty — no paper pairs met the similarity threshold. "
                  "Try lowering MIN_JACCARD.")
        sys.exit(1)

    # ── Step 3: Validate ─────────────────────────────────────────────────
    all_paper_ids = set(paper_citations.keys())
    valid = validate_graph(graph, all_paper_ids)
    if not valid:
        log.warning("Graph has validation errors. Saving anyway — review the output.")

    # ── Step 4: Stats + sample ────────────────────────────────────────────
    print_stats(graph, paper_titles)

    # ── Step 5: Save ─────────────────────────────────────────────────────
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(graph, f, indent=2, ensure_ascii=False)

    total_time = time.perf_counter() - t_start
    log.info(f"Saved: {OUTPUT_PATH}  ({os.path.getsize(OUTPUT_PATH) / 1024:.1f} KB)")
    log.info(f"Total time: {total_time:.2f}s")
    log.info("Done ✔")


if __name__ == "__main__":
    main()
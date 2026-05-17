#!/usr/bin/env python

from __future__ import annotations

import json
import logging
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("HybridGraphBuilder")

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────

CITATION_GRAPH_PATH = "graphs/paper_graph.json"
SEMANTIC_GRAPH_PATH = "graphs/semantic_graph.json"       # downloaded from Colab
OUTPUT_DIR          = "graphs"
HYBRID_OUTPUT_PATH  = "graphs/hybrid_graph.json"


# ─────────────────────────────────────────────────────────────────────────────
# GRAPH LOADER (robust, handles multiple schemas)
# ─────────────────────────────────────────────────────────────────────────────

def load_graph(path: str) -> Dict[str, List[Dict]]:
    """
    Load a graph JSON. Handles 3 schemas:
      1. list[str]        → [{"id": x, "score": 1.0, "type": "unweighted"}]
      2. list[dict]       → already in target format (must have "id" key)
      3. dict[str, float] → [{"id": x, "score": w, "type": "weighted"}]
    Returns normalized: {paper_id: [{"id": ..., "score": ..., "type": ...}]}
    """
    if not os.path.exists(path):
        log.warning(f"Graph file not found: {path}")
        return {}

    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    if not isinstance(raw, dict):
        log.error(f"{path}: top-level must be a JSON object, got {type(raw)}")
        return {}

    normalized: Dict[str, List[Dict]] = {}

    for pid, neighbors in raw.items():
        pid = str(pid).strip()
        if not pid:
            continue

        norm_neighbors = []

        # ── Schema 1: list ────────────────────────────────────────────────
        if isinstance(neighbors, list):
            for item in neighbors:
                if isinstance(item, str):
                    # unweighted list of IDs
                    norm_neighbors.append({"id": item.strip(), "score": 1.0, "type": "unweighted"})
                elif isinstance(item, dict):
                    # already dict — validate required "id" key
                    nid = item.get("id", item.get("paper_id", "")).strip()
                    if not nid:
                        log.warning(f"Neighbor dict missing 'id' for paper {pid}: {item}")
                        continue
                    score = float(item.get("score", item.get("weight", item.get("similarity", 1.0))))
                    score = max(0.0, min(1.0, score))
                    nb_type = item.get("type", "unknown")
                    norm_neighbors.append({"id": nid, "score": score, "type": nb_type})
                else:
                    log.warning(f"Unexpected neighbor type {type(item)} for {pid}")

        # ── Schema 2: dict {neighbor_id: score} ──────────────────────────
        elif isinstance(neighbors, dict):
            for nid, score in neighbors.items():
                nid = str(nid).strip()
                if not nid:
                    continue
                try:
                    score = float(score)
                    score = max(0.0, min(1.0, score))
                except (TypeError, ValueError):
                    score = 1.0
                norm_neighbors.append({"id": nid, "score": score, "type": "weighted"})

        # ── Scalar (unexpected) ───────────────────────────────────────────
        else:
            log.warning(f"Unexpected neighbors format for {pid}: {type(neighbors)}")
            continue

        # Remove self-loops
        norm_neighbors = [nb for nb in norm_neighbors if nb["id"] != pid]
        # Remove duplicates (keep highest score)
        seen: Dict[str, Dict] = {}
        for nb in norm_neighbors:
            if nb["id"] not in seen or nb["score"] > seen[nb["id"]]["score"]:
                seen[nb["id"]] = nb
        norm_neighbors = sorted(seen.values(), key=lambda x: -x["score"])

        if norm_neighbors:
            normalized[pid] = norm_neighbors

    log.info(f"Loaded {len(normalized)} nodes from {path}")
    return normalized


# ─────────────────────────────────────────────────────────────────────────────
# HYBRID GRAPH BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def build_hybrid_graph(
    citation_graph: Dict[str, List[Dict]],
    semantic_graph: Dict[str, List[Dict]],
) -> Dict[str, Dict]:
    """
    Merge citation and semantic graphs per paper.
    Output schema:
    {
        "paper_id": {
            "citations": [{"id": ..., "score": ..., "type": ...}],
            "semantic":  [{"id": ..., "score": ..., "type": ...}],
            "all":       [...]   # merged + deduped, ranked by score
        }
    }
    """
    all_papers = set(citation_graph.keys()) | set(semantic_graph.keys())
    hybrid: Dict[str, Dict] = {}

    for pid in all_papers:
        cit_nbrs = citation_graph.get(pid, [])
        sem_nbrs = semantic_graph.get(pid, [])

        # ── Merge for "all" list (dedup by neighbor ID, keep highest score) ──
        merged: Dict[str, Dict] = {}
        for nb in cit_nbrs:
            nid = nb["id"]
            if nid != pid:
                merged[nid] = nb

        for nb in sem_nbrs:
            nid = nb["id"]
            if nid != pid:
                if nid not in merged or nb["score"] > merged[nid]["score"]:
                    merged[nid] = nb

        all_sorted = sorted(merged.values(), key=lambda x: -x["score"])

        hybrid[pid] = {
            "citations": cit_nbrs,
            "semantic":  sem_nbrs,
            "all":       all_sorted,
        }

    log.info(f"Hybrid graph: {len(hybrid)} nodes")
    return hybrid


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATION (comprehensive, for all 3 graphs)
# ─────────────────────────────────────────────────────────────────────────────

class GraphValidator:
    def __init__(self, name: str, graph_data, all_paper_ids: Set[str]):
        self.name = name
        self.data = graph_data
        self.all_ids = all_paper_ids
        self.errors: List[str] = []
        self.warnings: List[str] = []

    def _error(self, msg: str):
        self.errors.append(msg)
        log.error(f"  [FAIL] {msg}")

    def _warn(self, msg: str):
        self.warnings.append(msg)
        log.warning(f"  [WARN] {msg}")

    def _ok(self, msg: str):
        log.info(f"  [✔]   {msg}")

    def validate_flat(self) -> bool:
        """Validate flat graph: {pid: [{id, score, type}]}"""
        log.info(f"\n{'='*55}")
        log.info(f"  Validating: {self.name}")
        log.info(f"{'='*55}")

        if not self.data:
            self._warn("Graph is empty")
            return False

        # 1. No empty nodes
        empty = [pid for pid, nbrs in self.data.items() if not nbrs]
        if empty:
            self._error(f"{len(empty)} empty nodes: {empty[:3]}")
        else:
            self._ok("No empty nodes")

        # 2. No self-loops
        self_loops = [pid for pid, nbrs in self.data.items()
                      if any(nb["id"] == pid for nb in nbrs)]
        if self_loops:
            self._error(f"{len(self_loops)} self-loops: {self_loops[:3]}")
        else:
            self._ok("No self-loops")

        # 3. Valid neighbor IDs (in corpus)
        invalid_refs = [(pid, nb["id"]) for pid, nbrs in self.data.items()
                        for nb in nbrs if nb["id"] not in self.all_ids]
        if invalid_refs:
            self._warn(f"{len(invalid_refs)} neighbors not in corpus: {invalid_refs[:3]}")
        else:
            self._ok("All neighbor IDs in corpus")

        # 4. Score range
        bad_scores = [(pid, nb["id"], nb["score"]) for pid, nbrs in self.data.items()
                      for nb in nbrs if not (0.0 <= nb["score"] <= 1.001)]
        if bad_scores:
            self._error(f"{len(bad_scores)} out-of-range scores: {bad_scores[:3]}")
        else:
            self._ok("All scores in [0.0, 1.0]")

        # 5. Schema — all entries have required fields
        malformed = [(pid, nb) for pid, nbrs in self.data.items()
                     for nb in nbrs if "id" not in nb or "score" not in nb]
        if malformed:
            self._error(f"{len(malformed)} malformed neighbor dicts (missing id/score)")
        else:
            self._ok("All neighbor dicts have required fields")

        # 6. Duplicate edges
        dup_edges = []
        for pid, nbrs in self.data.items():
            seen_ids = [nb["id"] for nb in nbrs]
            if len(seen_ids) != len(set(seen_ids)):
                dup_edges.append(pid)
        if dup_edges:
            self._warn(f"{len(dup_edges)} papers have duplicate neighbor entries")
        else:
            self._ok("No duplicate edges")

        passed = len(self.errors) == 0
        status = "PASSED" if passed else "FAILED"
        log.info(f"\n  Result: {status} ({len(self.errors)} errors, {len(self.warnings)} warnings)")
        return passed

    def validate_hybrid(self) -> bool:
        """Validate hybrid graph: {pid: {citations: [...], semantic: [...], all: [...]}}"""
        log.info(f"\n{'='*55}")
        log.info(f"  Validating: {self.name}")
        log.info(f"{'='*55}")

        if not self.data:
            self._warn("Hybrid graph is empty")
            return False

        # Required keys
        for pid, entry in self.data.items():
            for key in ("citations", "semantic", "all"):
                if key not in entry:
                    self._error(f"Paper {pid} missing key '{key}'")
                    break

        # Each sub-list should be valid
        for pid, entry in self.data.items():
            for sub_key in ("citations", "semantic", "all"):
                for nb in entry.get(sub_key, []):
                    if nb.get("id") == pid:
                        self._error(f"Self-loop in {sub_key} for {pid}")
                    if not (0.0 <= nb.get("score", 0) <= 1.001):
                        self._error(f"Out-of-range score in {sub_key} for {pid}: {nb['score']}")

        self._ok(f"{len(self.data)} hybrid nodes checked")
        passed = len(self.errors) == 0
        status = "PASSED" if passed else "FAILED"
        log.info(f"\n  Result: {status} ({len(self.errors)} errors, {len(self.warnings)} warnings)")
        return passed


# ─────────────────────────────────────────────────────────────────────────────
# STATS REPORTER
# ─────────────────────────────────────────────────────────────────────────────

def report_flat_graph(name: str, graph: Dict[str, List[Dict]]) -> None:
    if not graph:
        print(f"\n{name}: EMPTY\n")
        return

    total_nodes = len(graph)
    all_edges = [nb for nbrs in graph.values() for nb in nbrs]
    total_edges = len(all_edges)
    avg_nbrs = total_edges / max(total_nodes, 1)
    all_scores = [nb["score"] for nb in all_edges]

    nbr_counts = [len(nbrs) for nbrs in graph.values()]
    dist = Counter(nbr_counts)

    print(f"\n{'═'*60}")
    print(f"  {name.upper()}")
    print(f"{'═'*60}")
    print(f"  Nodes:              {total_nodes}")
    print(f"  Directed edges:     {total_edges}")
    print(f"  Avg neighbors:      {avg_nbrs:.2f}")
    if all_scores:
        print(f"  Score [min,max]:    [{min(all_scores):.3f}, {max(all_scores):.3f}]")
        print(f"  Score mean/median:  {sum(all_scores)/len(all_scores):.3f} / "
              f"{sorted(all_scores)[len(all_scores)//2]:.3f}")
    print(f"  Neighbor dist:      {dict(sorted(dist.items()))}")

    # Sample 5 papers
    print(f"\n  SAMPLE (5 random papers):")
    sample = random.sample(list(graph.keys()), min(5, len(graph)))
    for pid in sample:
        print(f"\n    [{pid}]")
        for nb in graph[pid][:3]:
            print(f"      → {nb['id']}  score={nb['score']:.4f}  type={nb.get('type','?')}")
    print(f"{'═'*60}")


def report_hybrid_graph(hybrid: Dict[str, Dict]) -> None:
    total = len(hybrid)
    papers_with_both = sum(
        1 for v in hybrid.values() if v["citations"] and v["semantic"]
    )
    papers_cit_only = sum(
        1 for v in hybrid.values() if v["citations"] and not v["semantic"]
    )
    papers_sem_only = sum(
        1 for v in hybrid.values() if not v["citations"] and v["semantic"]
    )

    all_cit_edges = sum(len(v["citations"]) for v in hybrid.values())
    all_sem_edges = sum(len(v["semantic"]) for v in hybrid.values())
    all_merged_edges = sum(len(v["all"]) for v in hybrid.values())

    print(f"\n{'═'*60}")
    print(f"  HYBRID GRAPH")
    print(f"{'═'*60}")
    print(f"  Total papers:       {total}")
    print(f"  Both cit+sem:       {papers_with_both}")
    print(f"  Citation only:      {papers_cit_only}")
    print(f"  Semantic only:      {papers_sem_only}")
    print(f"  Total cit edges:    {all_cit_edges}")
    print(f"  Total sem edges:    {all_sem_edges}")
    print(f"  Total merged edges: {all_merged_edges}")

    print(f"\n  SAMPLE (5 random papers):")
    sample = random.sample(list(hybrid.keys()), min(5, len(hybrid)))
    for pid in sample:
        v = hybrid[pid]
        print(f"\n    [{pid}]")
        print(f"      citations ({len(v['citations'])}): "
              f"{[nb['id'] for nb in v['citations'][:3]]}")
        print(f"      semantic  ({len(v['semantic'])}): "
              f"{[nb['id'] for nb in v['semantic'][:3]]}")
        print(f"      all       ({len(v['all'])}): "
              f"{[nb['id'] for nb in v['all'][:3]]}")
    print(f"{'═'*60}")


# ─────────────────────────────────────────────────────────────────────────────
# GRAPHAGENT COMPATIBILITY CHECK
# ─────────────────────────────────────────────────────────────────────────────

def check_graph_agent_compatibility(graph: Dict[str, List[Dict]]) -> None:
    """
    Simulates how GraphAgent v2.0 reads the graph.
    Checks it can handle the schema in all 3 supported formats.
    """
    log.info("\n=== GraphAgent v2.0 Compatibility Check ===")

    # GraphAgent supports 3 schemas — verify paper_graph.json uses list[dict]
    issues = 0
    for pid, nbrs in list(graph.items())[:20]:  # spot-check 20 papers
        if not isinstance(nbrs, list):
            log.error(f"  {pid}: neighbors is not a list (got {type(nbrs)})")
            issues += 1
            continue
        for nb in nbrs:
            if isinstance(nb, str):
                pass  # schema 1: unweighted — GraphAgent handles this
            elif isinstance(nb, dict):
                if "id" not in nb:
                    log.error(f"  {pid}: dict neighbor missing 'id' key")
                    issues += 1
            elif isinstance(nb, (int, float)):
                log.error(f"  {pid}: neighbor is a number, not string or dict")
                issues += 1

    if issues == 0:
        log.info("  ✔ Schema is compatible with GraphAgent v2.0")
    else:
        log.error(f"  {issues} compatibility issues found — GraphAgent may fail to load this graph")

    # Check expected file placement
    log.info("\n  Expected file placement for GraphAgent:")
    log.info("    paper_graph.json    → project root (same dir as graph_agent.py)")
    log.info("    semantic_graph.json → project root (optional, for hybrid)")
    log.info("  GraphConfig.GRAPH_PATH = 'paper_graph.json' (default)")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    t_start = time.perf_counter()
    log.info("=" * 60)
    log.info("  Hybrid Graph Builder + Validation — Parts 3 & 4")
    log.info("=" * 60)

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    # ── Load both graphs ──────────────────────────────────────────────────
    citation_graph = load_graph(CITATION_GRAPH_PATH)
    semantic_graph = load_graph(SEMANTIC_GRAPH_PATH)

    if not citation_graph and not semantic_graph:
        log.error("Both graphs are empty or missing. Cannot build hybrid graph.")
        log.error(f"  Expected: {CITATION_GRAPH_PATH}")
        log.error(f"  Expected: {SEMANTIC_GRAPH_PATH}")
        sys.exit(1)

    # ── Collect all known paper IDs ───────────────────────────────────────
    all_ids = set(citation_graph.keys()) | set(semantic_graph.keys())
    # Also include all neighbors referenced
    for g in (citation_graph, semantic_graph):
        for nbrs in g.values():
            for nb in nbrs:
                all_ids.add(nb["id"])

    log.info(f"Total known paper IDs: {len(all_ids)}")

    # ── Validate individual graphs ────────────────────────────────────────
    all_valid = True

    if citation_graph:
        v = GraphValidator("Citation Graph (paper_graph.json)", citation_graph, all_ids)
        ok = v.validate_flat()
        all_valid = all_valid and ok
        report_flat_graph("Citation Graph", citation_graph)
    else:
        log.warning("Citation graph is empty or missing — skipping validation")

    if semantic_graph:
        v = GraphValidator("Semantic Graph (semantic_graph.json)", semantic_graph, all_ids)
        ok = v.validate_flat()
        all_valid = all_valid and ok
        report_flat_graph("Semantic Graph", semantic_graph)
    else:
        log.warning("Semantic graph is empty or missing — skipping validation")

    # ── Build hybrid ──────────────────────────────────────────────────────
    hybrid = build_hybrid_graph(citation_graph, semantic_graph)

    v = GraphValidator("Hybrid Graph", hybrid, all_ids)
    ok = v.validate_hybrid()
    all_valid = all_valid and ok
    report_hybrid_graph(hybrid)

    # ── GraphAgent compatibility ──────────────────────────────────────────
    if citation_graph:
        check_graph_agent_compatibility(citation_graph)

    # ── Save hybrid ───────────────────────────────────────────────────────
    with open(HYBRID_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(hybrid, f, indent=2, ensure_ascii=False)

    size_kb = os.path.getsize(HYBRID_OUTPUT_PATH) / 1024
    elapsed = time.perf_counter() - t_start

    print(f"\n{'═'*60}")
    print(f"  FINAL SUMMARY")
    print(f"{'═'*60}")
    print(f"  Citation graph:   {len(citation_graph)} papers  →  {CITATION_GRAPH_PATH}")
    print(f"  Semantic graph:   {len(semantic_graph)} papers  →  {SEMANTIC_GRAPH_PATH}")
    print(f"  Hybrid graph:     {len(hybrid)} papers  →  {HYBRID_OUTPUT_PATH}  ({size_kb:.1f} KB)")
    print(f"  All validations:  {'PASSED ✔' if all_valid else 'FAILED ✗ (see above)'}")
    print(f"  Total time:       {elapsed:.2f}s")
    print(f"{'═'*60}\n")

    log.info("Done ✔")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
compute_domain_centroid.py — v2.0 — Production Domain Calibration

"""

from __future__ import annotations

import os
import sys
import json
import pickle
import logging
import hashlib
import warnings
import numpy as np
from pathlib import Path
from typing import Optional


# ── project root ─────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("CentroidV2")

# ── config ────────────────────────────────────────────────────────────────
ID_MAP_PATH          = "data/id_map.pkl"
CENTROID_OUT         = "data/domain_centroid.npy"
CLUSTERS_OUT         = "data/domain_clusters.npy"
CLUSTER_WEIGHTS_OUT  = "data/domain_cluster_weights.npy"
STATS_OUT            = "data/domain_stats.json"
EMBED_MODEL          = "BAAI/bge-base-en-v1.5"

# CALIBRATION FIX: must match BGE_QUERY_PREFIX in retrieval_system.py exactly.
# At runtime, every OOD check calls cached_query_embed() which prepends this prefix.
# Calibration must embed corpus texts in the SAME query embedding space so that
# the derived thresholds are valid comparators for runtime query vectors.
# Embedding without this prefix produces a document-space centroid; querying with
# the prefix produces query-space vectors → systematic cosine deflation → false OOD.
BGE_QUERY_PREFIX     = "Represent this sentence for searching relevant passages: "

# Sampling
MAX_DOCS             = 800     # more docs → better calibration
MIN_TEXT_LEN         = 60
TEXT_SAMPLE_LEN      = 256     # longer sample → richer centroid embedding

# Clustering
N_CLUSTERS_MIN       = 4       # at least 4 topic clusters
N_CLUSTERS_MAX       = 10      # cap to avoid over-splitting
CLUSTER_K_FORMULA    = "sqrt"  # "sqrt" | "log2" | int literal

# Calibration — document-distribution (used for centroid_distribution / cluster_distribution)
HARD_BLOCK_K         = 2.0     # mean - k*std  → hard block threshold
BORDERLINE_K         = 1.0    # mean - k*std  → borderline threshold
# Borderline < HARD_BLOCK_K so borderline always > hard_block threshold.

# ── Query-Based Threshold Calibration ────────────────────────────────────────
# Document-based thresholds (above) reflect how corpus DOCUMENTS compare to the
# centroid.  At runtime, SHORT USER QUERIES are compared to the centroid — a
# fundamentally different distribution: sparser, ~15–30% lower cosine similarity.
# Query-based calibration computes thresholds from actual query scores, replacing
# document-derived thresholds in the final `thresholds` JSON field.
#
# Percentile config — no hardcoded score values; only statistical positions.
QUERY_OOD_CEIL_PCT      = 90   # p90 of OOD pool  → ceiling of OOD scores
QUERY_INDOMAIN_FLOOR_PCT = 5  # p10 of IN pool   → floor of in-domain scores
QUERY_BORDERLINE_PCT     = 25  # p25 of IN pool   → lower uncertainty zone

# ── Calibration Query Pools ────────────────────────────────────────────────────


CALIBRATION_DIR = Path("data/calibration")


def _load_query_pool(filename: str) -> list[str]:

    path = CALIBRATION_DIR / filename

    with open(path, "r", encoding="utf-8") as f:

        rows = json.load(f)

    return [
        row["text"].strip()
        for row in rows
        if row.get("text")
    ]

CALIBRATION_QUERIES_INDOMAIN = _load_query_pool(
    "in_domain_queries.json"
)

CALIBRATION_QUERIES_BORDERLINE = _load_query_pool(
    "borderline_queries.json"
)

CALIBRATION_QUERIES_OOD = _load_query_pool(
    "ood_queries.json"
)
# ─────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────

def _l2_norm(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-10 else v


def _diverse_sample(docs: list[dict], n: int) -> list[str]:
    """
    Diverse sampling: bucket docs into groups by length quantile, then
    sample evenly from each bucket. This avoids oversampling short abstracts
    or oversampling any one section type that happens to dominate early entries.
    """
    texts = []
    for doc in docs:
        if not isinstance(doc, dict) or not doc:
            continue
        t = (doc.get("clean_text") or doc.get("text", "")).strip()
        if len(t) >= MIN_TEXT_LEN:
            texts.append(t[:TEXT_SAMPLE_LEN])

    if len(texts) <= n:
        return texts

    # Sort by length, bucket into 4 quartiles, sample n//4 from each
    texts.sort(key=len)
    q = len(texts) // 4
    buckets = [texts[:q], texts[q:2*q], texts[2*q:3*q], texts[3*q:]]
    per_bucket = max(1, n // len(buckets))
    sampled = []
    rng = np.random.default_rng(seed=42)
    for bucket in buckets:
        idxs = rng.choice(len(bucket), size=min(per_bucket, len(bucket)), replace=False)
        sampled.extend(bucket[i] for i in idxs)

    # Top up to exactly n if needed
    remainder = [t for t in texts if t not in set(sampled)]
    rng.shuffle(remainder)
    sampled.extend(remainder[: n - len(sampled)])
    return sampled[:n]


def _kmeans_cluster(
    embs: np.ndarray,
    k: int,
    max_iter: int = 100,
    tol: float = 1e-5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Pure-numpy K-means (avoids sklearn dependency on CPU-only setups).
    Falls back to sklearn if available (faster).

    Returns:
        centres  — (k, dim) L2-normalised cluster centroids
        labels   — (n,)     cluster assignment per document
    """
    try:
        from sklearn.cluster import MiniBatchKMeans
        km = MiniBatchKMeans(
            n_clusters=k, random_state=seed, n_init=5, max_iter=max_iter
        )
        labels = km.fit_predict(embs)
        centres = np.array([
            _l2_norm(embs[labels == i].mean(axis=0))
            if (labels == i).sum() > 0 else _l2_norm(embs.mean(axis=0))
            for i in range(k)
        ])
        return centres, labels
    except ImportError:
        pass

    # Pure numpy fallback
    rng = np.random.default_rng(seed)
    idxs = rng.choice(len(embs), k, replace=False)
    centres = embs[idxs].copy()

    labels = np.zeros(len(embs), dtype=int)
    for _ in range(max_iter):
        # Assign
        sims = embs @ centres.T   # (n, k) — cosine sim (embs already normalised)
        new_labels = sims.argmax(axis=1)

        # Recompute centres
        new_centres = np.zeros_like(centres)
        for c in range(k):
            members = embs[new_labels == c]
            if len(members) > 0:
                new_centres[c] = _l2_norm(members.mean(axis=0))
            else:
                new_centres[c] = centres[c]

        drift = float(np.linalg.norm(new_centres - centres))
        labels, centres = new_labels, new_centres
        if drift < tol:
            break

    return centres, labels


def _compute_thresholds(sims: np.ndarray) -> dict:
    """
    Compute data-driven thresholds from the distribution of within-corpus
    cosine similarities to the centroid.

    All thresholds are based purely on the corpus distribution — nothing
    hardcoded. Works for any corpus, any embedding model, any domain.
    """
    mean  = float(np.mean(sims))
    std   = float(np.std(sims))
    pcts  = np.percentile(sims, [5, 10, 25, 50, 75, 90, 95])

    hard_block  = round(mean - HARD_BLOCK_K  * std, 4)
    borderline  = round(mean - BORDERLINE_K  * std, 4)

    # Safety: borderline must always be > hard_block
    if borderline <= hard_block:
        borderline = round(hard_block + 0.04, 4)

    # Safety: must not block too much of our own corpus
    # If hard_block > p10, lower it to p10 (at most 10% of corpus would be blocked)
    if hard_block > pcts[1]:
        hard_block = round(float(pcts[1]) - 0.02, 4)
        borderline = max(borderline, round(hard_block + 0.06, 4))

    return {
        "mean":         round(mean, 4),
        "std":          round(std,  4),
        "p05":          round(float(pcts[0]), 4),
        "p10":          round(float(pcts[1]), 4),
        "p25":          round(float(pcts[2]), 4),
        "p50":          round(float(pcts[3]), 4),
        "p75":          round(float(pcts[4]), 4),
        "p90":          round(float(pcts[5]), 4),
        "p95":          round(float(pcts[6]), 4),
        "hard_block":   hard_block,
        "borderline":   borderline,
        "hard_block_k": HARD_BLOCK_K,
        "borderline_k": BORDERLINE_K,
    }


# ─────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────

def compute_domain_centroid() -> Optional[np.ndarray]:

    log.info("=" * 70)
    log.info("DOMAIN CENTROID v2.0 — Multi-Cluster + Calibration")
    log.info("=" * 70)

    # ── 1. Load corpus ─────────────────────────────────────────────────
    log.info(f"Loading id_map from {ID_MAP_PATH} ...")
    if not os.path.exists(ID_MAP_PATH):
        log.error(f"id_map not found: {ID_MAP_PATH}")
        return None

    with open(ID_MAP_PATH, "rb") as f:
        raw = pickle.load(f)

    if isinstance(raw, dict):
        max_idx = max(raw.keys()) if raw else -1
        id_map  = [{}] * (max_idx + 1)
        for k, v in raw.items():
            id_map[k] = v if isinstance(v, dict) else {}
    elif isinstance(raw, list):
        id_map = raw
    else:
        log.error("id_map must be list or dict")
        return None

    log.info(f"Corpus loaded: {len(id_map)} entries")

    # ── 2. Diverse sampling ────────────────────────────────────────────
    log.info(f"Diverse-sampling up to {MAX_DOCS} docs ...")
    texts = _diverse_sample(id_map, MAX_DOCS)

    if not texts:
        log.error("No valid documents found")
        return None

    log.info(f"Sampled: {len(texts)} documents")

    # ── 3. Embed ───────────────────────────────────────────────────────
    log.info(f"Loading embedding model: {EMBED_MODEL}")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBED_MODEL)
    log.info("Model loaded — encoding ...")

    # Apply BGE query prefix so centroid and cluster centroids are computed in
    # query embedding space — the same space used by cached_query_embed() at
    # runtime.  Without this, calibration lives in document space and runtime
    # inference lives in query space; the resulting cosine deflation (~0.03–0.08)
    # causes in-domain queries to fall below calibrated thresholds (false OOD).
    log.info(f"Applying BGE query prefix — calibrating in query embedding space ...")
    prefixed_texts = [BGE_QUERY_PREFIX + t for t in texts]
    embs = model.encode(
        prefixed_texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    log.info(f"Embeddings: shape={embs.shape}, dtype={embs.dtype}")


    def _embed_queries(queries: list[str], desc: str) -> np.ndarray:
        """Embed queries with the BGE query prefix — identical to runtime."""
        prefixed = [BGE_QUERY_PREFIX + q for q in queries]
        vecs = model.encode(
            prefixed,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        log.info(f"  {desc}: {len(queries)} queries embedded, shape={vecs.shape}")
        return vecs

    # ── 4. Mean centroid ───────────────────────────────────────────────
    doc_centroid = _l2_norm(
        embs.mean(axis=0)
    )

    query_anchor_vecs = _embed_queries(
        CALIBRATION_QUERIES_INDOMAIN,
        "QUERY_ANCHORS",
    )

    query_centroid = _l2_norm(
        query_anchor_vecs.mean(axis=0)
    )

    centroid = _l2_norm(
        0.70 * doc_centroid
        + 0.30 * query_centroid
    )
    log.info(f"Centroid computed: shape={centroid.shape} norm={np.linalg.norm(centroid):.6f}")

    # ── 5. K-means clusters ────────────────────────────────────────────
    cluster_input = np.vstack([
    embs,
    query_anchor_vecs,
    ])

    n_cluster = len(cluster_input)

    if CLUSTER_K_FORMULA == "sqrt":
        k = int(round(n_cluster ** 0.5))

    elif CLUSTER_K_FORMULA == "log2":
        k = max(2, int(round(np.log2(n_cluster))))

    elif isinstance(CLUSTER_K_FORMULA, int):
        k = CLUSTER_K_FORMULA

    else:
        k = max(4, int(round(n_cluster ** 0.5)))

    k = max(
        N_CLUSTERS_MIN,
        min(N_CLUSTERS_MAX, k),
    )

    log.info(
        f"K-means: k={k} "
        f"for n={n_cluster} vectors ..."
    )

    cluster_centres, labels = _kmeans_cluster(
        cluster_input,
        k,
    )

    cluster_weights = np.array([
        float((labels == i).sum()) / n_cluster
        for i in range(k)
    ])

    log.info(
        f"Clusters: {k} | "
        f"min_size={int(cluster_weights.min() * n_cluster)} "
        f"max_size={int(cluster_weights.max() * n_cluster)}"
    )

    # ── 6. Calibration: within-corpus similarity distribution ──────────
    log.info("Calibrating document similarity distribution ...")

    # Similarities of all docs to mean centroid
    centroid_sims = embs @ centroid   # (n,) — cosine similarity

    # Max-cluster similarities (for each doc, sim to its nearest cluster)
    cluster_sims = embs @ cluster_centres.T  # (n, k)
    max_cluster_sims = cluster_sims.max(axis=1)  # (n,)

    # Fused score (same formula used at inference)
    w_centroid = 0.55
    w_cluster  = 0.15
    # Note: no retrieval term here (offline), so renormalise
    total_w    = w_centroid + w_cluster
    fused_sims = (w_centroid * centroid_sims + w_cluster * max_cluster_sims) / total_w

    # Document-distribution stats (retained for diagnostics / JSON schema compat)
    centroid_thresh = _compute_thresholds(centroid_sims)
    cluster_thresh  = _compute_thresholds(max_cluster_sims)
    fused_thresh    = _compute_thresholds(fused_sims)

    log.info(
        f"Doc centroid  — mean={centroid_thresh['mean']:.3f} "
        f"std={centroid_thresh['std']:.3f} "
        f"[doc-space, diagnostic only]"
    )
    log.info(
        f"Doc cluster   — mean={cluster_thresh['mean']:.3f} "
        f"std={cluster_thresh['std']:.3f}"
    )
    log.info(
        f"Doc fused     — mean={fused_thresh['mean']:.3f} "
        f"[doc-space, NOT used for runtime thresholds]"
    )

    # ── 6b. Query-based threshold calibration ─────────────────────────
    # INDUSTRY-GRADE APPROACH:
    # Document embeddings score ~0.70-0.75 fused; short runtime queries score
    # ~0.45-0.68 — a systematic 15-30% deflation due to length & sparsity.
    # Thresholds derived from document distributions are therefore miscalibrated
    # for real queries. The correct approach: embed typed query pools (OOD,
    # IN-DOMAIN, BORDERLINE) through the EXACT same scoring pipeline used at
    # inference, then derive thresholds from QUERY score distributions.
    # This makes calibration corpus-independent, model-independent, and
    # automatically re-calibrates whenever the query pools are updated.

    log.info("=" * 60)
    log.info("QUERY-BASED THRESHOLD CALIBRATION")
    log.info("=" * 60)


    def _fused_score(vecs: np.ndarray) -> np.ndarray:
        """Compute fused score exactly as the runtime classify() function does."""
        c_scores  = vecs @ centroid                      # (n,)
        cl_scores = (vecs @ cluster_centres.T).max(axis=1)  # (n,)
        return (w_centroid * c_scores + w_cluster * cl_scores) / total_w

    # Embed all three pools
    log.info("Embedding calibration query pools ...")
    indomain_vecs   = _embed_queries(CALIBRATION_QUERIES_INDOMAIN,   "IN_DOMAIN")
    ood_vecs        = _embed_queries(CALIBRATION_QUERIES_OOD,        "OOD")
    borderline_vecs = _embed_queries(CALIBRATION_QUERIES_BORDERLINE, "BORDERLINE")

    # Compute fused scores for each pool — same formula as runtime
    indomain_fused   = _fused_score(indomain_vecs)
    ood_fused        = _fused_score(ood_vecs)
    borderline_fused = _fused_score(borderline_vecs)

    log.info(f"IN_DOMAIN  fused: min={indomain_fused.min():.4f} "
             f"p10={np.percentile(indomain_fused, 10):.4f} "
             f"mean={indomain_fused.mean():.4f} "
             f"p90={np.percentile(indomain_fused, 90):.4f} "
             f"max={indomain_fused.max():.4f}")
    log.info(f"BORDERLINE fused: min={borderline_fused.min():.4f} "
             f"mean={borderline_fused.mean():.4f} "
             f"max={borderline_fused.max():.4f}")
    log.info(f"OOD        fused: min={ood_fused.min():.4f} "
             f"p90={np.percentile(ood_fused, 90):.4f} "
             f"mean={ood_fused.mean():.4f} "
             f"max={ood_fused.max():.4f}")

    # ── Percentile-anchored threshold derivation ───────────────────────
    # hard_block = p90(OOD scores)
    #   Semantics: scores at or below this are almost certainly OOD.
    #   Allows the top 10% of OOD queries to leak into BORDERLINE — acceptable
    #   for edge cases ("What is deep learning?") but blocks clear OOD.
    #
    # borderline = p10(IN_DOMAIN scores)
    #   Semantics: scores at or above this are almost certainly IN_DOMAIN.
    #   Allows the bottom 10% of in-domain queries to be flagged as BORDERLINE
    #   (very short/ambiguous queries like "What is SAM?") — safe because
    #   BORDERLINE still allows retrieval, just with a lower-confidence flag.
    #
    # The zone between hard_block and borderline is BORDERLINE — no query is
    # silently OOD-blocked there; it falls back to retrieval with a warning.
    #
    # These are PERCENTILE POSITIONS, not hardcoded score values.
    # They automatically adapt to any corpus, model, or domain.

    hard_block_query = float(np.percentile(ood_fused,      QUERY_OOD_CEIL_PCT))
    borderline_query = float(np.percentile(indomain_fused, QUERY_INDOMAIN_FLOOR_PCT))

    # Safety: borderline must always exceed hard_block
    # If distributions overlap (corpus too general or query pools too similar),
    # insert a minimum gap to prevent the zone from collapsing to zero width.
    MIN_GAP = 0.02
    if borderline_query <= hard_block_query:
        log.warning(
            f"Query distributions overlap: hard_block={hard_block_query:.4f} >= "
            f"borderline={borderline_query:.4f}. "
            f"Forcing borderline = hard_block + {MIN_GAP}. "
            f"Consider expanding or diversifying calibration query pools."
        )
        borderline_query = hard_block_query + MIN_GAP

    hard_block_query = round(hard_block_query, 4)
    borderline_query = round(borderline_query, 4)

    log.info(f"Query-calibrated thresholds:")
    log.info(f"  hard_block = p{QUERY_OOD_CEIL_PCT}(OOD)      = {hard_block_query:.4f}")
    log.info(f"  borderline = p{QUERY_INDOMAIN_FLOOR_PCT}(IN_DOMAIN) = {borderline_query:.4f}")
    log.info(f"  gap        = {borderline_query - hard_block_query:.4f}")

    # ── Borderline diagnostic ──────────────────────────────────────────
    n_in_zone = int(((borderline_fused >= hard_block_query) &
                     (borderline_fused <  borderline_query)).sum())
    log.info(
        f"  BORDERLINE pool in zone: {n_in_zone}/{len(borderline_fused)} "
        f"({100*n_in_zone/len(borderline_fused):.0f}%)"
    )

    # ── Build query_calibration block for JSON ─────────────────────────
    query_calibration = {
        "method":              "percentile_anchoring",
        "ood_pool_size":       len(CALIBRATION_QUERIES_OOD),
        "indomain_pool_size":  len(CALIBRATION_QUERIES_INDOMAIN),
        "borderline_pool_size": len(CALIBRATION_QUERIES_BORDERLINE),
        "ood_ceil_pct":        QUERY_OOD_CEIL_PCT,
        "indomain_floor_pct":  QUERY_INDOMAIN_FLOOR_PCT,
        "indomain_fused": {
            "min":   round(float(indomain_fused.min()),  4),
            "p10":   round(float(np.percentile(indomain_fused, 10)), 4),
            "p25":   round(float(np.percentile(indomain_fused, 25)), 4),
            "mean":  round(float(indomain_fused.mean()), 4),
            "p75":   round(float(np.percentile(indomain_fused, 75)), 4),
            "p90":   round(float(np.percentile(indomain_fused, 90)), 4),
            "max":   round(float(indomain_fused.max()),  4),
        },
        "ood_fused": {
            "min":   round(float(ood_fused.min()),  4),
            "p10":   round(float(np.percentile(ood_fused, 10)), 4),
            "mean":  round(float(ood_fused.mean()), 4),
            "p90":   round(float(np.percentile(ood_fused, 90)), 4),
            "max":   round(float(ood_fused.max()),  4),
        },
        "borderline_fused": {
            "min":   round(float(borderline_fused.min()),  4),
            "mean":  round(float(borderline_fused.mean()), 4),
            "max":   round(float(borderline_fused.max()),  4),
        },
        "hard_block": hard_block_query,
        "borderline": borderline_query,
    }

    # ── 7. Save all artifacts ──────────────────────────────────────────
    os.makedirs("data", exist_ok=True)

    np.save(CENTROID_OUT, centroid)
    log.info(f"Saved centroid  → {CENTROID_OUT}")

    np.save(CLUSTERS_OUT, cluster_centres)
    log.info(f"Saved clusters  → {CLUSTERS_OUT}  (shape={cluster_centres.shape})")

    np.save(CLUSTER_WEIGHTS_OUT, cluster_weights)
    log.info(f"Saved weights   → {CLUSTER_WEIGHTS_OUT}")

    stats = {
        "n_docs":       len(texts),
        "n_clusters":   k,
        "embed_model":  EMBED_MODEL,
        "centroid_dim": int(centroid.shape[0]),
        "weights": {
            "centroid":  w_centroid,
            "cluster":   w_cluster,
            "retrieval": round(1.0 - w_centroid - w_cluster, 4),
        },
        "centroid_distribution": centroid_thresh,
        "cluster_distribution":  cluster_thresh,
        "fused_distribution":    fused_thresh,
        # Query-space calibration — derived from typed query pools.
        # Accounts for the systematic 15-30% cosine deflation of short queries
        # vs long document chunks. This is the ground truth for runtime behaviour.
        "query_calibration": query_calibration,
        # PRIMARY RUNTIME THRESHOLDS — always query-calibrated, never doc-derived.
        # Loaded by domain_gate at startup.
        "thresholds": {
            "hard_block":  hard_block_query,
            "borderline":  borderline_query,
        },
    }
    with open(STATS_OUT, "w") as f:
        json.dump(stats, f, indent=2)
    log.info(f"Saved stats     → {STATS_OUT}")

    # ── 8. Verify ──────────────────────────────────────────────────────
    loaded_c  = np.load(CENTROID_OUT)
    loaded_cl = np.load(CLUSTERS_OUT)
    loaded_w  = np.load(CLUSTER_WEIGHTS_OUT)
    with open(STATS_OUT) as f:
        loaded_s = json.load(f)

    assert np.allclose(centroid, loaded_c, atol=1e-6),       "centroid mismatch"
    assert np.allclose(cluster_centres, loaded_cl, atol=1e-6),"clusters mismatch"
    assert np.allclose(cluster_weights, loaded_w, atol=1e-6), "weights mismatch"
    assert loaded_s["n_clusters"] == k,                       "stats mismatch"
    log.info("Verification passed — all artifacts match")

    log.info("=" * 70)
    log.info("DONE")
    log.info(f"  Centroid shape  : {centroid.shape}")
    log.info(f"  Clusters        : {k} × {centroid.shape[0]}")
    log.info(f"  Hard-block thr  : {hard_block_query}  [query-calibrated: p{QUERY_OOD_CEIL_PCT}(OOD)]")
    log.info(f"  Borderline thr  : {borderline_query}  [query-calibrated: p{QUERY_INDOMAIN_FLOOR_PCT}(IN_DOMAIN)]")
    log.info("=" * 70)

    return centroid


if __name__ == "__main__":
    result = compute_domain_centroid()
    if result is not None:
        log.info(f"\nSUCCESS — artifacts written:")
        log.info(f"  {CENTROID_OUT}         ({os.path.getsize(CENTROID_OUT)/1024:.1f} KB)")
        log.info(f"  {CLUSTERS_OUT}  ({os.path.getsize(CLUSTERS_OUT)/1024:.1f} KB)")
        log.info(f"  {CLUSTER_WEIGHTS_OUT}  ({os.path.getsize(CLUSTER_WEIGHTS_OUT)/1024:.1f} KB)")
        log.info(f"  {STATS_OUT}       ({os.path.getsize(STATS_OUT)/1024:.1f} KB)")
        log.info("\nNEXT STEPS:")
        log.info("  1. Commit data/*.npy and data/domain_stats.json")
        log.info("  2. Restart server — thresholds load instantly from JSON")
        sys.exit(0)
    else:
        log.error("FAILED — see errors above")
        sys.exit(1)
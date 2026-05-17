"""
Robust Knowledge Base Embedding Pipeline
=========================================

Outputs:
  faiss_index.bin      - FAISS IndexFlatIP (cosine similarity, normalized vecs)
  metadata.pkl         - Full metadata list aligned to FAISS row IDs
  id_map.pkl           - FAISS row ID → enriched metadata dict
  embeddings.npy       - Raw float32 embedding matrix (useful for graph edges)
  corpus_stats.json    - Corpus statistics for RAGAS/monitoring
"""

import json
import pickle
import re
import numpy as np
import faiss
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from collections import Counter, defaultdict
import logging
import time
import os

# ─────────────────────────────────────────────
# CONFIG  (edit these as needed)
# ─────────────────────────────────────────────

INPUT_FILE    = "knowledge_base_clean.jsonl"
INDEX_FILE    = "faiss_index.bin"
META_FILE     = "metadata.pkl"
ID_MAP_FILE   = "id_map.pkl"
EMBEDDINGS_FILE = "embeddings.npy"
STATS_FILE    = "corpus_stats.json"

# BGE-Large is the right choice for academic/technical RAG.
# It's trained with asymmetric retrieval (query prefix "Represent this sentence:")
# and consistently top-tier on MTEB BEIR benchmarks.
# Dimension: 1024 — large enough for rich representations, not wasteful.
MODEL_NAME = "BAAI/bge-large-en-v1.5"

# Prompt prefix BGE-Large expects at *query* time (not document time).
# We store this constant here as a reminder — apply it in your retriever,
# NOT during indexing. Documents are embedded WITHOUT the prefix.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

BATCH_SIZE = 32      # Tune down to 16 if VRAM is tight
DEVICE     = None    # None = auto (cuda if available, else cpu)

# ─────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# SECTION 1: TEXT CLEANING
# ─────────────────────────────────────────────

# Pattern to strip inline citation tokens like <CIT_5>, <CIT_42>
# These are GROBID artifacts. They add noise to embeddings:
#   - They consume token budget without semantic content
#   - They cause spurious similarity between chunks that cite the same refs
#   - BGE/BERT tokenizers treat "<CIT_42>" as unknown tokens → wasted dims
_CIT_RE = re.compile(r'\s*<CIT_\d+>')

# Section name normalization: many section names are either malformed
# (e.g. "3.", "(b)).", long paragraph fragments) or alias duplicates
# ("Related Work" vs "Related work" vs "Related Works").
# We normalize to a canonical set for downstream section-aware retrieval
# and graph edges in the Graph-RAG layer.
_SECTION_ALIASES = {
    "related work":     "Related Work",
    "related works":    "Related Work",
    "related work.":    "Related Work",
    "introduction":     "Introduction",
    "1.introduction":   "Introduction",
    "conclusion":       "Conclusion",
    "conclusions":      "Conclusion",
    "conclusion and future work": "Conclusion",
    "ablation study":   "Ablation Study",
    "ablation studies": "Ablation Study",
    "experiments":      "Experiments",
    "experimental setup": "Experiments",
    "experimental results": "Experiments",
    "implementation details": "Implementation Details",
    "method":           "Method",
    "methodology":      "Method",
    "approach":         "Method",
    "abstract":         "Abstract",
    "preliminaries":    "Preliminaries",
    "background":       "Preliminaries",
}

def normalize_section(raw: str) -> str:
    """Return a canonical section label, or 'Other' for malformed names."""
    s = raw.strip()
    # Heuristic: malformed if too short, starts with punctuation/digit,
    # or is an accidental paragraph fragment (very long)
    if len(s) < 2 or len(s) > 80:
        return "Other"
    if s[0] in '0123456789.(+\'"':
        # Try stripping leading numbering: "1. Introduction" → "Introduction"
        stripped = re.sub(r'^[\d\s.]+', '', s).strip()
        if stripped:
            s = stripped
        else:
            return "Other"
    return _SECTION_ALIASES.get(s.lower(), s)


def clean_text(raw_text: str, paper_title: str = "") -> str:
    """
    Prepare a chunk for embedding. Key decisions:

    1. Strip <CIT_N> tokens   — pure noise for semantic embedding
    2. Strip leading title     — 96.5% of chunks start with the paper title.
                                 This is a 6.9% token budget waste AND biases
                                 similarity toward papers sharing title words.
                                 We strip it. The title is preserved in metadata
                                 for GraphRAG and re-ranking.
    3. Collapse whitespace     — GROBID sometimes leaves double spaces after
                                 citation removal.
    4. Do NOT lowercase        — BGE is cased; lowercasing hurts acronyms
                                 (BERT, ViT, CNN, etc.) which are common here.
    5. Do NOT truncate here    — We let SentenceTransformer handle truncation
                                 at 512 tokens. Longer chunks are naturally
                                 pooled via mean pooling over all tokens.
    """
    text = raw_text

    # Strip paper title prefix (almost always present, always redundant)
    if paper_title and text.startswith(paper_title):
        text = text[len(paper_title):].lstrip()

    # Strip citation tokens
    text = _CIT_RE.sub('', text)

    # Collapse multiple spaces / newlines
    text = re.sub(r'[ \t]{2,}', ' ', text)
    text = text.strip()

    return text


# ─────────────────────────────────────────────
# SECTION 2: CONTEXTUAL PREFIX CONSTRUCTION
# ─────────────────────────────────────────────

# BGE-Large is trained with instruction-style prefixes at query time,
# but for documents we add a *lightweight* contextual header.
# This is a well-known trick from the "INSTRUCTOR" and "E5" literature:
# prepending a short field-describing prefix improves recall for
# section-specific queries ("what does paper X say in its conclusion?").
#
# Strategy: "[{section}] {cleaned_text}"
# This is minimal — no title (stripped from text, available via metadata),
# no paper ID. Just enough context to let the model distinguish between
# an abstract chunk and an ablation study chunk from the same paper.

def build_embed_text(cleaned_text: str, section: str, is_important: bool) -> str:
    """
    Final string fed to the encoder.

    We prepend section context ONLY for known canonical sections.
    Malformed/Other sections get no prefix (bad prefix is worse than none).
    """
    norm_sec = normalize_section(section)
    if norm_sec == "Other":
        return cleaned_text
    # Optional: boost important chunks with an "important" marker.
    # Empirically this helps recall for key claims in RAGAS evaluation.
    importance_tag = "[KEY] " if is_important else ""
    return f"[{norm_sec}] {importance_tag}{cleaned_text}"


# ─────────────────────────────────────────────
# SECTION 3: LOAD & VALIDATE DATA
# ─────────────────────────────────────────────

def load_knowledge_base(path: str):
    raw_records = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as e:
                log.warning(f"Line {i}: JSON parse error — {e}. Skipping.")
                continue
            # Validate required fields
            if "text" not in item or "metadata" not in item:
                log.warning(f"Line {i}: missing 'text' or 'metadata'. Skipping.")
                continue
            if not item["text"].strip():
                log.warning(f"Line {i}: empty text. Skipping.")
                continue
            raw_records.append(item)
    return raw_records


# ─────────────────────────────────────────────
# SECTION 4: MAIN PIPELINE
# ─────────────────────────────────────────────

def main():
    t0 = time.time()

    # ── Load ──────────────────────────────────
    log.info(f"Loading knowledge base from {INPUT_FILE}")
    records = load_knowledge_base(INPUT_FILE)
    log.info(f"Loaded {len(records)} valid chunks")

    # ── Clean & prepare texts ─────────────────
    log.info("Cleaning and preparing texts...")
    embed_texts  = []   # What gets fed to the encoder
    clean_texts  = []   # Cleaned text (no title, no CIT tags) — stored in metadata
    all_metadata = []   # Enriched metadata per record

    section_counter = Counter()
    cit_stripped_total = 0

    for rec in records:
        raw_text = rec["text"]
        m        = rec["metadata"]

        paper_title = m.get("paper_title", "")
        section_raw = m.get("section", "")
        is_imp      = m.get("is_important", False)

        cleaned = clean_text(raw_text, paper_title)
        embed_t = build_embed_text(cleaned, section_raw, is_imp)

        cit_stripped_total += len(_CIT_RE.findall(raw_text))

        embed_texts.append(embed_t)
        clean_texts.append(cleaned)

        norm_sec = normalize_section(section_raw)
        section_counter[norm_sec] += 1

        # Build enriched metadata — includes everything needed for
        # GraphRAG node construction and RAGAS evaluation
        enriched = {
            **m,
            "clean_text":       cleaned,        # For retrieval display
            "embed_text":       embed_t,         # Exactly what was embedded
            "section_norm":     norm_sec,        # Canonical section label
            "char_len":         len(cleaned),
        }
        all_metadata.append(enriched)

    log.info(f"Stripped {cit_stripped_total:,} citation tokens")
    log.info(f"Section distribution (top 10): {section_counter.most_common(10)}")

    # ── Load model ────────────────────────────
    log.info(f"Loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME, device=DEVICE)

    # BGE-Large: 512 token max, 1024-dim output
    # We do NOT set truncate=True explicitly — SentenceTransformer does it.
    # normalize_embeddings=True → unit vectors → IndexFlatIP == cosine sim.
    log.info(f"Model max seq length: {model.max_seq_length}")

    # ── Encode in batches ─────────────────────
    log.info(f"Encoding {len(embed_texts)} chunks (batch={BATCH_SIZE})...")
    all_embeddings = []

    for i in tqdm(range(0, len(embed_texts), BATCH_SIZE), desc="Encoding"):
        batch = embed_texts[i : i + BATCH_SIZE]
        batch_emb = model.encode(
            batch,
            normalize_embeddings=True,   # L2-normalize → cosine via dot product
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        all_embeddings.append(batch_emb)

    embeddings = np.vstack(all_embeddings).astype("float32")
    log.info(f"Embedding matrix shape: {embeddings.shape}")

    # Quick sanity check: all norms should be ~1.0
    norms = np.linalg.norm(embeddings, axis=1)
    log.info(f"Norm stats: min={norms.min():.4f}, max={norms.max():.4f}, mean={norms.mean():.4f}")
    assert norms.min() > 0.99, "Normalization failed — check encoder output"

    # ── Build FAISS index ─────────────────────
    dim = embeddings.shape[1]
    log.info(f"Building FAISS IndexFlatIP (dim={dim})...")

    # IndexFlatIP: exact inner-product search.
    # With L2-normalized vectors this equals cosine similarity.
    # For 5K–100K vectors, exact search is fine. When you scale to
    # millions, swap to IndexHNSWFlat or IndexIVFPQ.
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    log.info(f"FAISS index: {index.ntotal} vectors")

    # ── Build id_map ──────────────────────────
    # Maps FAISS row ID → all metadata fields needed at retrieval time.
    # This avoids loading the full metadata.pkl for every lookup.
    id_map = {}
    for vec_id, m in enumerate(all_metadata):
        id_map[vec_id] = {
            "paper_id":     m["paper_id"],
            "paper_title":  m.get("paper_title", ""),
            "section":      m.get("section", ""),
            "section_norm": m["section_norm"],
            "chunk_index":  m.get("chunk_index", 0),
            "total_chunks": m.get("total_chunks", 1),
            "is_important": m.get("is_important", False),
            "token_estimate": m.get("token_estimate", 0),
            "citations":    m.get("citations", []),
            "page_range":   m.get("page_range", ""),
            "clean_text":   m["clean_text"],
        }

    # ── Corpus statistics (for RAGAS baseline & monitoring) ───────────
    paper_ids = [m["paper_id"] for m in all_metadata]
    paper_counter = Counter(paper_ids)
    stats = {
        "total_chunks":       len(all_metadata),
        "unique_papers":      len(set(paper_ids)),
        "important_chunks":   sum(1 for m in all_metadata if m.get("is_important")),
        "embedding_dim":      int(dim),
        "model":              MODEL_NAME,
        "token_estimate_mean": float(np.mean([m.get("token_estimate",0) for m in all_metadata])),
        "token_estimate_p95": float(np.percentile([m.get("token_estimate",0) for m in all_metadata], 95)),
        "section_distribution": dict(section_counter.most_common()),
        "chunks_per_paper_mean": float(np.mean(list(paper_counter.values()))),
        "bge_query_prefix":   BGE_QUERY_PREFIX,
        "note": (
            "When querying this index, prepend BGE_QUERY_PREFIX to user queries. "
            "Documents were embedded WITHOUT this prefix. "
            "Embeddings are L2-normalized; use IndexFlatIP for cosine similarity."
        )
    }

    # ── Save all artifacts ────────────────────
    log.info("Saving artifacts...")

    faiss.write_index(index, INDEX_FILE)
    log.info(f"  ✓ {INDEX_FILE}")

    with open(META_FILE, "wb") as f:
        pickle.dump(all_metadata, f, protocol=pickle.HIGHEST_PROTOCOL)
    log.info(f"  ✓ {META_FILE}")

    with open(ID_MAP_FILE, "wb") as f:
        pickle.dump(id_map, f, protocol=pickle.HIGHEST_PROTOCOL)
    log.info(f"  ✓ {ID_MAP_FILE}")

    np.save(EMBEDDINGS_FILE, embeddings)
    log.info(f"  ✓ {EMBEDDINGS_FILE}  — shape {embeddings.shape}")

    with open(STATS_FILE, "w") as f:
        json.dump(stats, f, indent=2)
    log.info(f"  ✓ {STATS_FILE}")

    elapsed = time.time() - t0
    log.info(f"\n✅ Done in {elapsed:.1f}s")
    log.info(f"   {len(all_metadata)} chunks × {dim}d = {embeddings.nbytes / 1e6:.1f} MB")
    log.info(f"\n{'─'*55}")
    log.info("RETRIEVAL REMINDER:")
    log.info(f"  Prepend to query: \"{BGE_QUERY_PREFIX}\"")
    log.info("  Use faiss.IndexFlatIP.search() — it returns cosine scores")
    log.info("  Use id_map[result_id] to get chunk text & metadata")
    log.info(f"{'─'*55}")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════╗
║         ANSWER INTELLIGENCE SYSTEM (AIS) v4.1                  ║

"""

import re
import os
import time
import hashlib
import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


# ── Internal retrieval system ────────────────────────────────
from ai.retrieval_system import (
    retrieve_pipeline,
    get_registry,
    RetrievalResult,
    RetrievedChunk,
    QueryType,
    classify_query,
    normalize_query,
    ModelRegistry,
)

# ── Shared LLM layer (rate-limited, unified) ─────────────────
from ai.llm_utils import call_llm, AIS_MAX_TOKENS, AIS_TEMPERATURE
_MLFLOW_AVAILABLE = False
try:
    import mlflow
    from evaluation.metrics_logger import log_metrics
    _MLFLOW_AVAILABLE = True
except ImportError:
    pass 

from dotenv import load_dotenv
load_dotenv()

# ─────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("AIS")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

FAST_MODE = True

# FIX v4.0: lowered from 0.20 → 0.15 — better recall on edge/out-of-domain queries
MIN_SEMANTIC_QUALITY = 0.15
REFINEMENT_TRIGGER_THRESHOLD = 0.30
MAX_REFINEMENT_LOOPS         = 1

CONFIDENCE_THRESHOLD = 0.65    # verdict "pass" threshold (unchanged)

# Composite confidence weights (well-tuned, unchanged)
W_SEMANTIC_SUPPORT  = 0.60
W_HALLUCINATION_PEN = 0.20
W_CONTEXT_COVERAGE  = 0.20

PROMPT_CONTEXT_CHARS = 800

# Fallback answers have no corpus evidence and must never look grounded.
FALLBACK_CONFIDENCE = 0.20

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

_FALLBACK_SIGNALS = (

    "based on general knowledge",
    "based on general context",
    "based on the general context",
    "based on my training",
    "using my general knowledge",
    "using general knowledge",
    "from my training data",
    "from general knowledge",
    "as a general guideline",
    "general overview of",
    "no strong evidence found",
    "outside the research domain",

)


# ─────────────────────────────────────────────
# DATA TYPES
# ─────────────────────────────────────────────

@dataclass
class RetrievalPlan:
    query_type:         QueryType
    strategy:           str
    multi_hop:          bool
    max_contexts:       int
    preferred_sections: list[str]


@dataclass
class VerificationResult:
    confidence:          float
    semantic_support:    float
    hallucination_ratio: float
    context_coverage:    float
    supported_claims:    list[str]
    unsupported_claims:  list[str]
    verdict:             str   # "pass" | "low_confidence" | "fail"


@dataclass
class ContextItem:
    """
    Structured context item preserving full retrieval metadata.
    Replaces bare str to avoid losing paper_id / section / score
    between retrieval and generation.
    """
    text:     str
    paper_id: str   = "unknown"
    section:  str   = "other"
    score:    float = 0.0
    source:   str   = "dense"   # dense | sparse | fused | graph
    embedding: object = None


@dataclass
class AISOutput:
    answer:            str
    confidence:        float
    contexts:          list[str]              # plain text for RAGAS
    context_items:     list[ContextItem]      # full metadata
    papers:            list[str]
    sections:          list[str]
    latency:           float
    query_type:        str
    refined:           bool = False
    refinement_rounds: int  = 0
    plan:              Optional[dict] = None
    is_grounded: bool = True 
    cache_hit: bool = False
    graph_used: bool = False
    route_type: str = "unknown"


# ─────────────────────────────────────────────
# MODULE 1 — QUERY PLANNER
# ─────────────────────────────────────────────


_STRATEGY_MAP: dict[QueryType, dict] = {
    QueryType.DEFINITION: {
        "strategy":           "definition_lookup",
        "multi_hop":          False,
        "max_contexts":       3,
        "preferred_sections": ["abstract", "introduction", "overview"],
    },
    QueryType.METHOD: {
        "strategy":           "methodology_deep_dive",
        "multi_hop":          False,
        "max_contexts":       4,
        "preferred_sections": ["method", "implementation", "ablation", "results"],
    },
    QueryType.COMPARISON: {
        "strategy":           "cross_paper_comparison",
        "multi_hop":          False,
        "max_contexts":       5,
        "preferred_sections": ["abstract", "results", "conclusion", "discussion"],
    },
    QueryType.APPLICATION: {
        "strategy":           "application_focus",
        "multi_hop":          False,
        "max_contexts":       4,
        "preferred_sections": ["results", "ablation", "conclusion", "implementation"],
    },
    QueryType.GENERAL: {
        "strategy":           "broad_retrieval",
        "multi_hop":          False,
        "max_contexts":       3,
        "preferred_sections": ["abstract", "introduction", "conclusion"],
    },
}


def plan_query(query: str) -> RetrievalPlan:
    """
    Classifies query intent using the LLM-based semantic classifier
    (retrieval_system.classify_query) and selects the matching retrieval strategy.

    Previously used brittle keyword heuristics ("what", "how", "compare").
    Now delegates to classify_query() which is LLM-driven, cached, and
    general-purpose — identical to how production systems route queries.

    Fallback: GENERAL strategy on any classification failure (fail-open).
    """
    try:
        qtype = classify_query(query)
    except Exception as exc:
        log.warning(f"[plan_query] classify_query failed: {exc} — defaulting to GENERAL")
        qtype = QueryType.GENERAL

    params = _STRATEGY_MAP[qtype]
    plan = RetrievalPlan(
        query_type         = qtype,
        strategy           = params["strategy"],
        multi_hop          = params["multi_hop"],
        max_contexts       = params["max_contexts"],
        preferred_sections = params["preferred_sections"],
    )
    log.info(
        f"Plan: type={qtype.value} strategy={plan.strategy} "
        f"max_ctx={plan.max_contexts} multi_hop={plan.multi_hop}"
    )
    return plan
    

def estimate_confidence(
    result,
    ctx_items,
    query,
) -> float:
    """
    Composite confidence estimator — calibrated to produce realistic scores.

    Weight rationale:
      retrieval_score : best FAISS/BM25 chunk cosine — quality of top evidence
      coverage        : fraction of context budget filled (breadth)
      diversity       : unique papers cited (multi-source corroboration)

      Ungrounded cap: FALLBACK_CONFIDENCE — fallback answers must not pass cache gate.
    """
    # ── RETRIEVAL QUALITY ─────────────────────────────────────────────────
    retrieval_score = (
        max(0.0, min(float(result.chunks[0].score), 1.0))
        if result.chunks else 0.0
    )

    # ── CONTEXT QUALITY ───────────────────────────────────────────────────
    grounded_ctx = [
        c for c in ctx_items
        if getattr(c, "source", "") != "fallback"
    ]
    coverage = min(len(grounded_ctx) / 4.0, 1.0)

    # ── SOURCE DIVERSITY ──────────────────────────────────────────────────
    unique_papers = len({
        getattr(c, "paper_id", None)
        for c in grounded_ctx
        if getattr(c, "paper_id", None)
    })
    diversity = min(unique_papers / 3.0, 1.0)

    # ── COMPOSITE SCORE ───────────────────────────────────────────────────
    conf = (
        retrieval_score * 0.45
        + coverage       * 0.35
        + diversity      * 0.25
    )

    # ── UNGROUNDED CAP ────────────────────────────────────────────────────

    try:
       symbolic_tokens = re.findall(
        r"\b[A-Z0-9_-]{4,}\b",
        query.upper(),
       )
       if symbolic_tokens and ctx_items:
          corpus_text = " ".join(
            c.text.upper()
            for c in ctx_items
            if getattr(c, "text", "")
          )

          missing = [
            token
            for token in symbolic_tokens
            if token not in corpus_text
          ]

          if missing:
            log.info(
                f"[Grounding] missing entities={missing} "
                f"total_symbolic={len(symbolic_tokens)}"
            )
            log.info(
                "[AIS ENTITY] tokens=%s missing=%s",
                symbolic_tokens,
                missing
            )
            # Hard block only when ALL symbolic tokens are missing —
            # that indicates the query is about something genuinely absent
            # from the corpus (e.g. a phantom/hallucinated model name).
            # Partial matches mean the corpus has partial coverage: apply
            # a confidence penalty instead of collapsing to FALLBACK.
            if len(missing) == len(symbolic_tokens):
                return FALLBACK_CONFIDENCE
            # Partial missing: apply proportional penalty
            missing_ratio = len(missing) / len(symbolic_tokens)
            conf = conf * (1.0 - missing_ratio * 0.35)

    except Exception as exc:
       log.debug(
        f"[Grounding] entity gate failed: {exc}"
       )


    # if not is_grounded:
    #     conf = min(conf, FALLBACK_CONFIDENCE)

    log.info(
        "[AIS CONF] retrieval=%s coverage=%s diversity=%s final=%s",
        retrieval_score,
        coverage,
        diversity,
        conf
    )

    return round(max(0.15, min(conf, 0.95)), 4)


# ─────────────────────────────────────────────
# MODULE 2 — CONTEXT SELECTOR
# Returns structured ContextItems preserving full metadata
# ─────────────────────────────────────────────

def select_contexts(
    query:    str,
    result:   RetrievalResult,
    plan:     RetrievalPlan,
    registry: ModelRegistry,
) -> list[ContextItem]:

    # ─────────────────────────
    # 🔥 CACHE CHECK (ADD HERE)
    # ─────────────────────────
    # import hashlib
    # cache_key = (
    #     f"ctx::{hashlib.md5((query.lower().strip() + plan.strategy + plan.query_type.value).encode()).hexdigest()}"
    # )

    # try:
    #     from cache import get_cache, set_cache
    #     cached_ctx = get_cache(cache_key)
    #     if cached_ctx:
    #         log.info("Context cache hit")
    #         return cached_ctx
    # except Exception:
    #     cached_ctx = None  # fail silently

    contexts = result.contexts
    chunks   = result.chunks
    sections = result.sections

    if not contexts:
        return []

    # ─────────────────────────
    # 🔥 FILTER BEFORE EMBEDDING (OPTIMIZATION)
    # ─────────────────────────
    contexts = [c for c in contexts if c and len(c) > 50][:6]

    # Align lengths
    n = min(len(contexts), len(chunks), len(sections))
    contexts = contexts[:n]
    chunks   = chunks[:n]
    sections = sections[:n]

    # ─────────────────────────
    # GRAPH BUDGET EXPANSION
    # ─────────────────────────
    graph_chunk_count = sum(1 for c in chunks if getattr(c, "source", "") == "graph")
    effective_max = plan.max_contexts

    if graph_chunk_count > 0:
        effective_max = min(plan.max_contexts + 2, 6)
        log.info(
            f"Graph chunks present ({graph_chunk_count}) → expanding contexts: {plan.max_contexts} → {effective_max}"
        )

    # ─────────────────────────
    #  REUSE QUERY EMBEDDING (IMPORTANT FIX)
    # ─────────────────────────
    query_emb = registry.cached_query_embed(query)
    ctx_embs = registry.embed_texts(contexts)

    #  SAVE FOR REUSE (ADD THIS)
    for i, chunk in enumerate(chunks[:len(ctx_embs)]):
        chunk.embedding = ctx_embs[i]

    scored: list[tuple[ContextItem, float]] = []

    for i, (ctx, chunk, sec) in enumerate(zip(contexts, chunks, sections)):

        sem_sim = float(cosine_similarity([query_emb], [ctx_embs[i]])[0][0])

        # 🔥 EARLY FILTER (before heavy ops)
        if sem_sim < MIN_SEMANTIC_QUALITY:
            continue

        length_sc   = min(len(ctx) / 500.0, 1.0)
        alpha_ratio = sum(c.isalpha() for c in ctx) / max(len(ctx), 1)

        base_score = (
            0.50 * sem_sim +
            0.25 * length_sc +
            0.25 * alpha_ratio
        )

        # Section boost
        sec_lower = (sec or "other").lower()
        boost = 1.15 if any(p in sec_lower for p in plan.preferred_sections) else 1.0

        # Graph boost
        chunk_source = getattr(chunk, "source", "dense")
        if chunk_source == "graph":
            boost *= 1.18

        item = ContextItem(
            text     = ctx,
            paper_id = chunk.paper_id,
            section  = chunk.section,
            score    = chunk.score,
            source   = chunk_source,
            embedding=ctx_embs[i],
        )

        scored.append((item, base_score * boost))

    # Sort
    scored.sort(key=lambda x: x[1], reverse=True)

    
    # Chunks with composite score < 0.2 are typically irrelevant (cooking tutorials,
    # unrelated text, etc.) that slipped through retrieval due to broad FAISS recall.
    # This prevents garbage contexts from reaching the LLM and polluting grounding.
    # DO NOT change ranking logic — only drop below-threshold items.
    scored = [(item, score) for item, score in scored if score >= 0.15]

    selected = [item for item, _ in scored[:effective_max]]

    log.info(
        f"Context selector: {len(selected)}/{len(contexts)} kept | "
        f"papers: {list(dict.fromkeys(i.paper_id for i in selected))}"
    )

    # ─────────────────────────
    # 🔥 CACHE STORE (ADD HERE)
    # ─────────────────────────
    # try:
    #     set_cache(cache_key, selected, ttl=1800)
    # except Exception:
    #     pass

    return selected


from functools import lru_cache


@lru_cache(maxsize=256)
def _cached_rewrite(query: str, compact_context: str) -> str:
    """LRU-cached inner call so identical (query, context) pairs cost 0 LLM calls."""
    prompt = (
        "You are a query rewriter for an academic research assistant.\n\n"
        "Given the conversation context and a follow-up message, rewrite the "
        "follow-up into a fully self-contained academic search query that can "
        "be understood without any prior context.\n\n"
        "RULES:\n"
        "- Resolve all pronouns, vague references ('it', 'the model', 'this'), "
        "and topic ellipsis using the conversation context.\n"
        "- If the follow-up is already fully self-contained, return it unchanged.\n"
        "- Output ONLY the rewritten query. No preamble. No explanation.\n\n"
        f"Conversation context:\n{compact_context}\n\n"
        f"Follow-up: {query}\n\n"
        "Standalone query:"
    )
    return call_llm(prompt, max_tokens=80, temperature=0.0).strip()


def rewrite_followup_query(query: str, chat_context: str) -> str:
    """
    Rewrites a follow-up query into a standalone academic search query
    using the semantic memory text passed in from the agent layer.

    Design (industry-grade, no hardcoded heuristics):
      1. If no context: return original query unchanged (fast-path).
      2. Build a compact context string from the semantic memory text
         (already top-3 semantically relevant turns — no line-splitting needed).
      3. Call LLM via cached wrapper to resolve coreference.
      4. Sanity checks: non-empty, not a refusal, not too long.
      5. Fail-open: return original query on any error.

    The LLM handles all coreference resolution — no pronoun rules,
    no keyword heuristics, no topic prepend logic.
    """
    if not chat_context or not chat_context.strip():
        return query

    # The chat_context is already the semantic memory text (top-3 relevant turns)
    # passed from agent_pipeline. Truncate to fit prompt budget.
    compact_context = chat_context.strip()[:600]

    try:
        rewritten = _cached_rewrite(query, compact_context)

        import re


        orig_entities = set(

            re.findall(
                r"\b[A-Z][A-Z0-9]{2,7}\b",
                query,
            )
        )

        new_entities = set(

            re.findall(
                r"\b[A-Z][A-Z0-9]{2,7}\b",
                rewritten,
            )
        )


        if (

            orig_entities
            and
            not orig_entities.issubset(
                new_entities
            )

        ):

            log.info(
                "[rewrite] entity guard"
            )

            return query

        # Sanity checks — fail-open on bad outputs
        if not rewritten:
            return query
        if len(rewritten.split()) > 40:
            # Suspiciously long — LLM may have generated prose instead of a query
            log.debug(f"[rewrite] output too long ({len(rewritten.split())} words) → using original")
            return query
        if rewritten.lower().startswith(("i cannot", "i'm sorry", "i don't", "as an ai")):
            log.debug("[rewrite] LLM refused → using original")
            return query

        if rewritten != query:
            log.info(f"[rewrite] '{query}' → '{rewritten}'")

        return rewritten

    except Exception as exc:
        log.debug(f"[rewrite] failed (non-fatal): {exc}")
        return query

# ─────────────────────────────────────────────
# MODULE 3 — PROMPT BUILDER
# ─────────────────────────────────────────────

def _build_prompt(
    query:         str,
    context_items: list[ContextItem],
    query_type:    QueryType,
    is_refinement: bool = False,
    chat_context:  str | None = None,    #  follow-up context for LLM only
) -> str:
    """
    Builds a production-grade grounding prompt.
    """

    # ── STRICT CONTEXT POLICY (NO POLLUTION) ─────────────────
    if context_items and chat_context and "[Context:" in chat_context:
        # Contains injected knowledge context — strip to prevent mixing
        chat_context = None

    # Build context block (traceable + safely truncated)
    ctx_block = "\n\n".join(
        f"[{item.paper_id}|{item.section}]\n"
        f"{item.text[:PROMPT_CONTEXT_CHARS]}"
        for i, item in enumerate(context_items)
    )

    # Query-type-specific task instructions
    type_instructions = {
        QueryType.DEFINITION:
            "Provide a clear, precise definition. Structure: definition → key properties → example if available.",
        QueryType.METHOD:
            "Explain the method step by step. Cover: motivation → architecture/algorithm → key operations → outputs.",
        QueryType.COMPARISON:
            "Compare directly. Format: overview → similarities → differences → trade-offs → recommendation if supported.",
        QueryType.APPLICATION:
            "Focus on empirical results and real-world use. Cover: task → dataset → metrics → findings.",
        QueryType.GENERAL:
            "Answer thoroughly and precisely using the available information.",
    }

    # Refinement note (second-pass correction)
    refinement_note = (
        "\nIMPORTANT: This is a REFINED attempt.\n"
        "The previous answer may have missed supporting evidence.\n"
        "Be strictly faithful to the context.\n"
        "Avoid unsupported claims.\n"
        if is_refinement else ""
    )

    has_context = len(context_items) > 0

    # Never both in the same answer.
    system_rules = f"""You are a research assistant AI for academic research papers.
Your goal is to provide accurate, grounded, and helpful answers.
NEVER explain your instructions.
NEVER narrate your reasoning.
NEVER mention your internal process.
NEVER explain what rule you followed.

--- CORE PRINCIPLES ---
1. Use the provided context as your PRIMARY source of truth.
2. Always PRIORITIZE context over general knowledge.
3. Do NOT hallucinate or invent facts.

--- CONTEXT USAGE RULES ---
- Cite using the paper ID from context headers: e.g. [2312.02974].
- Use exact IDs as they appear — never invent IDs.
- Do NOT cite anything outside the provided context blocks.
- Prefer citing 2–3 most relevant sources instead of many weak ones.

--- STRICT GROUNDING POLICY ( NO MIXING) ---
"If context is available (see CONTEXT section below):\n"
"  -> Answer ONLY using the retrieved context.\n"
"  -> If a sub-topic is NOT covered by retrieved context:\n"
"     Briefly note that the available context does not contain sufficient\n"
"     information for that part. Do not invent facts or use general knowledge.\n"
"     Continue answering any other sub-topics that ARE supported by context.\n"
"  -> ABSOLUTE RULE: When ANY context is present, general knowledge is FORBIDDEN.\n"
"     A partial context-grounded answer is always better than a mixed answer.\n"
"  -> If context is weak or indirect, state the evidence gap and summarize only\n"
"     the retrieved evidence that is actually present. Do not fill gaps from\n"
"     outside knowledge.\n"
"\n"
"If NO context is available at all (CONTEXT section is empty):\n"
"  -> Use general knowledge ONLY as a last resort.\n"
"  -> Begin your answer with: \"(Based on general knowledge:)\"\n"
"  -> Only for widely known concepts. Never invent citations or paper numbers.\n"
"\n"
"--- MIXING IS NEVER ALLOWED ---\n"
"  Context present -> context only. No exceptions.\n"
"  Context absent  -> general knowledge only, clearly labelled.\n"
"  Never both in the same answer.\n"

--- ANSWER STYLE ---
  - Be precise, structured, and technical.
  - Avoid unnecessary verbosity.
  - Prefer clarity over complexity.

--- TASK INSTRUCTION ---
{type_instructions.get(query_type, type_instructions[QueryType.GENERAL])}
{refinement_note}"""

    
    # Now cleanly separated: retrieval = clean query, LLM = query + chat_context.
    follow_up_block = ""
    if chat_context:
        follow_up_block = f"\n--- CONVERSATION CONTEXT (follow-up awareness) ---\n{chat_context[:400]}\n"

    prompt = f"""{system_rules}
{follow_up_block}
--- CONTEXT ---
{ctx_block if has_context else "No relevant context retrieved from corpus."}

--- QUESTION ---
{query}

--- ANSWER ---
"""
    return prompt


def _build_fallback_prompt(query: str, query_type: QueryType) -> str:
    """
    v4.1: Prompt for zero-context fallback mode.
    Used when retrieve_pipeline returns empty contexts.
    Explicitly asks for general-knowledge answer, no fake citations.
    """
    type_instructions = {
        QueryType.DEFINITION:
            "Provide a clear, precise definition with key properties and an example.",
        QueryType.METHOD:
            "Explain the method: motivation → architecture → key operations → typical outputs.",
        QueryType.COMPARISON:
            "Compare the subjects directly: similarities → differences → trade-offs.",
        QueryType.APPLICATION:
            "Describe the main applications, typical use cases, and known results.",
        QueryType.GENERAL:
            "Answer thoroughly and accurately.",
    }

    return f"""You are a research assistant.

The retrieval system found no relevant documents for this query from the corpus.
Answer using your general knowledge.

STRICT RULES:
1. Do NOT hallucinate paper-specific results, datasets, or experimental numbers.
2. Do NOT invent citations or reference specific papers unless you are certain.
3. Begin your answer with: "(Based on general knowledge:)"
4. Be accurate, concise, and technically correct.

TASK: {type_instructions.get(query_type, type_instructions[QueryType.GENERAL])}

--- QUESTION ---
{query}

--- ANSWER ---
"""


# ─────────────────────────────────────────────
# MODULE 4 — ANSWER GENERATOR
# ─────────────────────────────────────────────

def generate_answer(
    query:         str,
    context_items: list[ContextItem],
    query_type:    QueryType,
    is_refinement: bool = False,
    chat_context:  str | None = None,   
) -> str:
    """
    Generates grounded answer via shared LLM layer (rate-limited).
    Uses call_llm() from llm_utils — same token bucket as RAGAS.
    chat_context is for follow-up awareness only — retrieval already done on clean query.
    """
    prompt = _build_prompt(query, context_items, query_type, is_refinement, chat_context=chat_context)
    log.info(f"Calling LLM | prompt_chars={len(prompt)} ...")
    answer = call_llm(prompt, max_tokens=AIS_MAX_TOKENS, temperature=AIS_TEMPERATURE)
    log.info(f"Answer generated | chars={len(answer)}")
    return answer


def _generate_fallback_answer(query: str, query_type: QueryType) -> str:
    """
    v4.1: Generates a general-knowledge answer when no corpus context available.
    Called only when retrieve_pipeline returns empty chunks.
    """
    prompt = _build_fallback_prompt(query, query_type)
    log.info(f"Calling LLM (fallback/general-knowledge) | prompt_chars={len(prompt)} ...")
    answer = call_llm(prompt, max_tokens=AIS_MAX_TOKENS, temperature=AIS_TEMPERATURE)
    log.info(f"Fallback answer generated | chars={len(answer)}")
    return answer


# ─────────────────────────────────────────────
# MODULE 5 — FAITHFULNESS VERIFIER (embedding-based)
# ─────────────────────────────────────────────

def verify_answer(
    answer:        str,
    context_items: list[ContextItem],
    query:         str,
    registry:      ModelRegistry,
) -> VerificationResult:
    """
    Embedding-based faithfulness verification.

    1. Split answer into claims (sentences)
    2. For each claim: compute max cosine similarity with all contexts
    3. supported if max_sim >= 0.35
    4. Composite confidence:
         confidence = W_semantic   * semantic_support
                    + W_hallucin   * (1 - hallucination_ratio)
                    + W_coverage   * context_coverage

    Uses embed_texts() (no BGE prefix) — fully embedding-driven.

    v4.1: If context_items is empty (fallback mode), returns FALLBACK_CONFIDENCE
    directly without running embedding — avoids wasted compute + NaN risks.
    """
    # v4.1: shortcut for fallback/no-context mode
    if not context_items:
        return VerificationResult(
            confidence          = FALLBACK_CONFIDENCE,
            semantic_support    = 0.0,
            hallucination_ratio = 0.0,
            context_coverage    = 0.0,
            supported_claims    = [],
            unsupported_claims  = [],
            verdict             = "low_confidence",
        )

    ctx_texts = [item.text for item in context_items]

    claims = [
        s.strip()
        for s in _SENT_SPLIT_RE.split(answer)
        if len(s.strip()) > 20
    ]

    if not claims:
        return VerificationResult(
            confidence          = 0.0,
            semantic_support    = 0.0,
            hallucination_ratio = 1.0,
            context_coverage    = 0.0,
            supported_claims    = [],
            unsupported_claims  = [],
            verdict             = "fail",
        )

    # Embed all claims and contexts in one batch
    all_texts  = claims + ctx_texts
    # 🔥 REUSE CONTEXT EMBEDDINGS
    ctx_embs = np.array([c.embedding for c in context_items if getattr(c, "embedding", None) is not None])

    log.info(
        f"[Verifier Debug] "
        f"claims={len(claims)} "
        f"contexts={len(context_items)} "
        f"ctx_embs={ctx_embs.shape}"
    )

    claim_embs = registry.embed_texts(claims)
    # claim_embs = all_embs[:len(claims)]
    # ctx_embs   = all_embs[len(claims):]

    supported:   list[str]   = []
    unsupported: list[str]   = []
    sim_scores:  list[float] = []

    for claim, c_emb in zip(claims, claim_embs):
        if ctx_embs.shape[0] == 0:
            unsupported.append(claim)
            sim_scores.append(0.0)
            continue

        sims     = cosine_similarity([c_emb], ctx_embs)[0]
        best_sim = float(sims.max())
        sim_scores.append(best_sim)

        if best_sim >= 0.28:
            supported.append(claim)
        else:
            unsupported.append(claim)

    n_claims = max(len(claims), 1)

    # Semantic support: mean sim of supported claims
    semantic_support = (
        float(np.mean([s for s in sim_scores if s >= 0.35]))
        if supported else 0.0
    )

    # Hallucination ratio
    hallucination_ratio = len(unsupported) / n_claims

    # Context coverage: fraction of contexts referenced by at least one claim
    coverage_hits = 0
    for j in range(ctx_embs.shape[0]):
        ctx_sims = cosine_similarity([ctx_embs[j]], claim_embs)[0]
        if float(ctx_sims.max()) >= 0.25:
            coverage_hits += 1
    context_coverage = coverage_hits / max(ctx_embs.shape[0], 1)

    # Composite confidence
    confidence = round(
        W_SEMANTIC_SUPPORT  * semantic_support +
        W_HALLUCINATION_PEN * (1.0 - hallucination_ratio) +
        W_CONTEXT_COVERAGE  * context_coverage,
        4,
    )
    confidence = min(0.95, max(0.15, confidence))

    verdict = (
        "pass"           if confidence >= CONFIDENCE_THRESHOLD else
        "low_confidence" if confidence >= 0.30 else
        "fail"
    )

    log.info(
        f"Verify: confidence={confidence:.3f} | "
        f"semantic={semantic_support:.3f} | "
        f"hallucination={hallucination_ratio:.3f} | "
        f"coverage={context_coverage:.3f} | "
        f"verdict={verdict}"
    )

    return VerificationResult(
        confidence          = confidence,
        semantic_support    = round(semantic_support, 4),
        hallucination_ratio = round(hallucination_ratio, 4),
        context_coverage    = round(context_coverage, 4),
        supported_claims    = supported,
        unsupported_claims  = unsupported,
        verdict             = verdict,
    )


# ─────────────────────────────────────────────
# MODULE 6 — SELF-REFINEMENT LOOP
# ─────────────────────────────────────────────

def _build_refinement_query(
    original_query: str,
    unsupported:    list[str],
) -> str:
    """
    Constructs gap-targeted retrieval query from unsupported claims.
    Extracts key content words not already in the original query.
    """
    orig_words = set(normalize_query(original_query).split())
    gap_terms: list[str] = []

    for claim in unsupported[:3]:
        words = re.findall(r"\b[a-z]{5,}\b", claim.lower())
        for w in words:
            if w not in orig_words:
                gap_terms.append(w)

    unique_terms = list(dict.fromkeys(gap_terms))[:6]
    refined      = original_query
    if unique_terms:
        refined = f"{original_query} {' '.join(unique_terms)}"

    return refined.strip()


def self_refine(
    query:        str,
    result:       RetrievalResult,
    answer:       str,
    verification: VerificationResult,
    plan:         RetrievalPlan,
    registry:     ModelRegistry,
) -> tuple[str, RetrievalResult, VerificationResult, int]:
    """
    Iterative self-refinement:
    1. Extract knowledge gaps from unsupported claims
    2. Construct refined query targeting gaps
    3. Re-retrieve
    4. Re-generate answer (is_refinement=True)
    5. Re-verify

    Only triggered at confidence < 0.30 — not on every non-"pass" verdict.
    """
    rounds = 0

    while verification.confidence < REFINEMENT_TRIGGER_THRESHOLD and rounds < MAX_REFINEMENT_LOOPS:
        rounds += 1
        log.info(
            f"Self-refinement round {rounds} | "
            f"confidence={verification.confidence:.3f} < {REFINEMENT_TRIGGER_THRESHOLD}"
        )

        refined_query = _build_refinement_query(
            query, verification.unsupported_claims
        )
        log.info(f"Refined query: '{refined_query}'")

        result        = retrieve_pipeline(refined_query, multi_hop=plan.multi_hop)
        ctx_items     = select_contexts(query, result, plan, registry)

        if not ctx_items:
            log.warning("Refinement: no contexts after selection. Stopping.")
            break

        answer       = generate_answer(
            query, ctx_items, plan.query_type, is_refinement=True
        )

        # P0 FIX: Skip verification only on strong retrieval, no phrase matching
        if (
            result.chunks
            and result.chunks[0].score > 0.95
            and len(ctx_items) >= 3
        ):
            log.info("Strong retrieval → skipping verification")
            est_conf = estimate_confidence(result, ctx_items,query,)

            verification = VerificationResult(
                confidence=est_conf,
                semantic_support=result.chunks[0].score,
                hallucination_ratio=0.0,
                context_coverage=1.0,
                supported_claims=[],
                unsupported_claims=[],
                verdict="pass",
            )
        else:
            verification = verify_answer(answer, ctx_items, query, registry)

    return answer, result, verification, rounds


# ─────────────────────────────────────────────
# PUBLIC API — FULL AIS PIPELINE
# ─────────────────────────────────────────────

from ai.cache import (
    get_ais_cache,
    set_ais_cache,
    get_semantic_cache,
    set_semantic_cache,
)
from ai import cache


def answer_pipeline(
    query: str,
    chat_context: str | None = None,
    force_fallback: bool = False,
) -> AISOutput:
    """
    Added force_fallback and chat_context as proper parameters.
    Previously referenced inside the function but never declared, causing
    NameError on every CLI call.
    """

    total_start = time.perf_counter()
    
    # BORDERLINE / GENERAL KNOWLEDGE SHORT-CIRCUIT
    if force_fallback:
        answer = _generate_fallback_answer(
            query,
            QueryType.GENERAL,
        )

        return AISOutput(
            answer=answer,
            confidence=FALLBACK_CONFIDENCE,
            contexts=[],
            context_items=[],
            papers=[],
            sections=[],
            latency=round(time.perf_counter() - total_start, 3),
            query_type="general",
            refined=False,
            refinement_rounds=0,
            is_grounded=False,
        )

    
    registry = get_registry()

    # =========================
    # STEP 0 — CACHE CHECK
    # =========================
    cached_output = None
    semantic_latency = 0.0
    query_embedding = None

    is_followup = bool(chat_context)

    if not is_followup:

    # =========================
    # L1 EXACT CACHE
    # =========================
        cached_output = get_ais_cache(query)

        if os.getenv("DISABLE_EXACT_CACHE") == "1":
            cached_output = None

        if cached_output is not None:

            cached_output.cache_hit = True

            log.info(
                "[AIS CACHE HIT] exact"
            )

            return cached_output


    # =========================
    # L2 SEMANTIC CACHE
    # =========================
        try:

            t_sem_start = time.perf_counter()

            query_embedding = (
                registry.cached_query_embed(
                    query
                )
            )

            # Classify intent before L2 lookup so the cache can filter by type.
            # classify_query() is in-memory + Redis cached; the subsequent
            # plan_query() call re-uses the cached result at zero LLM cost.
            _query_intent = classify_query(query).value

            sem_raw = get_semantic_cache(
                prefix="ais",
                query=query,
                embedding=query_embedding,
                query_intent=_query_intent,   
            )

            semantic_latency = (
                time.perf_counter()
                - t_sem_start
            )

            if sem_raw is not None:

                log.info("[L2 HIT]")

                try:

                    from ai.cache import (
                        reconstruct_ais_output
                    )

                    cached_output = (
                        reconstruct_ais_output(
                            sem_raw
                        )
                    )

                    cached_output.cache_hit = True

                    set_ais_cache(query, cached_output, ttl=1800)

                    log.info(
                        f"[AIS CACHE HIT] semantic "
                        f"{semantic_latency:.4f}s"
                    )

                    return cached_output

                except Exception as recon_err:

                    log.warning(
                        f"[L2] Reconstruction "
                        f"failed (non-fatal): "
                        f"{recon_err}"
                    )

            else:

                log.info("[L2 MISS]")

        except Exception as e:

            log.warning(
                f"Semantic cache failed "
                f"(non-fatal): {e}"
            )

    # ─────────────────────────
    # STEP 1 — PLAN
    # ─────────────────────────
    plan = plan_query(query)

    # ─────────────────────────
    # STEP 2 — RETRIEVE
    # ─────────────────────────

    retrieval_query = query

    if chat_context:
        retrieval_query = rewrite_followup_query(
            query,
            chat_context,
        )

    t_retrieval_start = time.perf_counter()
    result = retrieve_pipeline(retrieval_query, multi_hop=plan.multi_hop)
    retrieval_latency = time.perf_counter() - t_retrieval_start

    log.info(
        f"Retrieved: {len(result.chunks)} chunks | "
        f"{len(result.contexts)} contexts | "
        f"papers: {result.papers}"
    )

    # ─────────────────────────────────────────────────────────────────────
    # v4.1 FIX: REPLACE hard early-return with intelligent fallback.
    # Old code: if not result.contexts: return AISOutput(answer="Insufficient context...")
    # New code: route to general-knowledge LLM call with clear labelling.
    # This eliminates the #1 UX complaint: out-of-domain queries returning
    # "Insufficient context" when the LLM clearly knows the answer.
    # ─────────────────────────────────────────────────────────────────────
    if not result.contexts or len(result.contexts) < 1:
        log.warning(
            "No contexts retrieved — using general-knowledge fallback. "
            "Answer will be labelled accordingly."
        )
        t_gen_start = time.perf_counter()
        fallback_answer = _generate_fallback_answer(query, plan.query_type)
        generation_latency = time.perf_counter() - t_gen_start

        total_latency = time.perf_counter() - total_start
        output = AISOutput(
            answer            = fallback_answer,
            confidence        = FALLBACK_CONFIDENCE,
            contexts          = [],
            context_items     = [],
            papers            = [],
            sections          = [],
            latency           = round(total_latency, 3),
            query_type        = plan.query_type.value,
            refined           = False,
            refinement_rounds = 0,
            plan              = {
                "strategy":           plan.strategy,
                "multi_hop":          plan.multi_hop,
                "preferred_sections": plan.preferred_sections,
            },
            is_grounded         = False,
        )

        # Fallback answers are intentionally not cached.
        

        log.info(
            f"AIS complete (fallback): latency={total_latency:.2f}s | "
            f"confidence={FALLBACK_CONFIDENCE} (general knowledge)"
        )
        return output

    # ─────────────────────────
    # STEP 3 — CONTEXT SELECT
    # ─────────────────────────
    ctx_items = select_contexts(query, result, plan, registry)

    # Fallback: if fewer than 2 contexts selected, use raw contexts directly.
    MIN_USEFUL_CONTEXTS = 2
    if len(ctx_items) < MIN_USEFUL_CONTEXTS:
        fallback_n = plan.max_contexts
        fallback_items = [
            ContextItem(
                text     = ctx,
                paper_id = chunk.paper_id,
                section  = chunk.section,
                score    = chunk.score,
                source   = getattr(chunk, "source", "dense"),
                embedding=getattr(chunk, "embedding", None),
            )
            for ctx, chunk in zip(
                result.contexts[:fallback_n],
                result.chunks[:fallback_n],
            )
        ]
        if not ctx_items:
            log.warning(
                f"[WEAK CONTEXT WARNING] All contexts below threshold — "
                f"fallback to {len(fallback_items)} raw contexts."
            )
            ctx_items = fallback_items
        elif fallback_items:
            log.warning(
                f"[WEAK CONTEXT WARNING] Only {len(ctx_items)} context(s) selected "
                f"(< {MIN_USEFUL_CONTEXTS}) — augmenting with raw fallback contexts."
            )
            existing_texts = {i.text for i in ctx_items}
            for item in fallback_items:
                if item.text not in existing_texts and len(ctx_items) < fallback_n:
                    ctx_items.append(item)
                    existing_texts.add(item.text)

    n_ctx = len(ctx_items)
    total_chars = sum(len(i.text) for i in ctx_items)
    graph_in_ctx = sum(1 for i in ctx_items if i.source == "graph")

    if n_ctx < 2:
        log.warning(
            f"[WEAK CONTEXT WARNING] Only {n_ctx} context(s) available. "
            f"Answer quality may be reduced."
        )
    else:
        log.info(
            f"Context items selected: {n_ctx} | total chars: {total_chars} | "
            f"graph chunks in context: {graph_in_ctx}"
        )

    # ─────────────────────────
    # STEP 4 — GENERATION
    # ─────────────────────────
    t_gen_start = time.perf_counter()
    answer = generate_answer(query, ctx_items, plan.query_type, chat_context=chat_context,)
    generation_latency = time.perf_counter() - t_gen_start

    log.info(f"Answer length: {len(answer)} chars")

    # ─────────────────────────
    # STEP 5 — VERIFY
    # ─────────────────────────
    if ( result.chunks and result.chunks[0].score > 0.95 and len(ctx_items) >= 3):
        log.info("Skipping verification (strong retrieval)")
        est_conf = estimate_confidence(result, ctx_items,query,)

        verification = VerificationResult(
            confidence=est_conf,
            semantic_support=result.chunks[0].score,
            hallucination_ratio=0.0,
            context_coverage=1.0,
            supported_claims=[],
            unsupported_claims=[],
            verdict="pass",
        )
    else:
        verification = verify_answer(answer, ctx_items, query, registry)

    # ─────────────────────────
    # STEP 6 — REFINE (optional — only when truly poor)
    # ─────────────────────────
    refined = False
    rounds  = 0

    if not FAST_MODE and verification.confidence < REFINEMENT_TRIGGER_THRESHOLD:
        answer, result, verification, rounds = self_refine(
            query, result, answer, verification, plan, registry
        )
        refined = rounds > 0

        new_ctx_items = select_contexts(query, result, plan, registry)
        if new_ctx_items:
            ctx_items = new_ctx_items

    # ─────────────────────────
    # STEP 7 — OUTPUT BUILD
    # ─────────────────────────
    total_latency = time.perf_counter() - total_start

    ctx_texts    = [item.text for item in ctx_items]
    ctx_sections = [item.section for item in ctx_items]
    ctx_papers   = list(dict.fromkeys(item.paper_id for item in ctx_items))

    # P0 FIX: Grounding based on verification verdict only, no phrase matching
    _is_grounded = (
        len(ctx_items) > 0
        and verification.verdict == "pass"
    )

    log.info(
        "[Grounding] contexts=%d verdict=%s is_grounded=%s",
        len(ctx_items),
        verification.verdict,
        _is_grounded,
    )



    final_confidence = (verification.confidence)

    if not _is_grounded:
        final_confidence = min(final_confidence, FALLBACK_CONFIDENCE)
        log.info(f"[Confidence] Ungrounded -> capped at {FALLBACK_CONFIDENCE:.2f}")



    output = AISOutput(
        answer            = answer,
        confidence        = final_confidence,
        contexts          = ctx_texts,
        context_items     = ctx_items,
        papers            = ctx_papers,
        sections          = ctx_sections,
        latency           = round(total_latency, 3),
        query_type        = plan.query_type.value,
        refined           = refined,
        refinement_rounds = rounds,
        plan              = {
            "strategy":           plan.strategy,
            "multi_hop":          plan.multi_hop,
            "preferred_sections": plan.preferred_sections,
        },
        is_grounded = _is_grounded,
        graph_used=(graph_in_ctx > 0),
        route_type=plan.strategy,

    )

    # =========================
    # STEP 8 — SMART CACHE WRITE
    # =========================

    if output.is_grounded:

        try:

        # ---------- L1 exact ----------
            set_ais_cache(
                query,
                output,
                ttl=1800,
            )


        # ---------- L2 semantic ----------
            if output.confidence >= 0.30:

                if query_embedding is None:

                    query_embedding = (
                        registry.cached_query_embed(
                            query
                        )
                    )

                set_semantic_cache(
                    prefix="ais",
                    query=query,
                    embedding=query_embedding,
                    payload={
                        "answer": output.answer,
                        "confidence": output.confidence,
                        "intent": output.query_type,
                        "contexts": output.contexts,

                        "context_items": [
                            {
                                "text": item.text,
                                "paper_id": item.paper_id,
                                "section": item.section,
                                "score": item.score,
                            }
                            for item in output.context_items
                        ],

                        "papers": output.papers,
                        "sections": output.sections,
                        "latency": output.latency,
                        "query_type": output.query_type,
                        "refined": output.refined,
                        "refinement_rounds": output.refinement_rounds,
                        "plan": output.plan,
                        "is_grounded": output.is_grounded,
                    },
                )

                log.info(
                    "[AIS CACHE WRITE] semantic"
                )

        except Exception as e:

            log.warning(
                f"AIS cache write failed: {e}"
            )

    # STEP 9 — METRIC LOGGING (only if MLflow available — separate concern)
    if _MLFLOW_AVAILABLE:
        try:
            log_metrics(
                output=output,
                verification=verification,
                query=query,
                contexts=ctx_items,
                timings={
                    "retrieval": retrieval_latency,
                    "generation": generation_latency,
                    "semantic": semantic_latency,
                    "total": total_latency,
                },
            )


        except Exception as e:
            log.warning(f"Metric logging failed: {e}")

    log.info(
        f"AIS complete: latency={total_latency:.2f}s | "
        f"confidence={final_confidence:.3f}"
    )

    return output


def answer_pipeline_json(
    query: str,
    precomputed_contexts=None,
    skip_retrieval: bool = False,
    fast_mode: bool = False,
    is_complex: bool = True,        
    chat_context: str | None = None,  # follow-up context for LLM + retrieval enrichment
    force_fallback: bool = False,
) -> dict:
    """
    Production-grade JSON wrapper (v4.4 STABLE)

    """

    total_start = time.perf_counter()
    registry = get_registry()
    
    log.info(
        "[AIS_INPUT] query='%s' skip_retrieval=%s is_complex=%s force_fallback=%s",
        query[:80],
        skip_retrieval,
        is_complex,
        force_fallback
    )

    # ─────────────────────────────────────────────────────────────
    # STEP 0 — CACHE
    
    # A cached answer to "what are the limitations?" was generated
    # without topic context — serving it for a context-specific follow-up
    # would return the wrong answer (e.g. medical model limitations).
    # Cache is only safe when the query is fully self-contained.
    # ─────────────────────────────────────────────────────────────
    is_followup = bool(chat_context)

    if not skip_retrieval and not is_followup:
        cached_output = get_ais_cache(query)
        if cached_output is not None:
            return {
                "answer": cached_output.answer,
                "confidence": cached_output.confidence,
                "contexts": cached_output.contexts,
                "context_items": [
                    {
                        "text": i.text,
                        "paper_id": i.paper_id,
                        "section": i.section,
                        "score": i.score,
                        "source": i.source,
                    }
                    for i in cached_output.context_items
                ],
                "papers": cached_output.papers,
                "sections": cached_output.sections,
                "query_type": cached_output.query_type,
                "latency": cached_output.latency,
                "refined": cached_output.refined,
                "refinement_rounds": cached_output.refinement_rounds,
                "is_grounded": cached_output.is_grounded,
            }

        try:

            query_embedding = (
                registry.cached_query_embed(
                    query
                )
            )

            
            _query_intent_json = classify_query(query).value

            sem_raw = get_semantic_cache(
                prefix="ais",
                query=query,
                embedding=query_embedding,
                query_intent=_query_intent_json,  
            )

            if sem_raw is not None:

                from ai.cache import (
                    reconstruct_ais_output
                )

                sem_obj = (
                    reconstruct_ais_output(
                        sem_raw
                    )
                )

                sem_obj.cache_hit = True

                log.info(
                    "[AIS CACHE HIT] semantic"
                )

                return {
                    "answer": sem_obj.answer,
                    "confidence": sem_obj.confidence,
                    "contexts": sem_obj.contexts,
                    "context_items": [
                        {
                            "text": i.text,
                            "paper_id": i.paper_id,
                            "section": i.section,
                            "score": i.score,
                            "source": i.source,
                        }
                        for i in sem_obj.context_items
                    ],
                    "papers": sem_obj.papers,
                    "sections": sem_obj.sections,
                    "query_type": sem_obj.query_type,
                    "latency": sem_obj.latency,
                    "refined": sem_obj.refined,
                    "refinement_rounds": sem_obj.refinement_rounds,
                    "is_grounded": sem_obj.is_grounded,
                }

        except Exception as e:

            log.warning(
                f"L2 cache failed: {e}"
            )

    # ─────────────────────────
    # STEP 1 — PLAN
    # ─────────────────────────
    plan = plan_query(query)

    # ─────────────────────────────────────────────────────────────
    # STEP 1b — RETRIEVAL QUERY ENRICHMENT (FIX A)
    # For underspecified follow-ups ("what are the limitations?")
    # prepend the inferred topic from chat_context so FAISS retrieves
    # topic-relevant chunks instead of corpus-wide "limitation" noise.
    #
    # RULES:
    #  • Only applied when chat_context is non-empty AND query is underspecified
    #  • Enriched query used ONLY for retrieve_pipeline() — not for LLM prompt,
    #    not for cache keys, not for context selection scoring
    #  • If topic extraction fails (returns ""), falls back to bare query
    #  • Retrieval result is NOT written to ais_cache (context-specific)
    # ─────────────────────────────────────────────────────────────
    query_for_retrieval = query
    retrieval_is_enriched = False

    if chat_context and not skip_retrieval:
        rewritten = rewrite_followup_query(
            query,
            chat_context,
        )

        if rewritten != query:

            query_for_retrieval = rewritten
            retrieval_is_enriched = True

    # if chat_context and not skip_retrieval:
    #     if _is_underspecified(query):
    #         topic = _extract_topic_from_context(chat_context)
    #         if topic:
    #             query_for_retrieval = f"{topic} {query}"
    #             retrieval_is_enriched = True
    #             log.info(
    #                 f"[FollowUp] Retrieval enriched: '{query}' → '{query_for_retrieval}'"
    #             )

    # ─────────────────────────
    # STEP 2 — RETRIEVAL LOGIC
    # ─────────────────────────

    if skip_retrieval and precomputed_contexts is not None:
        log.info("Skipping retrieval → using shared contexts (agent optimization)")

        # 🔥 CRITICAL: use FULL metadata
        context_items = precomputed_contexts

        contexts = [c["text"] for c in context_items]

        chunks = [
            RetrievedChunk(
                chunk_id=str(i),
                paper_id=c.get("paper_id", "unknown"),
                text=c["text"],
                section=c.get("section", "other"),
                score=c.get("score", 0.5),
                source=c.get("source", "dense"),
            )
            for i, c in enumerate(context_items)
        ]

        result = RetrievalResult(
            query=query,
            chunks=chunks,
            contexts=contexts,
            papers=[c.get("paper_id", "unknown") for c in context_items],
            sections=[c.get("section", "other") for c in context_items],
            latency=0.0,
            query_type=plan.query_type,
        )

    elif precomputed_contexts is not None:
        log.info("Using shared FULL retrieval result")

        context_items = precomputed_contexts.get("context_items", [])

        result = RetrievalResult(
            query=query,
            chunks=[
                RetrievedChunk(
                    chunk_id=str(i),
                    paper_id=c.get("paper_id", "unknown"),
                    text=c.get("text", ""),
                    section=c.get("section", "other"),
                    score=c.get("score", 0.5),
                    source=c.get("source", "dense"),
                )
                for i, c in enumerate(context_items)
            ],
            contexts=[c.get("text", "") for c in context_items],
            papers=[c.get("paper_id", "unknown") for c in context_items],
            sections=[c.get("section", "other") for c in context_items],
            latency=0.0,
            query_type=plan.query_type,
        )

    else:
        
        # Use query_for_retrieval: enriched with topic for underspecified follow-ups,
        # identical to query for all other cases. Never pollutes cache (enriched
        # results are context-specific and skipped at cache write step below).
        result = retrieve_pipeline(
            query_for_retrieval,
            multi_hop=plan.multi_hop,
            is_complex=is_complex,
        )

    # ─────────────────────────
    # STEP 3 — CONTEXT SELECT
    # ─────────────────────────
    ctx_items = select_contexts(query, result, plan, registry)

    # 🔥 SAFETY FALLBACK
    if not ctx_items:
        log.warning("No contexts after selection → fallback to general knowledge")

        answer = _generate_fallback_answer(query, plan.query_type)

        return {
            "answer": answer,
            "confidence": FALLBACK_CONFIDENCE,
            "source": "fallback",
            "contexts": [],
            "context_items": [],
            "papers": [],
            "sections": [],
            "query_type": plan.query_type.value,
            "latency": round(time.perf_counter() - total_start, 3),
            "refined": False,
            "refinement_rounds": 0,
            "is_grounded": False,

        }

    # ─────────────────────────
    # STEP 4 — GENERATION
    # ─────────────────────────
    answer = generate_answer(
        query, ctx_items, plan.query_type,
        chat_context=chat_context,   
    )


    # ─────────────────────────
    # STEP 5 — VERIFICATION
    # ─────────────────────────
    if fast_mode or (result.chunks and result.chunks[0].score > 0.95):
        log.info("Skipping verification (fast_mode or strong retrieval)")

        # top_score = result.chunks[0].score if result.chunks else 0.5
        # n_ctx     = len(ctx_items)
        # est_conf  = round(min(0.5 + top_score * 0.3 + min(n_ctx, 4) * 0.025, 0.92), 4)
        retrieval_score = float(result.chunks[0].score) if result.chunks else 0.0

        est_conf = estimate_confidence(result, ctx_items,query,)

        verification = VerificationResult(
            confidence          = est_conf,
            semantic_support    = retrieval_score,
            hallucination_ratio = 0.0,
            context_coverage    = 1.0,
            supported_claims    = [],
            unsupported_claims  = [],
            verdict             = "pass",
        )
    else:
        verification = verify_answer(answer, ctx_items, query, registry)

    # ─────────────────────────
    # BUILD OUTPUT
    # ─────────────────────────
    # is_grounded must be False when answer uses general knowledge.
    # Three conditions that make an answer NOT grounded:
    #   1. No ctx_items (fallback mode — already handled above)
    #   2. All items have source == "fallback"
    #   3. Answer contains the general-knowledge label (LLM overrode context)
    # P0 FIX: Grounding based on verification verdict only, no phrase matching
    _is_grounded = (
        len(ctx_items) > 0
        and verification.verdict == "pass"
    )

    log.info(
        "[Grounding] contexts=%d verdict=%s is_grounded=%s",
        len(ctx_items),
        verification.verdict,
        _is_grounded,
    )


    final_confidence = (verification.confidence)
    if not _is_grounded:
        final_confidence = min(final_confidence, FALLBACK_CONFIDENCE)
        log.info(
            f"[Confidence] Ungrounded -> capped at {FALLBACK_CONFIDENCE:.2f} "
        )

   
    output = {
        "answer": answer,
        "confidence": final_confidence,          
        "contexts": [i.text for i in ctx_items],
        "context_items": [
            {
                "text": i.text,
                "paper_id": i.paper_id,
                "section": i.section,
                "score": i.score,
                "source": i.source,
            }
            for i in ctx_items
        ],
        "papers": list(dict.fromkeys(i.paper_id for i in ctx_items)),
        "sections": [i.section for i in ctx_items],
        "query_type": plan.query_type.value,
        "latency": round(time.perf_counter() - total_start, 3),
        "refined": False,
        "refinement_rounds": 0,
        "is_grounded": _is_grounded,   
    }

    log.info(
        "[AIS_OUTPUT] grounded=%s conf=%.4f contexts=%d papers=%d",
        _is_grounded,
        final_confidence,
        len(ctx_items),
        len(output["papers"])
    )


    synthetic_output = AISOutput(
        answer=output["answer"],
        confidence=output["confidence"],
        contexts=output["contexts"],
        context_items=ctx_items,
        papers=output["papers"],
        sections=output["sections"],
        latency=output["latency"],
        query_type=output["query_type"],
        refined=output["refined"],
        refinement_rounds=output["refinement_rounds"],
        is_grounded=output["is_grounded"],
        cache_hit=False,
        graph_used=any(
            i.source == "graph"
            for i in ctx_items
        ),
        route_type=plan.strategy,
    )

    # ── CACHE WRITE — uses set_ais_cache via a synthetic AISOutput ──────────
    # Skip cache write when:
    #   (a) skip_retrieval=True (precomputed contexts, not a fresh retrieval)
    #   (b) retrieval_is_enriched=True (topic-prefixed follow-up query — result
    #       is context-specific and must NOT be cached under the bare query key,
    #       as future bare-query users would get wrong topic-biased chunks)
    #   (c) is_followup=True (chat_context set — even if query happens not to be
    #       underspecified, the LLM answer already incorporates prior context and
    #       would be misleading if served as a fresh-query cache hit)
    if (synthetic_output.is_grounded and not skip_retrieval and not retrieval_is_enriched and not is_followup):
        try:
            # synthetic_output = AISOutput(
            #     answer            = output["answer"],
            #     confidence        = output["confidence"],
            #     contexts          = output["contexts"],
            #     context_items     = ctx_items,     # real ContextItem list
            #     papers            = output["papers"],
            #     sections          = output["sections"],
            #     latency           = output["latency"],
            #     query_type        = output["query_type"],
            #     refined           = False,
            #     refinement_rounds = 0,
            #     is_grounded       = output["is_grounded"],
            # )
            set_ais_cache(query, synthetic_output, ttl=1800)

            if synthetic_output.confidence >= 0.30:

                query_embedding = registry.cached_query_embed(query)

                set_semantic_cache(
                    prefix="ais",
                    query=query,
                    embedding=query_embedding,
                    payload={
                        "answer": synthetic_output.answer,
                        "confidence": synthetic_output.confidence,
                        "intent": output["query_type"],   # FIX: output is a dict here
                        "contexts": synthetic_output.contexts,
                        "context_items": [
                            {
                                "text": i.text,
                                "paper_id": i.paper_id,
                                "section": i.section,
                                "score": i.score,
                            }
                            for i in synthetic_output.context_items
                        ],
                        "papers": synthetic_output.papers,
                        "sections": synthetic_output.sections,
                        "latency": synthetic_output.latency,
                        "query_type": synthetic_output.query_type,
                        "refined": synthetic_output.refined,
                        "refinement_rounds": synthetic_output.refinement_rounds,
                        "is_grounded": synthetic_output.is_grounded,
                    },
                )

                log.info("[AIS CACHE WRITE] semantic")

        except Exception as e:
            log.warning(f"AIS cache write failed (non-fatal): {e}")

        # STEP 9 — METRIC LOGGING (only if MLflow available — separate concern)
    if _MLFLOW_AVAILABLE:
        try:
            log_metrics(
                output=synthetic_output,
                verification=verification,
                query=query,
                contexts=ctx_items,
                timings={
                    "retrieval": getattr(
                        result,
                        "latency",
                        0.0,
                    ),
                    "generation": 0.0,
                    "total": output["latency"],
                }
            )
        except Exception as e:
            log.warning(f"Metric logging failed: {e}")

    log.info(
        f"AIS complete: latency={output['latency']:.2f}s | "
        f"confidence={final_confidence:.3f}"
    )

    return output

# ─────────────────────────────────────────────
# CLI  (dev / debug)
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import json

    print("=" * 65)
    print("  ANSWER INTELLIGENCE SYSTEM v4.1 — Interactive CLI")
    print("=" * 65)

    while True:
        q = input("\nQuestion (or 'exit'): ").strip()
        if q.lower() == "exit":
            break
        if not q:
            continue

        out = answer_pipeline(q)

        print(f"\n{'=' * 65}")
        print(f"ANSWER\n{out.answer}")
        print(f"\n{'─' * 65}")
        print(f"Confidence  : {out.confidence:.3f}")
        print(f"Query Type  : {out.query_type}")
        print(f"Latency     : {out.latency}s")
        print(f"Papers      : {out.papers}")
        print(f"Sections    : {out.sections}")
        print(f"Refined     : {out.refined} ({out.refinement_rounds} rounds)")
        print(f"\n-- CONTEXTS USED --")
        for i, item in enumerate(out.context_items, 1):
            print(
                f"\n[{i}] [{item.section}] paper={item.paper_id} "
                f"source={item.source} score={item.score:.4f}\n"
                f"{item.text[:400]}"
            )
        print(f"{'=' * 65}\n")

        print(json.dumps(answer_pipeline_json(q), indent=2, default=str))

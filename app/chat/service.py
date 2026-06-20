"""
chat/service.py — Production-grade integration layer (v4.4 FINAL)
"""

import json
import logging
from sqlalchemy.orm import Session

from ai.agent import agent_pipeline
from app.db import crud
from app.db.session import SessionLocal
from app.usage.service import estimate_tokens

log = logging.getLogger("ChatService")

CONFIDENCE_GATE = 0.45


# ─────────────────────────────────────────────
# MAIN CHAT FUNCTION
# ─────────────────────────────────────────────
def run_chat(user_id: str,query: str,conversation_id=None,)-> dict:

    db = SessionLocal()

    try:

        # ── 0. EMPTY QUERY GUARD ───────────────────
        if not query or not query.strip():
            return {
                "answer": "Please enter a valid question.",
                "confidence": 0.0,
                "sources": []
            }

        # ── 1. Conversation ─────────────────────────
        if not conversation_id:
            conv = crud.create_conversation(db, user_id, title=query[:60])
            conversation_id = str(conv.id)
        else:
            conversation_id = str(conversation_id)
            conv = crud.get_conversation(db, conversation_id, user_id)
            if not conv:
                raise Exception("Conversation not found")

        # ── 2. Save user message ───────────────────
        crud.create_message(
            db=db,
            conversation_id=conversation_id,
            role="user",
            content=query
        )

        # ── 3. History + Follow-up handling ────────
        recent = crud.get_recent_messages(db, conversation_id, limit=8)

        
        # is_followup=True forces complex routing so follow-ups always get deep reasoning.
        augmented_query, is_followup = _augment_if_followup(query, recent)

        # ── 4. Agent Call ──────────────────────────
      
        # for LLM generation only. Old code passed augmented_query as the first
        # positional arg, which sent context-polluted text to FAISS/BM25/cache.
        # uses multi_step_agent for richer context-aware answers.
        log.info(
            f"[ChatService] query='{query[:50]}' | conv={conversation_id[:8]} | "
            f"follow_up={is_followup}"
        )

        try:
            result = agent_pipeline(
                query=query,                        # ← CLEAN query for retrieval
                context=augmented_query,            # ← follow-up context for LLM only
                history=[{"role": m.role, "content": m.content} for m in recent],
                user_id=user_id,
                force_complex=is_followup,          # force deep reasoning on follow-ups
            )

            log.info(
                "[AGENT RAW] type=%s",
                type(result).__name__
            )

            log.info(
                "[AGENT RAW] confidence=%s grounded=%s mode=%s",
                getattr(result, "confidence", None),
                getattr(result, "is_grounded", None),
                getattr(result, "mode", None),
            )

            log.info(
                "[AGENT RAW] citations=%s papers=%s followups=%s insights=%s",
                len(getattr(result, "citations", []) or []),
                len(getattr(result, "recommended_papers", []) or []),
                len(getattr(result, "follow_ups", []) or []),
                len(getattr(result, "insights", []) or []),
            )


        except Exception as e:
            log.error(f"[ChatService] Agent failed: {e}")

            return {
                "conversation_id": conversation_id,
                "answer": "Something went wrong while processing your query.",
                "sources": [],
                "confidence": 0.0,
                "mode": "error",
                "latency": 0.0,
            }

        # ── 5. SAFE EXTRACTION ─────────────────────
        answer              = getattr(result, "answer", "")
        confidence          = getattr(result, "confidence", 0.0)
        insights            = getattr(result, "insights", [])
        recommended_papers  = getattr(result, "recommended_papers", [])
        citations           = getattr(result, "citations", [])
        follow_ups          = getattr(result, "follow_ups", [])
        mode                = getattr(result, "mode", "unknown")
        latency             = getattr(result, "latency", 0.0)
        is_grounded         = getattr(result, "is_grounded", True)

        # ── 5a. SOURCE EXTRACTION (priority cascade) ───────────────────────────
        # Priority 1 was iterating over `sources` (always empty at that
        # point) instead of `result.contexts`. All three priority branches now
        # correctly read from the result object, not the local `sources` var.
        sources = getattr(result, "sources", None) or []

        log.info(
            "[CHAT_RECEIVED] "
            "mode=%s grounded=%s "
            "conf=%.4f citations=%s "
            "papers=%s followups=%s insights=%s",
            mode,
            is_grounded,
            confidence,
            len(citations),
            len(recommended_papers),
            len(follow_ups),
            len(insights),
        )

        if not sources:
            # Priority 1: contexts (best — full text with metadata)
            if hasattr(result, "contexts") and result.contexts:
                sources = [
                    s[:300] if isinstance(s, str) else s
                    for s in result.contexts          # was `sources` (empty)
                ][:3]
            # Priority 2: citations dict list
            elif citations:
                sources = [
                    c.get("context", "")
                    for c in citations if isinstance(c, dict)
                ][:3]
            # Final fallback: empty list (never crash)
            if not sources:
                sources = []

        # ── 6. OUT-OF-DOMAIN / GROUNDING SAFETY ───────────────────────────────
        # Mode-check is definitive; is_grounded check is secondary safety net.
        if mode == "out_of_domain":
            answer = (
                "This query is outside the supported research domain. "
                "Please ask about topics covered by the research corpus."
            )
            sources = []
            recommended_papers = []

        elif (not is_grounded and mode != "out_of_domain" and not sources):

            answer = (
                "This question appears to be outside the research domain "
                "of this system."
            )

            recommended_papers = []

        # ── 7. Confidence Gate — add caveat only, never replace answer ──────────
        if confidence < CONFIDENCE_GATE:

            log.info(
                f"[ConfidenceGate] low={confidence:.3f}"
            )

        # ── 8. Token Accounting ────────────────────
        tokens_used = max(estimate_tokens((query or "") + (answer or "")), 1)

        # ── 9. Save assistant message ──────────────
        try:
            crud.create_message(
                db=db,
                conversation_id=conversation_id,
                role="assistant",
                content=json.dumps({
                    "answer": answer,
                    "insights": insights,
                    "citations": citations,
                    "follow_ups": follow_ups
                }),
                confidence=str(round(confidence, 4)),
                prompt_tokens=tokens_used // 2,
                completion_tokens=tokens_used // 2,
                total_tokens=tokens_used,
                model_name=mode,
                rag_mode=mode,
                papers=json.dumps(recommended_papers),
                latency=str(latency),
            )
        except Exception as e:
            log.error(f"[ChatService] DB save failed: {e}")

        # ── 10. Usage ───────────────────────────────
        try:
            crud.increment_usage(db=db, user_id=user_id, tokens=tokens_used)
        except Exception as e:
            log.error(f"[ChatService] Usage update failed: {e}")

        # ── 11. FINAL RESPONSE ─────────────────────

        log.info(
            "[META SERVICE] citations=%s",
            len(citations)
        )

        log.info(
            "[META SERVICE] papers=%s",
            len(recommended_papers)
        )

        log.info(
            "[META SERVICE] followups=%s",
            len(follow_ups)
        )

        log.info(
            "[META SERVICE] insights=%s",
            len(insights)
        )

        log.info(
            "[META SERVICE] confidence=%s grounded=%s",
            confidence,
            is_grounded
        )

        return {
            "conversation_id": conversation_id,
            "answer": answer,
            "sources": sources,
            "insights": insights,
            "recommended_papers": recommended_papers,
            "citations": citations,
            "follow_ups": follow_ups,
            "confidence": confidence,
            "mode": mode,
            "is_grounded": is_grounded,
            "latency": latency,
        }

    finally:
        db.close()


# ─────────────────────────────────────────────
# FOLLOW-UP DETECTION (CRITICAL)
# ─────────────────────────────────────────────
def _augment_if_followup(query: str, recent_messages: list) -> tuple[str, bool]:
    """
    Production-grade follow-up detection with semantic similarity + smart
    context injection.

    Returns:
        (augmented_query: str, is_followup: bool)

    Behaviour:
    - sim > 0.35 → Inject summarised context + original query; is_followup=True
    - sim ≤ 0.35 → Return query as-is (new topic); is_followup=False
    - Embedding failure → fallback: very short queries (≤4 words) get
      last-answer context injected; treated as is_followup=True

    """
    if not recent_messages:
        return query, False

    # Extract last assistant answer and last user topic
    last_answer     = None
    last_user_query = None

    for m in reversed(recent_messages):
        if m.role == "assistant" and last_answer is None:
            try:
                parsed = json.loads(m.content)
                last_answer = parsed.get("answer", "") if isinstance(parsed, dict) else ""
            except (json.JSONDecodeError, TypeError):
                last_answer = m.content if isinstance(m.content, str) else ""

        if m.role == "user" and last_user_query is None:
            last_user_query = m.content if isinstance(m.content, str) else ""

        if last_answer and last_user_query:
            break

    if not last_answer:
        return query, False   # no history → treat as new query

    try:
        from ai.retrieval_system import get_registry
        from sklearn.metrics.pairwise import cosine_similarity

        registry   = get_registry()
        query_emb  = registry.cached_query_embed(query.strip())
        #  compare against last USER query, not last answer
        anchor_emb = registry.cached_query_embed(last_user_query[:200])

        sim = float(cosine_similarity([query_emb], [anchor_emb])[0][0])
        log.info(f"[FollowUp] semantic_match={sim:.3f} | '{query[:40]}'")

        if sim > 0.55:
            topic     = f"[Previous topic: {last_user_query[:80]}]\n" if last_user_query else ""
            augmented = (
                f"{topic}"
                f"[Context: {last_answer[:150].strip()}]\n\n"
                f"Question: {query}"
            )
            log.info(f"[FollowUp] Context injected (sim={sim:.3f}) — force_complex=True")
            return augmented, True   # ← FIX 3: signal follow-up to caller

        log.info(f"[FollowUp] New topic detected (sim={sim:.3f}) — no context injection")
        return query, False

    except Exception as e:
        log.warning(f"[FollowUp] Embedding check failed: {e}")
        # Fallback for embedding failures: short queries (≤4 words) likely follow-ups
        if ( len(query.strip().split()) <= 4 and any( t in query.lower() for t in (  "it","they","them","this","that","its","their", ) ) ):

            augmented = f"[Context: {last_answer[:150]}]\n\nQuestion: {query}"
            return augmented, True   # ← FIX 3: treat as follow-up

    return query, False

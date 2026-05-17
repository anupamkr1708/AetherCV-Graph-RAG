"""
chat/stream.py — Production SSE streaming (Perplexity-style)

Fixes:
- Uses structured agent output (insights, papers, followups)
- Supports conversation continuity
- Passes history + user_id to agent
- Stores RAG metadata in DB
- FIXED: multiline f-string json.dumps syntax bug
"""

import asyncio
import json
import logging

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.auth.security import get_user_from_query_token
from app.db import crud
from app.usage.service import enforce_limits, estimate_tokens
from ai.agent import agent_pipeline

log = logging.getLogger("ChatStream")
router = APIRouter(prefix="/chat", tags=["Chat"])


@router.get("/stream")
async def chat_stream(q: str, token: str, conversation_id: str = None):

    if not q or not q.strip():
        async def empty():
            yield f"data: {json.dumps({'type': 'error', 'message': 'Empty query'})}\n\n"
        return StreamingResponse(empty(), media_type="text/event-stream")

    db_gen = get_db()
    db: Session = next(db_gen)

    # ── Auth ─────────────────────────────────────
    try:
        user = get_user_from_query_token(token, db)
    except HTTPException:
        async def auth_error():
            yield f"data: {json.dumps({'type': 'error', 'message': 'Unauthorized'})}\n\n"
        return StreamingResponse(auth_error(), media_type="text/event-stream")

    # ── Quota check ───────────────────────────────
    try:
        enforce_limits(db, user.id)
    except HTTPException as e:
        async def quota_error():
            yield f"data: {json.dumps({'type': 'error', 'message': str(e.detail)})}\n\n"
        return StreamingResponse(quota_error(), media_type="text/event-stream")

    async def generator():

        # ── Start signal ─────────────────────────
        yield f"data: {json.dumps({'type': 'thinking', 'stage': 'retrieval'})}\n\n"

        # ── Load history ─────────────────────────
        history = []
        if conversation_id:
            msgs = crud.get_recent_messages(db, conversation_id, limit=6)
            history = [{"role": m.role, "content": m.content} for m in msgs]

        # ── Run agent ───────────────────────────
        loop = asyncio.get_event_loop()
        future = loop.run_in_executor(
            None,
            lambda: agent_pipeline(
                query=q.strip(),
                history=history,
                user_id=str(user.id)
            )
        )

        # ── Heartbeat loop ──────────────────────
        elapsed = 0
        while not future.done():
            await asyncio.sleep(2)
            elapsed += 2

            stage = (
                "retrieval" if elapsed < 10 else
                "reasoning" if elapsed < 20 else
                "synthesis"
            )

            yield f"data: {json.dumps({'type': 'heartbeat', 'stage': stage, 'elapsed_s': elapsed})}\n\n"

        # ── Get result ──────────────────────────
        try:
            result = await future
        except Exception as e:
            log.error(f"Pipeline error: {e}")
            yield f"data: {json.dumps({'type': 'error', 'message': 'Pipeline failed'})}\n\n"
            return

        answer = result.answer

        # ── FIXED: Metadata (no multiline f-string) ─────────────────────
        metadata_payload = {
            "type": "metadata",
            "mode": result.mode,
            "confidence": round(result.confidence, 4),
            "is_grounded": result.is_grounded
        }
        yield f"data: {json.dumps(metadata_payload)}\n\n"

        # ── Token streaming ─────────────────────
        for word in answer.split():
            yield f"data: {json.dumps({'type': 'token', 'text': word + ' '})}\n\n"
            await asyncio.sleep(0.005)

        # ── Structured outputs ──────────────────
        yield f"data: {json.dumps({'type': 'insights', 'data': result.insights})}\n\n"
        yield f"data: {json.dumps({'type': 'papers', 'data': result.recommended_papers})}\n\n"
        yield f"data: {json.dumps({'type': 'followups', 'data': result.follow_ups})}\n\n"
        yield f"data: {json.dumps({'type': 'citations', 'data': result.citations})}\n\n"

        # ── Save to DB ──────────────────────────
        try:
            if not conversation_id:
                conv = crud.create_conversation(db, user.id, title=q[:60])
                conversation_id_local = str(conv.id)
            else:
                conversation_id_local = conversation_id

            crud.create_message(db, conversation_id_local, "user", q)

            crud.create_message(
                db,
                conversation_id_local,
                "assistant",
                answer,
                confidence=str(round(result.confidence, 4)),
                total_tokens=estimate_tokens(q + answer),
                model_name=result.mode,
                rag_mode=result.mode,
                papers=json.dumps(result.recommended_papers),
                latency=str(result.latency),
            )

            crud.increment_usage(db, user.id, tokens=estimate_tokens(q + answer))

        except Exception as e:
            log.error(f"DB error: {e}")

        # ── Done ────────────────────────────────
        yield f"data: {json.dumps({'type': 'done', 'latency': round(result.latency, 3)})}\n\n"

    return StreamingResponse(
        generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )
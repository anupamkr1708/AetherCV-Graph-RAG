from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
import asyncio

from app.db.session import get_db
from app.db import crud
from app.auth.security import get_current_user, require_active_user
from app.chat.schemas import *
from app.chat.service import run_chat
from app.usage.deps import enforce_usage_limits

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post("/", response_model=ChatResponse)
async def chat(          # ← make it async
    payload: ChatRequest,
    db: Session = Depends(get_db),
    user=Depends(get_current_user),
    usage=Depends(enforce_usage_limits),
):
    loop = asyncio.get_running_loop()

    try:
    # run_chat is blocking (CPU-bound pipeline) — run in executor
        result = await loop.run_in_executor(
            None, run_chat, str(user.id), payload.query, payload.conversation_id
        )
        return result

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            500,
            "Chat pipeline failed"
        )


@router.get("/conversations", response_model=list[ConversationOut])
def list_conversations(db: Session = Depends(get_db), user=Depends(require_active_user)):
    return crud.get_user_conversations(db, user.id)


@router.get("/conversation/{conversation_id}", response_model=list[MessageOut])
def get_conversation(conversation_id: str, db: Session = Depends(get_db), user=Depends(require_active_user)):
    conv = crud.get_conversation(db, conversation_id, user.id)
    if not conv:
        raise HTTPException(404, "Conversation not found")

    return crud.get_conversation_messages(db, conversation_id)

@router.delete(
    "/conversation/{conversation_id}",
    status_code=204,
)
def delete_conversation_route(
    conversation_id: str,
    db: Session = Depends(get_db),
    user=Depends(require_active_user),
):

    ok = crud.delete_conversation(
        db,
        conversation_id,
        user.id,
    )

    if not ok:
        raise HTTPException(
            404,
            "Conversation not found",
        )

    return None


# @router.post("/", response_model=ChatResponse)
# def chat(payload: ChatRequest, db: Session = Depends(get_db), user=Depends(get_current_user)):
#     return run_chat(db, user, payload.query, payload.conversation_id)

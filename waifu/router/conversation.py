import json
from datetime import datetime
from typing import Any, Dict, List, Optional, cast

from fastapi import APIRouter, HTTPException

from waifu.agent.compaction import CompactTooFewMessagesError, ContextCompactor
from waifu.store.conversation import ConversationStore
from waifu.store.plan import PlanStore


def make_conversation_router(
    conversation_store: ConversationStore,
    compactor: ContextCompactor,
    plan_store: PlanStore,
) -> APIRouter:
    router = APIRouter(prefix="/conversations", tags=["conversations"])

    @router.get("/")
    async def list_conversations(
        limit: int = 20, q: Optional[str] = None, character: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        if q:
            convs = conversation_store.search(q, character=character)
            if limit > 0:
                convs = convs[:limit]
        else:
            convs = conversation_store.list(limit, character=character)
        return [
            {
                "id": cast(str, c.id),
                "title": cast(str, c.title),
                "character": c.character,
                "created_at": cast(datetime, c.created_at).isoformat() + "Z",
                "updated_at": cast(datetime, c.updated_at).isoformat() + "Z",
                "message_count": len(conversation_store.get_messages(cast(str, c.id), limit=0)),
            }
            for c in convs
        ]

    @router.get("/{id}")
    async def get_conversation(id: str) -> Dict[str, Any]:
        c = conversation_store.get(id)
        if c is None:
            raise HTTPException(status_code=404, detail=f"Conversation '{id}' not found")
        cid = cast(str, c.id)
        return {
            "id": cid,
            "title": cast(str, c.title),
            "character": c.character,
            "created_at": cast(datetime, c.created_at).isoformat() + "Z",
            "updated_at": cast(datetime, c.updated_at).isoformat() + "Z",
            "message_count": len(conversation_store.get_messages(cid, limit=0)),
            "context_tokens": compactor.estimate_tokens(cid),
        }

    @router.get("/{id}/messages")
    async def get_messages(id: str, limit: int = 100) -> List[Dict[str, Any]]:
        c = conversation_store.get(id)
        if c is None:
            raise HTTPException(status_code=404, detail=f"Conversation '{id}' not found")
        msgs = conversation_store.get_messages(id, limit)
        result = []
        for m in msgs:
            try:
                parts = json.loads(cast(str, m.content))
            except (json.JSONDecodeError, TypeError):
                parts = [{"type": "text", "text": cast(str, m.content)}]
            result.append(
                {
                    "id": cast(str, m.id),
                    "role": cast(str, m.role),
                    "kind": cast(str, m.kind),
                    "summarized_until_id": cast(Optional[str], m.summarized_until_id),
                    "parts": parts,
                    "attachments": conversation_store.attachments_for(cast(str, m.id)),
                    "created_at": cast(datetime, m.created_at).isoformat() + "Z",
                }
            )
        return result

    @router.delete("/{id}")
    async def delete_conversation(id: str) -> Dict[str, Any]:
        deleted = conversation_store.delete(id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Conversation '{id}' not found")
        return {"id": id, "status": "deleted"}

    @router.post("/{id}/compact")
    async def compact_conversation(id: str) -> Dict[str, Any]:
        c = conversation_store.get(id)
        if c is None:
            raise HTTPException(status_code=404, detail=f"Conversation '{id}' not found")
        try:
            result = await compactor.compact(id)
        except CompactTooFewMessagesError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "id": id,
            "before_tokens": result.before_tokens,
            "after_tokens": result.after_tokens,
            "summarized_messages": result.summarized_messages,
        }

    @router.get("/{id}/plan")
    async def get_plan(id: str) -> Dict[str, Any]:
        c = conversation_store.get(id)
        if c is None:
            raise HTTPException(status_code=404, detail=f"Conversation '{id}' not found")
        return {"conversation_id": id, "items": plan_store.get(id)}

    return router

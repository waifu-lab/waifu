from typing import Any

from fastapi import APIRouter

from waifu.service.mood import MoodTracker


def make_mood_router(tracker: MoodTracker) -> APIRouter:
    router = APIRouter(prefix="/mood", tags=["mood"])

    @router.get("/{conversation_id:path}")
    async def get_mood(conversation_id: str) -> dict[str, Any]:
        return tracker.status(conversation_id)

    return router

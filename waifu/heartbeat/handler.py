import inspect
import random
import uuid
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Awaitable, Callable, List

from waifu.logger import logger
from waifu_types import (
    ConversationMode,
    Feature,
    IncomingRequest,
    OutgoingResponse,
    ReplyFn,
    RequestMeta,
    Sender,
    SessionMeta,
)

if TYPE_CHECKING:
    from waifu.service.mood import MoodTracker

DispatchFn = Callable[[IncomingRequest], Awaitable[OutgoingResponse]]


class HeartbeatHandler(ABC):
    def should_handle(self, data: dict, conversation_id: str) -> bool:
        del data, conversation_id
        return True

    @abstractmethod
    async def handle(
        self,
        event_name: str,
        data: dict,
        session_token: str,
        conversation_id: str,
        reply_fn: ReplyFn,
        dispatch: DispatchFn,
        request_id: str,
    ) -> None: ...


class GreetingPoolHandler(HeartbeatHandler):
    """從問候池隨機挑一句直接推送，不消耗 token。"""

    def __init__(self, pool: List[str]) -> None:
        self._pool = pool

    def should_handle(self, data: dict, conversation_id: str) -> bool:
        del data, conversation_id
        return bool(self._pool)

    async def handle(
        self,
        event_name: str,
        _data: dict,
        _session_token: str,
        conversation_id: str,
        reply_fn: ReplyFn,
        _dispatch: DispatchFn,
        request_id: str,
    ) -> None:
        msg = random.choice(self._pool)
        response = OutgoingResponse(
            request_id=request_id,
            conversation_id=conversation_id,
            source="heartbeat",
            content=msg,
        )
        result = reply_fn(response)
        if inspect.isawaitable(result):
            await result
        logger.debug("Heartbeat [{}] → greeting pool: {!r}", event_name, msg)


class LLMHandler(HeartbeatHandler):
    """呼叫 LLM 生成個性化回應並推送給用戶（含 TTS）；每次使用獨立的暫時對話。"""

    def __init__(self, prompt: str) -> None:
        self._prompt = prompt

    async def handle(
        self,
        event_name: str,
        data: dict,
        session_token: str,
        _conversation_id: str,
        reply_fn: ReplyFn,
        dispatch: DispatchFn,
        request_id: str,
    ) -> None:
        metadata: dict = {RequestMeta.SKIP_AUTO_TITLE: True, RequestMeta.OWNER: True}
        expressions = data.get(SessionMeta.LIVE2D_EXPRESSIONS)
        if expressions:
            # 新對話建立時 request.metadata 會複製進 session.metadata
            metadata[SessionMeta.LIVE2D_EXPRESSIONS] = expressions
        request = IncomingRequest(
            request_id=request_id,
            conversation_id=f"heartbeat:{uuid.uuid4()}",
            mode=ConversationMode.session,
            sender=Sender(user_id=f"ws:{session_token}", display_name="User"),
            source="heartbeat",
            content=self._prompt,
            features={Feature.LIVE2D},
            metadata=metadata,
            reply_fn=reply_fn,
        )
        logger.debug("Heartbeat [{}] → LLM dispatch conv={}", event_name, request.conversation_id)
        await dispatch(request)


class MoodHeartbeatHandler(HeartbeatHandler):
    """依對話心情分數與 band 間隔決定是否主動搭話。"""

    def __init__(self, tracker: "MoodTracker", prompt: str) -> None:
        self._tracker = tracker
        self._prompt = prompt

    def should_handle(self, data: dict, conversation_id: str) -> bool:
        return self._tracker.on_idle(conversation_id, idle_seconds=data.get("idle_seconds"))

    async def handle(
        self,
        event_name: str,
        data: dict,
        session_token: str,
        conversation_id: str,
        reply_fn: ReplyFn,
        dispatch: DispatchFn,
        request_id: str,
    ) -> None:
        metadata: dict = {RequestMeta.SKIP_AUTO_TITLE: True, RequestMeta.OWNER: True}
        expressions = data.get(SessionMeta.LIVE2D_EXPRESSIONS)
        if expressions:
            metadata[SessionMeta.LIVE2D_EXPRESSIONS] = expressions
        request = IncomingRequest(
            request_id=request_id,
            conversation_id=conversation_id,
            mode=ConversationMode.session,
            sender=Sender(user_id=f"ws:{session_token}", display_name="User"),
            source="heartbeat",
            content=self._prompt,
            features={Feature.LIVE2D},
            metadata=metadata,
            reply_fn=reply_fn,
        )
        logger.debug("Heartbeat [{}] → mood dispatch conv={}", event_name, request.conversation_id)
        await dispatch(request)

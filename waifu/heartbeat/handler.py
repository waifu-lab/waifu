import inspect
import random
from datetime import datetime
from typing import Callable, List, Optional

from waifu_types.heartbeat import DispatchFn, HeartbeatHandler, MoodTrackerProtocol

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


def _local_now() -> datetime:
    return datetime.now().astimezone()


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
    """呼叫 LLM 生成個性化回應並推送給用戶（含 TTS）；沿用目前的對話。"""

    def __init__(
        self,
        prompt: str,
        *,
        cooldown_s: Optional[float] = None,
        now: Callable[[], datetime] = _local_now,
        load_last_active: Optional[Callable[[], Optional[datetime]]] = None,
        save_last_active: Optional[Callable[[datetime], None]] = None,
    ) -> None:
        self._prompt = prompt
        self._cooldown_s = cooldown_s
        self._now = now
        self._load_last_active = load_last_active
        self._save_last_active = save_last_active
        self._last_greeted: Optional[datetime] = None

    def _get_last_greeted(self) -> Optional[datetime]:
        if self._last_greeted is None and self._load_last_active is not None:
            self._last_greeted = self._load_last_active()
        return self._last_greeted

    def _record_greeted(self, when: datetime) -> None:
        self._last_greeted = when
        if self._save_last_active is not None:
            self._save_last_active(when)

    def should_handle(self, data: dict, conversation_id: str) -> bool:
        del conversation_id
        if self._cooldown_s is None:
            return True
        current = self._now()
        last = self._get_last_greeted()
        if last is None or current.date() != last.date():
            self._record_greeted(current)
            return True
        away = data.get("away_seconds")
        if away is None:
            away = data.get("idle_seconds")
        elapsed = away if away is not None else (current - last).total_seconds()
        if elapsed < self._cooldown_s:
            return False
        self._record_greeted(current)
        return True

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
        metadata: dict = {
            RequestMeta.SKIP_AUTO_TITLE: True,
            RequestMeta.OWNER: True,
            RequestMeta.SYSTEM_TRIGGER: True,
            RequestMeta.PRIORITY: "low",
        }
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
        logger.debug("Heartbeat [{}] → LLM dispatch conv={}", event_name, request.conversation_id)
        await dispatch(request)


class MoodHeartbeatHandler(HeartbeatHandler):
    """依對話心情分數與 band 間隔決定是否主動搭話。"""

    def __init__(self, tracker: MoodTrackerProtocol, prompt: str) -> None:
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
        metadata: dict = {
            RequestMeta.SKIP_AUTO_TITLE: True,
            RequestMeta.OWNER: True,
            RequestMeta.SYSTEM_TRIGGER: True,
            RequestMeta.PRIORITY: "low",
        }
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

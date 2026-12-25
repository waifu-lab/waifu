import asyncio
import inspect
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Dict, List, Optional

from waifu_types.heartbeat import DispatchFn, HeartbeatHandler, MoodTrackerProtocol

from waifu.config import HeartbeatEventConfig
from waifu.heartbeat.handler import (
    GreetingPoolHandler,
    LLMHandler,
    MoodHeartbeatHandler,
)
from waifu.logger import logger
from waifu_types import Event, EventName, IncomingRequest, OutgoingResponse, ReplyFn

_ACTIVE_COOLDOWN_S = 4 * 3600


def _local_now() -> datetime:
    return datetime.now().astimezone()


DEFAULT_EVENTS: List[HeartbeatEventConfig] = [
    HeartbeatEventConfig(
        event_name=EventName.ACTIVE,
        kind="llm",
        prompt="使用者回到電腦前了，請自然地打個招呼。",
    ),
    HeartbeatEventConfig(
        event_name=EventName.PET,
        kind="llm",
        prompt="使用者剛剛摸了你，請用可愛的方式回應這個互動。",
    ),
]


@dataclass
class _Heartbeat:
    event_name: str
    request_id: str
    reply_fn: ReplyFn
    dispatch_fn: DispatchFn
    finished: asyncio.Future[str]
    task: asyncio.Future[OutgoingResponse] | None = None
    stopped: bool = False

    async def dispatch(self, request: IncomingRequest) -> OutgoingResponse:
        self.task = asyncio.ensure_future(self.dispatch_fn(request))
        return await self.task

    async def notify(self, event: str) -> None:
        result = self.reply_fn(event=Event(event=event, data={"event": self.event_name}))
        if inspect.isawaitable(result):
            await result

    def reply(self, *args, **kwargs):
        if self.stopped:
            return False
        return self.reply_fn(*args, **kwargs)


class HeartbeatManager:
    """非用戶主動觸發的事件"""

    def __init__(
        self,
        dispatch_fn: DispatchFn,
        is_paused: Callable[[], bool],
        events: Optional[List[HeartbeatEventConfig]] = None,
        mood_tracker: Optional[MoodTrackerProtocol] = None,
        mood_prompt: Optional[str] = None,
        now: Callable[[], datetime] = _local_now,
        load_last_active: Optional[Callable[[], Optional[datetime]]] = None,
        save_last_active: Optional[Callable[[datetime], None]] = None,
    ) -> None:
        self._dispatch = dispatch_fn
        self._is_paused = is_paused
        self._mood_tracker = mood_tracker
        self._mood_prompt = mood_prompt
        self._now = now
        self._load_last_active = load_last_active
        self._save_last_active = save_last_active
        self._running: Dict[str, _Heartbeat] = {}
        self._handlers: Dict[str, HeartbeatHandler] = {}
        for cfg in events if events is not None else DEFAULT_EVENTS:
            self._handlers[cfg.event_name] = self._build_handler(cfg)

    def _build_handler(self, cfg: HeartbeatEventConfig) -> HeartbeatHandler:
        if cfg.kind == "greeting_pool":
            return GreetingPoolHandler(pool=cfg.pool or [])
        if cfg.kind == "mood":
            if self._mood_tracker is None:
                raise ValueError("Heartbeat event kind 'mood' requires a MoodTracker")
            return MoodHeartbeatHandler(tracker=self._mood_tracker, prompt=cfg.prompt or self._mood_prompt or "")
        if cfg.event_name == EventName.ACTIVE:
            return LLMHandler(
                prompt=cfg.prompt or "",
                cooldown_s=_ACTIVE_COOLDOWN_S,
                now=self._now,
                load_last_active=self._load_last_active,
                save_last_active=self._save_last_active,
            )
        return LLMHandler(prompt=cfg.prompt or "", now=self._now)

    def interrupt(self, session_token: str) -> asyncio.Future[str] | None:
        """立即停止輸出並取消請求，等 heartbeat_finished 送出後取得請求 ID。"""
        heartbeat = self._running.get(session_token)
        if heartbeat is None:
            return None
        heartbeat.stopped = True
        if heartbeat.task is not None:
            heartbeat.task.cancel()
        return heartbeat.finished

    def register(self, event_name: str, handler: HeartbeatHandler) -> "HeartbeatManager":
        self._handlers[event_name] = handler
        return self

    def unregister(self, event_name: str) -> None:
        self._handlers.pop(event_name, None)

    @property
    def registered_events(self) -> List[str]:
        return list(self._handlers.keys())

    async def dispatch(
        self,
        event_name: str,
        data: dict,
        session_token: str,
        conversation_id: str,
        reply_fn: ReplyFn,
    ) -> None:
        task = self.start(event_name, data, session_token, conversation_id, reply_fn)
        if task is not None:
            await task

    def start(
        self,
        event_name: str,
        data: dict,
        session_token: str,
        conversation_id: str,
        reply_fn: ReplyFn,
    ) -> asyncio.Task[None] | None:
        """同步登記已接受的事件，讓下一則 WS 訊息可以立即中斷它。"""
        if self._is_paused():
            return
        if session_token in self._running:
            logger.debug("HeartbeatManager: session {} busy, ignoring {!r}", session_token, event_name)
            return
        handler = self._handlers.get(event_name)
        if handler is None:
            logger.debug("HeartbeatManager: no handler for event {!r}, ignoring", event_name)
            return
        if not handler.should_handle(data, conversation_id):
            return

        heartbeat = _Heartbeat(
            event_name=event_name,
            request_id=str(uuid.uuid4()),
            reply_fn=reply_fn,
            dispatch_fn=self._dispatch,
            finished=asyncio.get_running_loop().create_future(),
        )
        self._running[session_token] = heartbeat
        return asyncio.create_task(self._run(heartbeat, handler, data, session_token, conversation_id))

    async def _run(
        self,
        heartbeat: _Heartbeat,
        handler: HeartbeatHandler,
        data: dict,
        session_token: str,
        conversation_id: str,
    ) -> None:
        try:
            await heartbeat.notify(EventName.HEARTBEAT_STARTED)
            if not heartbeat.stopped:
                await handler.handle(
                    heartbeat.event_name,
                    data,
                    session_token,
                    conversation_id,
                    heartbeat.reply,
                    heartbeat.dispatch,
                    heartbeat.request_id,
                )
        finally:
            try:
                await heartbeat.notify(EventName.HEARTBEAT_FINISHED)
            finally:
                del self._running[session_token]
                heartbeat.finished.set_result(heartbeat.request_id)

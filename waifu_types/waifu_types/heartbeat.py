from abc import ABC, abstractmethod
from typing import Awaitable, Callable, Protocol

from waifu_types.types import IncomingRequest, OutgoingResponse, ReplyFn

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


class MoodTrackerProtocol(Protocol):
    def on_idle(self, conversation_id: str, *, idle_seconds: float | None = None) -> bool: ...

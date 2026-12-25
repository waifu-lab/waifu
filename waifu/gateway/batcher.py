import asyncio
import uuid
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from waifu.config import GroupBatchConfig
from waifu_types import Attachment, ConversationMode, IncomingRequest, ReplyFn, RequestMeta, Sender

SelectMessagesFn = Callable[[Sequence[str], int], Awaitable[list[int]]]
DispatchFn = Callable[[IncomingRequest], Awaitable[Any]]


@dataclass
class BufferedGroupMessage:
    conversation_id: str
    source: str
    sender: Sender
    content: str
    reply_fn: ReplyFn
    attachments: list[Attachment] = field(default_factory=list)


class GroupBatcher:
    """Buffers unmentioned GROUP messages per room and dispatches utility-selected batches."""

    def __init__(
        self,
        config: GroupBatchConfig,
        selector: SelectMessagesFn,
        dispatch_fn: DispatchFn,
    ) -> None:
        self._config = config
        self._selector = selector
        self._dispatch = dispatch_fn
        self._buffers: Dict[str, deque[BufferedGroupMessage]] = {}
        self._timers: Dict[str, asyncio.Task[None]] = {}

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    @property
    def config(self) -> GroupBatchConfig:
        return self._config

    def handle_group(
        self,
        message: BufferedGroupMessage,
        *,
        direct_trigger: bool,
        allow_prefix: bool = True,
    ) -> Optional[str]:
        """Route a GROUP message; returns content to dispatch immediately or None if buffered/ignored."""
        if direct_trigger:
            if self._config.enabled:
                self.clear(message.conversation_id)
            return message.content
        if not self._config.enabled:
            return None
        prefix = self._config.prefix
        if allow_prefix and prefix and message.content.startswith(prefix):
            self.clear(message.conversation_id)
            return message.content[len(prefix) :].lstrip()
        self.add(message)
        return None

    def add(self, message: BufferedGroupMessage) -> None:
        cid = message.conversation_id
        buf = self._buffers.get(cid)
        if buf is None:
            buf = deque(maxlen=self._config.max_buffer)
            self._buffers[cid] = buf
        buf.append(message)
        timer = self._timers.get(cid)
        if timer is None or timer.done():
            self._timers[cid] = asyncio.create_task(self._wait_and_flush(cid))

    def clear(self, conversation_id: str) -> None:
        self._buffers.pop(conversation_id, None)
        timer = self._timers.pop(conversation_id, None)
        if timer is not None and not timer.done() and timer is not asyncio.current_task():
            timer.cancel()

    def pending(self, conversation_id: str) -> list[BufferedGroupMessage]:
        buf = self._buffers.get(conversation_id)
        return list(buf) if buf is not None else []

    async def flush(self, conversation_id: str) -> Optional[IncomingRequest]:
        buf = self._buffers.pop(conversation_id, None)
        timer = self._timers.pop(conversation_id, None)
        if timer is not None and not timer.done() and timer is not asyncio.current_task():
            timer.cancel()
        if not buf:
            return None

        items = list(buf)
        lines = [f"[{m.sender.display_name}]: {m.content}" for m in items]
        indices = await self._selector(lines, self._config.max_reply)
        if not indices:
            return None

        selected = [items[i] for i in indices]
        body = "\n".join(f"[{m.sender.display_name}]: {m.content}" for m in selected)
        speakers = {m.sender.user_id for m in selected}
        sender = (
            selected[0].sender
            if len(speakers) == 1
            else Sender(
                user_id=f"{selected[0].source}:group_batch",
                display_name=", ".join(dict.fromkeys(m.sender.display_name for m in selected)),
                stable=False,
            )
        )
        batch_messages = [
            {
                "user_id": m.sender.user_id,
                "display_name": m.sender.display_name,
                "content": m.content,
            }
            for m in selected
        ]
        request = IncomingRequest(
            request_id=str(uuid.uuid4()),
            conversation_id=selected[0].conversation_id,
            mode=ConversationMode.group,
            sender=sender,
            source=selected[0].source,
            content=f"[群組訊息]\n{body}",
            attachments=[att for m in selected for att in m.attachments],
            metadata={
                RequestMeta.PRIORITY: "low",
                RequestMeta.BATCH_MESSAGES: batch_messages,
            },
            reply_fn=selected[0].reply_fn,
        )
        await self._dispatch(request)
        return request

    async def _wait_and_flush(self, conversation_id: str) -> None:
        try:
            await asyncio.sleep(self._config.window_s)
            await self.flush(conversation_id)
        finally:
            if self._timers.get(conversation_id) is asyncio.current_task():
                self._timers.pop(conversation_id, None)

    async def stop(self) -> None:
        tasks = list(self._timers.values())
        self._timers.clear()
        self._buffers.clear()
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


__all__ = ["BufferedGroupMessage", "GroupBatcher"]

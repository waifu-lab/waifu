import asyncio
import inspect
import json
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Awaitable, Callable, Coroutine, Optional, Set, Tuple

from waifu.cron.schedule import format_local_time, parse_timestamp
from waifu.logger import logger
from waifu_types import ConversationMode, Event, IncomingRequest, OutgoingResponse, ReplyFn, RequestMeta, Sender

if TYPE_CHECKING:
    from waifu.store.models import CronDelivery, CronJob

DEFAULT_SHELL_TIMEOUT_S = 60.0
DEFAULT_SHELL_MAX_OUTPUT_CHARS = 30_000
DEFAULT_MISSED_THRESHOLD_S = 60.0
REMINDER_KINDS = ("reminder", "llm")
# 沒有主動送出通道的來源：Yori 主聊天視窗（HTTP），以及 CLI 與舊版建立、沒有來源的工作
_NO_PUSH_SOURCES = ("http", "cron")
_LATE_KEYWORDS = ("延遲", "晚", "原定", "補送")


def _infer_source(job: "CronJob") -> str:
    if job.source:
        return str(job.source)
    conv = str(job.target_conversation_id or "")
    for prefix, src in (("discord:", "discord"), ("telegram:", "telegram"), ("ws:", "websocket")):
        if conv.startswith(prefix):
            return src
    return "cron"


def _parse_mode(raw: Optional[str]) -> ConversationMode:
    if raw:
        try:
            return ConversationMode(raw)
        except ValueError:
            pass
    return ConversationMode.direct


def _parse_features(raw: Optional[str]) -> Set[str]:
    if not raw:
        return set()
    try:
        items = json.loads(raw)
        if isinstance(items, list):
            return {str(item) for item in items}
    except (ValueError, TypeError):
        pass
    return set()


def _truncate_text(head: str, tail: str, total_chars: int, max_chars: int) -> str:
    omitted = max(1, total_chars - max_chars)
    marker = f"\n...[truncated {omitted} chars]...\n"
    if len(marker) >= max_chars:
        return marker[:max_chars]
    budget = max_chars - len(marker)
    head_budget = max(1, int(budget * 0.3))
    tail_budget = max(0, budget - head_budget)
    tail_part = tail[-tail_budget:] if tail_budget > 0 else ""
    return head[:head_budget] + marker + tail_part


async def _read_bounded(stream: asyncio.StreamReader, max_chars: int) -> Tuple[str, str, int, bool]:
    head_limit = max(1, int(max_chars * 0.3))
    tail_limit = max(1, max_chars)
    parts: list[str] = []
    buffered = 0
    head = ""
    tail = ""
    total = 0
    truncated = False

    while chunk := await stream.read(4096):
        text = chunk.decode("utf-8", errors="replace")
        total += len(text)
        if not truncated:
            if buffered + len(text) <= max_chars:
                parts.append(text)
                buffered += len(text)
            else:
                combined = "".join(parts) + text
                parts.clear()
                head = combined[:head_limit]
                tail = combined[-tail_limit:]
                truncated = True
        else:
            tail = (tail + text)[-tail_limit:]

    if not truncated:
        full = "".join(parts)
        return full, full, total, False
    return head, tail, total, True


def _combine_bounded(
    stdout_info: Tuple[str, str, int, bool],
    stderr_info: Tuple[str, str, int, bool],
    max_chars: int,
) -> str:
    out_head, out_tail, out_total, out_trunc = stdout_info
    err_head, err_tail, err_total, err_trunc = stderr_info
    total = out_total + err_total
    if not out_trunc and not err_trunc:
        combined = (out_head + err_head).strip()
        if len(combined) <= max_chars:
            return combined
        return _truncate_text(combined, combined, len(combined), max_chars)

    head = out_head if out_head else err_head
    tail = err_tail if err_total > 0 else out_tail
    return _truncate_text(head.lstrip(), tail.rstrip(), total, max_chars)


def _has_late_notice(text: str) -> bool:
    return any(word in text for word in _LATE_KEYWORDS)


def _late_prefix(scheduled_at: datetime, tz_name: Optional[str]) -> str:
    local_str = format_local_time(scheduled_at, tz_name)
    return f"（此提醒原定於 {local_str}，因離線或延遲現在補送）\n"


class CronExecutor:
    def __init__(
        self,
        dispatch_fn: Callable[[IncomingRequest], Coroutine[None, None, OutgoingResponse]],
        proactive_reply_fn: Optional[Callable[[IncomingRequest], Optional[ReplyFn]]] = None,
        *,
        shell_timeout_s: float = DEFAULT_SHELL_TIMEOUT_S,
        shell_max_output_chars: int = DEFAULT_SHELL_MAX_OUTPUT_CHARS,
        missed_threshold_s: float = DEFAULT_MISSED_THRESHOLD_S,
    ) -> None:
        self._dispatch = dispatch_fn
        self._proactive_reply_fn = proactive_reply_fn
        self._shell_timeout_s = shell_timeout_s
        self._shell_max_output_chars = shell_max_output_chars
        self._missed_threshold_s = missed_threshold_s

    @property
    def has_proactive_delivery(self) -> bool:
        return self._proactive_reply_fn is not None

    async def execute(self, job: "CronJob") -> str:
        kind = str(job.kind)
        if kind == "shell":
            return await self._execute_shell(job)
        content, _events = await self.generate_reminder(job)
        return content

    async def _execute_shell(self, job: "CronJob") -> str:
        proc = await asyncio.create_subprocess_shell(
            str(job.command),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        assert proc.stdout is not None and proc.stderr is not None

        async def _communicate() -> Tuple[Tuple[str, str, int, bool], Tuple[str, str, int, bool], int]:
            out_info, err_info = await asyncio.gather(
                _read_bounded(proc.stdout, self._shell_max_output_chars),
                _read_bounded(proc.stderr, self._shell_max_output_chars),
            )
            returncode = await proc.wait()
            return out_info, err_info, returncode

        try:
            out_info, err_info, returncode = await asyncio.wait_for(_communicate(), timeout=self._shell_timeout_s)
        except asyncio.TimeoutError:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            raise TimeoutError(f"shell timed out after {self._shell_timeout_s}s") from None

        output = _combine_bounded(out_info, err_info, self._shell_max_output_chars)
        if returncode != 0:
            raise RuntimeError(f"shell exited {returncode}: {output}")
        return output

    async def generate_reminder(
        self,
        job: "CronJob",
        *,
        scheduled_at: Optional[datetime] = None,
        now: Optional[datetime] = None,
    ) -> Tuple[str, list[Event]]:
        source = _infer_source(job)
        conversation_id = str(job.target_conversation_id or f"cron:{job.id}")
        user_id = str(job.sender_user_id or f"cron:{job.id}")
        display_name = str(job.sender_display_name or "Scheduler")
        mode = _parse_mode(str(job.mode) if job.mode else None)
        features = _parse_features(str(job.features_json) if job.features_json else None)
        tz_name = str(job.timezone) if job.timezone else None

        is_late = (
            str(job.type) == "at"
            and scheduled_at is not None
            and now is not None
            and (now - scheduled_at).total_seconds() > self._missed_threshold_s
        )
        raw_text = str(job.command)
        prompt = (_late_prefix(scheduled_at, tz_name) + raw_text) if is_late and scheduled_at is not None else raw_text

        request = IncomingRequest(
            request_id=str(uuid.uuid4()),
            conversation_id=conversation_id,
            mode=mode,
            sender=Sender(user_id=user_id, display_name=display_name),
            source=source,
            features=features,
            metadata={
                RequestMeta.OWNER: bool(job.is_owner),
                RequestMeta.SKIP_AUTO_TITLE: True,
                RequestMeta.SYSTEM_TRIGGER: True,
            },
            content=prompt,
            reply_fn=_noop_reply,
        )

        logger.debug("CronJob {!r}: dispatching reminder request conv={} source={}", job.name, conversation_id, source)
        # 使用者中斷或暫停只會取消這次生成，gather 會把它當成結果回傳；排程器關閉時才會在這裡拋出 CancelledError
        [response] = await asyncio.gather(self._dispatch(request), return_exceptions=True)
        if isinstance(response, OutgoingResponse):
            text = (response.content or "").strip()
            if response.error is None and text:
                return text, list(response.events)
            reason = f"error={response.error!r}, empty={not text}"
        else:
            reason = repr(response)
        logger.warning("CronJob {!r}: LLM failed ({}); falling back to raw reminder text", job.name, reason)

        fallback = (
            (_late_prefix(scheduled_at, tz_name) + raw_text) if is_late and scheduled_at is not None else raw_text
        )
        return fallback, []

    def prepare_delivery(
        self,
        delivery: "CronDelivery",
        *,
        now: datetime,
        events: Optional[list[Event]] = None,
    ) -> Optional[Callable[[], Awaitable[None]]]:
        """Bind a pending reminder to a fresh reply_fn from the original platform; None if the target is offline.

        Awaiting the returned callable sends the reminder and raises if the platform rejects it. Calling the same
        callable again resumes from the failed chunk, because it keeps the reply_fn instance and the exact content.
        """
        if self._proactive_reply_fn is None:
            return _noop_reply

        source = str(delivery.source)
        conversation_id = str(delivery.conversation_id)
        request = IncomingRequest(
            request_id=str(delivery.id),
            conversation_id=conversation_id,
            mode=_parse_mode(str(delivery.mode) if delivery.mode else None),
            sender=Sender(
                user_id=str(delivery.sender_user_id),
                display_name=str(delivery.sender_display_name or "Scheduler"),
            ),
            source=source,
            features=_parse_features(str(delivery.features_json) if delivery.features_json else None),
            metadata={RequestMeta.OWNER: bool(delivery.is_owner), RequestMeta.SKIP_AUTO_TITLE: True},
            content="",
            reply_fn=_noop_reply,
        )

        reply_fn = self._proactive_reply_fn(request)
        if reply_fn is None:
            return None

        content = str(delivery.content)
        if bool(delivery.is_one_shot):
            scheduled_at = parse_timestamp(str(delivery.scheduled_at), timezone.utc)
            if (now - scheduled_at).total_seconds() > self._missed_threshold_s and not _has_late_notice(content):
                tz_name = str(delivery.timezone) if delivery.timezone else None
                content = _late_prefix(scheduled_at, tz_name) + content

        response = OutgoingResponse(
            request_id=str(delivery.id),
            conversation_id=conversation_id,
            source=source,
            content=content,
            events=list(events or ()),
        )

        async def send() -> None:
            res = reply_fn(response)
            if inspect.isawaitable(res):
                await res

        return send


def target_metadata_for_job(job: "CronJob") -> dict[str, Optional[str]]:
    source = _infer_source(job)
    if job.is_owner and source in _NO_PUSH_SOURCES:
        source = "websocket"  # 改送主人的桌面連線
    return {
        "conversation_id": str(job.target_conversation_id or f"cron:{job.id}"),
        "source": source,
        "mode": str(job.mode or ConversationMode.direct.value),
        "sender_user_id": str(job.sender_user_id or f"cron:{job.id}"),
        "sender_display_name": str(job.sender_display_name or "Scheduler"),
        "features_json": str(job.features_json or "[]"),
        "timezone_name": str(job.timezone) if job.timezone else None,
    }


async def _noop_reply(
    response: Optional[OutgoingResponse] = None,
    *,
    chunk: Optional[str] = None,
    event: Optional[Event] = None,
) -> None:
    del response, chunk, event

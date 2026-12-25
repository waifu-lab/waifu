import asyncio
import json
import re
import time
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Awaitable, Callable, List, Optional, Tuple, TypeVar

import httpx

from waifu.logger import logger
from waifu_types import DeliveryError, Event, EventName, OutgoingResponse, ReplyFn

try:
    import aiohttp as _aiohttp
except ImportError:  # pragma: no cover - optional discord extra
    _aiohttp = None  # type: ignore[assignment]

try:
    import discord as _discord
except ImportError:  # pragma: no cover - optional discord extra
    _discord = None  # type: ignore[assignment]

try:
    from telegram import error as _telegram_error
except ImportError:  # pragma: no cover - optional telegram extra
    _telegram_error = None  # type: ignore[assignment]

T = TypeVar("T")

DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_RETRY_DELAY = 0.5
MAX_RETRY_DELAY = 10.0

_FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_CJK_SENTENCE_RE = re.compile(r"[。！？；][」』”’）)】\]]*")
_ASCII_SENTENCE_RE = re.compile(r"[.!?;][\"'\)\]]*")


def approval_message(event: Event) -> str:
    data = event.data
    args = json.dumps(data["arguments"], ensure_ascii=False, separators=(",", ":"))
    summary = args if len(args) <= 500 else args[:500] + "…"
    return f"工具 {data['tool']} {summary}\n回覆 /approve {data['id']} 或 /deny {data['id']}"


def apply_stream_reset(buffer: List[str], event: Event) -> None:
    """stream_reset 事件：從已累積的 chunk 尾端丟棄中斷那一輪已送出的文字"""
    if event.event != EventName.STREAM_RESET:
        return
    text = "".join(buffer)
    buffer[:] = [text[: max(0, len(text) - int(event.data.get("discard", 0)))]]


def _is_closing_fence(line: str, fence_char: str, fence_len: int) -> bool:
    stripped = line.rstrip("\r\n")
    indent = len(stripped) - len(stripped.lstrip(" "))
    if indent > 3:
        return False
    rest = stripped[indent:]
    count = 0
    while count < len(rest) and rest[count] == fence_char:
        count += 1
    return count >= fence_len and rest[count:].strip(" \t") == ""


def _scan_fences(text: str) -> Tuple[List[Tuple[int, int]], Optional[Tuple[int, str, str, str, int]]]:
    """掃描文字內的圍欄程式碼區塊。

    回傳 (closed_blocks, open_fence)：
    - closed_blocks：每個已閉合區塊的 (start, end) 位移
    - open_fence：若結尾仍在未閉合區塊內，為 (start, open_line, closing_marker, fence_char, fence_len)
    """
    closed: List[Tuple[int, int]] = []
    open_state: Optional[Tuple[int, str, str, str, int]] = None
    pos = 0
    for line in text.splitlines(keepends=True):
        line_end = pos + len(line)
        if open_state is None:
            match = _FENCE_OPEN_RE.match(line.rstrip("\r\n"))
            if match is not None:
                marker, info = match.group(1), match.group(2)
                if not (marker[0] == "`" and "`" in info):
                    open_state = (pos, line.rstrip("\r\n"), marker, marker[0], len(marker))
        elif _is_closing_fence(line, open_state[3], open_state[4]):
            closed.append((open_state[0], line_end))
            open_state = None
        pos = line_end
    return closed, open_state


def _is_outside_blocks(index: int, blocks: List[Tuple[int, int]]) -> bool:
    return all(not (start < index < end) for start, end in blocks)


def _iter_preferred_splits(window: str, next_char: str, blocks: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """收集所有位於程式碼區塊外的理想切點（區塊結尾、段落換行、句尾標點）。"""
    limit = len(window)
    candidates: List[Tuple[int, int]] = []

    for _start, end in blocks:
        if 0 < end <= limit:
            candidates.append((end - 1 if window[end - 1] == "\n" else end, end))

    para_pos = window.find("\n\n")
    while para_pos != -1:
        if _is_outside_blocks(para_pos, blocks):
            next_start = para_pos + 2
            while next_start < limit and window[next_start] == "\n":
                next_start += 1
            candidates.append((para_pos, next_start))
        para_pos = window.find("\n\n", para_pos + 1)

    for match in _CJK_SENTENCE_RE.finditer(window):
        end = match.end()
        if _is_outside_blocks(end, blocks):
            candidates.append((end, end + 1 if end < limit and window[end] == "\n" else end))

    for match in _ASCII_SENTENCE_RE.finditer(window):
        end = match.end()
        following = window[end] if end < limit else next_char
        if _is_outside_blocks(end, blocks) and following in (" ", "\t", "\n", "\r", ""):
            candidates.append((end, end + 1 if end < limit and window[end] in (" ", "\t", "\n") else end))

    return candidates


def _find_split_outside_blocks(window: str, next_char: str, blocks: List[Tuple[int, int]]) -> Tuple[int, int]:
    """在 window 內尋找不切斷程式碼區塊的最佳切點，回傳 (chunk_end, next_start)。"""
    valid = [
        (cut_end, next_start)
        for cut_end, next_start in _iter_preferred_splits(window, next_char, blocks)
        if cut_end > 0 and window[:cut_end].strip()
    ]
    if valid:
        return max(valid, key=lambda pair: pair[0])

    # 次之：單一換行
    nl = window.rfind("\n")
    while nl > 0:
        if _is_outside_blocks(nl, blocks) and window[:nl].strip():
            return nl, nl + 1
        nl = window.rfind("\n", 0, nl)

    # 再次之：空白字元
    limit = len(window)
    for idx in range(limit - 1, 0, -1):
        if window[idx] in (" ", "\t") and _is_outside_blocks(idx, blocks) and window[:idx].strip():
            return idx, idx + 1

    # 單一超長無標點句子：硬切
    return limit, limit


def _split_oversized_code_block(
    remaining: str,
    limit: int,
    open_fence: Tuple[int, str, str, str, int],
) -> Tuple[str, str]:
    """切分從索引 0 開始且超過 limit 的程式碼區塊，並於跨段時補上開關圍欄。"""
    _start, _open_line, closing_marker, fence_char, fence_len = open_fence
    first_nl = remaining.find("\n")
    close_suffix = "\n" + closing_marker
    body_limit = limit - len(close_suffix)
    if first_nl == -1 or body_limit <= first_nl + 1:
        return remaining[:limit], remaining[limit:]

    open_prefix = remaining[: first_nl + 1]
    cut_nl = remaining.rfind("\n", first_nl + 1, body_limit + 1)
    if cut_nl > first_nl + 1:
        chunk = remaining[:cut_nl] + close_suffix
        tail = remaining[cut_nl + 1 :]
    else:
        chunk = remaining[:body_limit] + close_suffix
        tail = remaining[body_limit:]

    # 若剩餘文字緊接著就是原區塊的結束圍欄，直接消費掉避免產生空程式碼區塊
    tail_stripped = tail.lstrip("\r\n")
    first_tail_line = tail_stripped.splitlines(keepends=True)[0] if tail_stripped else ""
    if first_tail_line and _is_closing_fence(first_tail_line, fence_char, fence_len):
        after_close = tail_stripped[len(first_tail_line) :].lstrip("\r\n")
        return chunk, after_close

    return chunk, open_prefix + tail


def split_message(text: str, limit: int) -> List[str]:
    """將訊息依平台字數上限分段，優先在句尾切、不切斷程式碼區塊，超長區塊跨段補圍欄。"""
    if not text:
        return []
    if len(text) <= limit:
        return [text]

    chunks: List[str] = []
    remaining = text
    while remaining:
        if len(remaining) <= limit:
            if remaining.strip():
                chunks.append(remaining)
            break

        window = remaining[:limit]
        next_char = remaining[limit] if limit < len(remaining) else ""
        closed_blocks, open_fence = _scan_fences(window)

        if open_fence is not None:
            fence_start = open_fence[0]
            if fence_start > 0:
                before = remaining[:fence_start].rstrip("\r\n")
                if before.strip():
                    chunks.append(before)
                remaining = remaining[fence_start:]
                continue
            chunk, remaining = _split_oversized_code_block(remaining, limit, open_fence)
            chunks.append(chunk)
            continue

        cut_end, next_start = _find_split_outside_blocks(window, next_char, closed_blocks)
        chunks.append(window[:cut_end])
        if next_start == limit and next_char in (" ", "\t", "\n"):
            next_start += 1
        remaining = remaining[next_start:]

    return chunks


@dataclass(frozen=True)
class _ErrorKind:
    maybe_delivered: bool
    retryable_send: bool
    retryable_edit: bool


_DEFINITE_RETRYABLE = _ErrorKind(maybe_delivered=False, retryable_send=True, retryable_edit=True)
_DEFINITE_PERMANENT = _ErrorKind(maybe_delivered=False, retryable_send=False, retryable_edit=False)
_AMBIGUOUS = _ErrorKind(maybe_delivered=True, retryable_send=False, retryable_edit=True)


def _classify_httpx_error(exc: BaseException) -> Optional[_ErrorKind]:
    if isinstance(exc, (httpx.ConnectTimeout, httpx.PoolTimeout, httpx.ConnectError, httpx.ProxyError)):
        return _DEFINITE_RETRYABLE
    if isinstance(
        exc,
        (httpx.ReadTimeout, httpx.WriteTimeout, httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError),
    ):
        return _AMBIGUOUS
    return None


def _classify_aiohttp_error(exc: BaseException) -> Optional[_ErrorKind]:
    if _aiohttp is None:
        return None
    # ConnectionTimeoutError 繼承 ServerTimeoutError 與 TimeoutError，必須先判斷
    if isinstance(exc, (_aiohttp.ConnectionTimeoutError, _aiohttp.ClientConnectorError)):
        return _DEFINITE_RETRYABLE
    if isinstance(exc, (_aiohttp.SocketTimeoutError, _aiohttp.ServerTimeoutError, _aiohttp.ServerDisconnectedError)):
        return _AMBIGUOUS
    return None


def _classify_discord_error(exc: BaseException) -> Optional[_ErrorKind]:
    if _discord is None:
        return None
    if isinstance(exc, _discord.RateLimited):
        return _DEFINITE_RETRYABLE
    if isinstance(exc, _discord.HTTPException):
        if exc.status == 504:
            return _AMBIGUOUS
        if 400 <= exc.status < 500 and exc.status != 429:
            return _DEFINITE_PERMANENT
        return _DEFINITE_RETRYABLE
    return None


def _classify_telegram_error(exc: BaseException) -> Optional[_ErrorKind]:
    if _telegram_error is None:
        return None
    if isinstance(exc, _telegram_error.RetryAfter):
        return _DEFINITE_RETRYABLE
    if isinstance(
        exc,
        (
            _telegram_error.BadRequest,
            _telegram_error.Forbidden,
            _telegram_error.InvalidToken,
            _telegram_error.ChatMigrated,
            _telegram_error.Conflict,
        ),
    ):
        return _DEFINITE_PERMANENT
    if isinstance(exc, _telegram_error.TimedOut):
        # python-telegram-bot 會將 httpx.ConnectTimeout / PoolTimeout 也包成 TimedOut，依 __cause__ 區分
        if exc.__cause__ is not None:
            return _classify_error(exc.__cause__)
        return _AMBIGUOUS
    if isinstance(exc, _telegram_error.NetworkError):
        if exc.__cause__ is not None:
            return _classify_error(exc.__cause__)
        return _DEFINITE_RETRYABLE
    return None


def _classify_error(exc: BaseException) -> _ErrorKind:
    for classifier in (
        _classify_telegram_error,
        _classify_discord_error,
        _classify_aiohttp_error,
        _classify_httpx_error,
    ):
        result = classifier(exc)
        if result is not None:
            return result
    if isinstance(exc, ConnectionRefusedError):
        return _DEFINITE_RETRYABLE
    if isinstance(exc, TimeoutError):
        return _AMBIGUOUS
    if exc.__cause__ is not None:
        return _classify_error(exc.__cause__)
    return _DEFINITE_RETRYABLE


def _is_not_modified_error(exc: Exception) -> bool:
    return (
        _telegram_error is not None
        and isinstance(exc, _telegram_error.BadRequest)
        and "message is not modified" in str(exc).lower()
    )


def _retry_delay_for(exc: Exception, attempt: int, base_delay: float) -> float:
    retry_after = getattr(exc, "retry_after", None)
    if isinstance(retry_after, timedelta):
        return min(max(0.0, retry_after.total_seconds()), MAX_RETRY_DELAY)
    if isinstance(retry_after, (int, float)):
        return min(max(0.0, float(retry_after)), MAX_RETRY_DELAY)
    return min(base_delay * (2 ** (attempt - 1)), MAX_RETRY_DELAY)


async def call_with_retry(
    fn: Callable[[], Awaitable[T]],
    *,
    action: str,
    idempotent: bool = False,
    sent_chunks: int = 0,
    total_chunks: int = 0,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    retry_delay: float = DEFAULT_RETRY_DELAY,
    sleep: Optional[Callable[[float], Awaitable[Any]]] = None,
) -> T:
    sleep_fn = sleep or asyncio.sleep
    for attempt in range(1, max_attempts + 1):
        try:
            return await fn()
        except Exception as exc:
            if idempotent and attempt > 1 and _is_not_modified_error(exc):
                return None  # type: ignore[return-value]
            kind = _classify_error(exc)
            can_retry = kind.retryable_edit if idempotent else kind.retryable_send
            if not can_retry or attempt >= max_attempts:
                logger.exception("{} failed (attempt {}/{})", action, attempt, max_attempts)
                raise DeliveryError(
                    f"{action} failed: {exc}",
                    maybe_delivered=kind.maybe_delivered,
                    retryable=can_retry,
                    sent_chunks=sent_chunks,
                    total_chunks=total_chunks,
                ) from exc
            delay = _retry_delay_for(exc, attempt, retry_delay)
            logger.warning(
                "{} failed (attempt {}/{}), retrying in {:.2f}s: {}",
                action,
                attempt,
                max_attempts,
                delay,
                exc,
            )
            await sleep_fn(delay)
    raise AssertionError("unreachable")


class _ChunkedReply:
    def __init__(
        self,
        send_fn: Callable[[str], Awaitable[Any]],
        edit_fn: Callable[[Any, str], Awaitable[Any]],
        *,
        limit: int,
        platform: str,
        stream_edit: bool,
        edit_interval: float,
        max_attempts: int,
        retry_delay: float,
        clock: Callable[[], float],
        sleep: Optional[Callable[[float], Awaitable[Any]]],
    ) -> None:
        self._send_fn = send_fn
        self._edit_fn = edit_fn
        self._limit = limit
        self._platform = platform
        self._stream_edit = stream_edit
        self._edit_interval = edit_interval
        self._max_attempts = max_attempts
        self._retry_delay = retry_delay
        self._clock = clock
        self._sleep = sleep
        self._buffer: List[str] = []
        self._sent_messages: List[Any] = []
        self._sent_texts: List[str] = []
        self._last_edit: float = 0.0
        self._ambiguous_send_error: Optional[DeliveryError] = None

    async def _retry(
        self,
        fn: Callable[[], Awaitable[T]],
        action: str,
        *,
        idempotent: bool,
        sent_chunks: int = 0,
        total_chunks: int = 0,
    ) -> T:
        return await call_with_retry(
            fn,
            action=f"{self._platform} {action}",
            idempotent=idempotent,
            sent_chunks=sent_chunks,
            total_chunks=total_chunks,
            max_attempts=self._max_attempts,
            retry_delay=self._retry_delay,
            sleep=self._sleep,
        )

    async def _delete_extras(self, keep: int) -> None:
        for extra in self._sent_messages[keep:]:
            delete = getattr(extra, "delete", None)
            if callable(delete):
                try:
                    await delete()
                except Exception as exc:
                    logger.warning("{} delete extra message failed: {}", self._platform, exc)
        del self._sent_messages[keep:]
        del self._sent_texts[keep:]

    async def _send_chunk(self, chunk_text: str, total_chunks: int) -> None:
        try:
            msg = await self._retry(
                lambda t=chunk_text: self._send_fn(t),
                "send message",
                idempotent=False,
                sent_chunks=len(self._sent_messages),
                total_chunks=total_chunks,
            )
        except DeliveryError as exc:
            if exc.maybe_delivered:
                self._ambiguous_send_error = exc
            raise
        self._sent_messages.append(msg)
        self._sent_texts.append(chunk_text)

    async def _sync_chunks(self, chunks: List[str], *, is_final: bool) -> None:
        if self._ambiguous_send_error is not None:
            raise self._ambiguous_send_error
        total = len(chunks)
        for i, chunk_text in enumerate(chunks):
            if i < len(self._sent_messages):
                if self._sent_texts[i] == chunk_text:
                    continue
                msg = self._sent_messages[i]
                await self._retry(
                    lambda m=msg, t=chunk_text: self._edit_fn(m, t),
                    "edit message",
                    idempotent=True,
                    sent_chunks=len(self._sent_messages),
                    total_chunks=total,
                )
                self._sent_texts[i] = chunk_text
            else:
                await self._send_chunk(chunk_text, total)

        if is_final and len(chunks) < len(self._sent_messages):
            await self._delete_extras(len(chunks))

    async def _handle_event(self, event: Event) -> None:
        if event.event == EventName.APPROVAL_REQUESTED:
            parts = split_message(approval_message(event), self._limit)
            for idx, part in enumerate(parts):
                await self._retry(
                    lambda t=part: self._send_fn(t),
                    "send approval",
                    idempotent=False,
                    sent_chunks=idx,
                    total_chunks=len(parts),
                )
        else:
            apply_stream_reset(self._buffer, event)

    async def _handle_chunk(self, chunk: str) -> None:
        self._buffer.append(chunk)
        if not self._stream_edit or self._ambiguous_send_error is not None:
            return
        text = "".join(self._buffer)
        if not text.strip():
            return
        chunks = split_message(text, self._limit)
        now = self._clock()
        if (
            self._sent_messages
            and len(chunks) <= len(self._sent_messages)
            and now - self._last_edit < self._edit_interval
        ):
            return
        try:
            await self._sync_chunks(chunks, is_final=False)
            self._last_edit = now
        except DeliveryError as exc:
            logger.warning("{} stream delivery failed: {}", self._platform, exc)

    async def __call__(
        self,
        response: Optional[OutgoingResponse] = None,
        *,
        chunk: Optional[str] = None,
        event: Optional[Event] = None,
    ) -> None:
        if event is not None:
            await self._handle_event(event)
        elif chunk is not None:
            await self._handle_chunk(chunk)
        elif response is not None:
            if self._ambiguous_send_error is not None:
                raise self._ambiguous_send_error
            final = response.content or "".join(self._buffer)
            if final and final.strip():
                await self._sync_chunks(split_message(final, self._limit), is_final=True)


def make_chunked_reply_fn(
    send_fn: Callable[[str], Awaitable[Any]],
    edit_fn: Callable[[Any, str], Awaitable[Any]],
    *,
    limit: int,
    platform: str,
    stream_edit: bool = True,
    edit_interval: float = 1.0,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    retry_delay: float = DEFAULT_RETRY_DELAY,
    clock: Callable[[], float] = time.monotonic,
    sleep: Optional[Callable[[float], Awaitable[Any]]] = None,
) -> ReplyFn:
    """建立支援長訊息分段、串流節流換段與有限次重送的平台 reply_fn。"""
    return _ChunkedReply(
        send_fn,
        edit_fn,
        limit=limit,
        platform=platform,
        stream_edit=stream_edit,
        edit_interval=edit_interval,
        max_attempts=max_attempts,
        retry_delay=retry_delay,
        clock=clock,
        sleep=sleep,
    )

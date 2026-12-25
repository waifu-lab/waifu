import asyncio
import json
import re
import secrets
import time
from dataclasses import dataclass
from datetime import timedelta
from functools import partial
from typing import Any, Awaitable, Callable, List, Optional, Set, Tuple, TypeVar

from waifu.logger import logger
from waifu_types import DeliveryError, Event, EventName, OutgoingResponse, ReplyFn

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
class ErrorKind:
    maybe_delivered: bool
    retryable_send: bool
    retryable_edit: bool


DEFINITE_RETRYABLE = ErrorKind(maybe_delivered=False, retryable_send=True, retryable_edit=True)
DEFINITE_PERMANENT = ErrorKind(maybe_delivered=False, retryable_send=False, retryable_edit=False)
AMBIGUOUS = ErrorKind(maybe_delivered=True, retryable_send=False, retryable_edit=True)

ErrorClassifier = Callable[[BaseException], Optional[ErrorKind]]
"""各平台 adapter 提供的例外分類；不認得的例外回傳 None"""


def _classify_error(exc: BaseException, classify: ErrorClassifier) -> ErrorKind:
    kind = classify(exc)
    if kind is not None:
        return kind
    if isinstance(exc, ConnectionRefusedError):
        return DEFINITE_RETRYABLE
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return AMBIGUOUS
    if exc.__cause__ is not None:
        return _classify_error(exc.__cause__, classify)
    return DEFINITE_RETRYABLE


def _new_nonce() -> str:
    return secrets.token_hex(12)  # 24 字元；Discord 的 nonce 上限為 25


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
    classify: ErrorClassifier,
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
            kind = _classify_error(exc, classify)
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


SendFn = Callable[[str, str], Awaitable[Any]]
"""send(text, nonce)：同一段重送時 nonce 相同，不同段一定不同；平台不支援去重時忽略 nonce"""


class _ChunkedReply:
    def __init__(
        self,
        send_fn: SendFn,
        edit_fn: Callable[[Any, str], Awaitable[Any]],
        *,
        limit: int,
        platform: str,
        classify: ErrorClassifier,
        dedupes_by_nonce: bool,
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
        self._classify = classify
        self._dedupes_by_nonce = dedupes_by_nonce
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
        self._next_nonce = _new_nonce()  # 下一段新訊息的 nonce，送出成功後才換
        self._attempted_texts: Set[str] = set()  # 用 _next_nonce 嘗試送過的內容
        self._stream_retry_at: float = 0.0  # 串流送出失敗後，到這個時間前不再嘗試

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
            classify=self._classify,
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

    async def _edit_chunk(self, index: int, chunk_text: str, total_chunks: int) -> None:
        msg = self._sent_messages[index]
        await self._retry(
            lambda: self._edit_fn(msg, chunk_text),
            "edit message",
            idempotent=True,
            sent_chunks=len(self._sent_messages),
            total_chunks=total_chunks,
        )
        self._sent_texts[index] = chunk_text

    async def _send_chunk(self, chunk_text: str, total_chunks: int) -> None:
        self._attempted_texts.add(chunk_text)
        try:
            msg = await self._retry(
                lambda: self._send_fn(chunk_text, self._next_nonce),
                "send message",
                idempotent=False,
                sent_chunks=len(self._sent_messages),
                total_chunks=total_chunks,
            )
        except DeliveryError as exc:
            if exc.maybe_delivered:
                self._ambiguous_send_error = exc
            raise
        # 先前以同一個 nonce 送過不同內容時，平台可能回傳當時已建立的舊訊息，必須再編輯成最新內容
        maybe_stale = self._dedupes_by_nonce and len(self._attempted_texts) > 1
        self._next_nonce = _new_nonce()
        self._attempted_texts = set()
        self._sent_messages.append(msg)
        self._sent_texts.append("" if maybe_stale else chunk_text)
        if maybe_stale:
            await self._edit_chunk(len(self._sent_messages) - 1, chunk_text, total_chunks)

    async def _sync_chunks(self, chunks: List[str], *, is_final: bool) -> None:
        if self._ambiguous_send_error is not None:
            raise self._ambiguous_send_error
        total = len(chunks)
        for i, chunk_text in enumerate(chunks):
            if i < len(self._sent_messages):
                if self._sent_texts[i] == chunk_text:
                    continue
                await self._edit_chunk(i, chunk_text, total)
            else:
                await self._send_chunk(chunk_text, total)

        if is_final and len(chunks) < len(self._sent_messages):
            await self._delete_extras(len(chunks))

    async def _handle_event(self, event: Event) -> None:
        if event.event == EventName.APPROVAL_REQUESTED:
            parts = split_message(approval_message(event), self._limit)
            for idx, part in enumerate(parts):
                await self._retry(
                    partial(self._send_fn, part, _new_nonce()),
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
        if now < self._stream_retry_at:
            return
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
            if exc.retryable:
                self._stream_retry_at = self._clock() + self._edit_interval
            else:
                self._stream_edit = False  # 永久錯誤：串流期間不再嘗試，留給最終回覆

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
    send_fn: SendFn,
    edit_fn: Callable[[Any, str], Awaitable[Any]],
    *,
    limit: int,
    platform: str,
    classify: ErrorClassifier,
    dedupes_by_nonce: bool = False,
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
        classify=classify,
        dedupes_by_nonce=dedupes_by_nonce,
        stream_edit=stream_edit,
        edit_interval=edit_interval,
        max_attempts=max_attempts,
        retry_delay=retry_delay,
        clock=clock,
        sleep=sleep,
    )

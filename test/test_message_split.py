from unittest.mock import AsyncMock

import pytest

from waifu_types import ConversationMode, IncomingRequest, OutgoingResponse, Sender


class _FakeDiscordMessage:
    def __init__(self, content: str, limit: int, history: list[tuple[str, str]]) -> None:
        self.content = content
        self._limit = limit
        self._history = history
        self.edit_count = 0

    async def edit(self, *, content: str) -> None:
        if len(content) > self._limit:
            raise ValueError(f"Discord 400: content length {len(content)} > {self._limit}")
        self.content = content
        self.edit_count += 1
        self._history.append(("edit", content))


class _FakeDiscordChannel:
    def __init__(self, limit: int = 2000) -> None:
        self.limit = limit
        self.messages: list[_FakeDiscordMessage] = []
        self.history: list[tuple[str, str]] = []

    async def send(self, content: str, *, nonce: str) -> _FakeDiscordMessage:
        del nonce
        if len(content) > self.limit:
            raise ValueError(f"Discord 400: content length {len(content)} > {self.limit}")
        msg = _FakeDiscordMessage(content, self.limit, self.history)
        self.messages.append(msg)
        self.history.append(("send", content))
        return msg


class _FakeTelegramMessage:
    def __init__(self, text: str, limit: int, history: list[tuple[str, str]]) -> None:
        self.text = text
        self._limit = limit
        self._history = history
        self.edit_count = 0

    async def edit_text(self, text: str) -> None:
        if len(text) > self._limit:
            raise ValueError(f"Telegram 400: text length {len(text)} > {self._limit}")
        if text == self.text:
            raise ValueError("Telegram 400: Message is not modified")
        self.text = text
        self.edit_count += 1
        self._history.append(("edit", text))


class _FakeTelegramChat:
    def __init__(self, limit: int = 4096) -> None:
        self.limit = limit
        self.messages: list[_FakeTelegramMessage] = []
        self.history: list[tuple[str, str]] = []

    async def send_message(self, text: str) -> _FakeTelegramMessage:
        if len(text) > self.limit:
            raise ValueError(f"Telegram 400: text length {len(text)} > {self.limit}")
        msg = _FakeTelegramMessage(text, self.limit, self.history)
        self.messages.append(msg)
        self.history.append(("send", text))
        return msg


def _response(content: str, source: str = "discord") -> OutgoingResponse:
    return OutgoingResponse(request_id="r1", conversation_id="c1", source=source, content=content)


def _strip_code_fences(chunks: list[str]) -> str:
    lines: list[str] = []
    for chunk in chunks:
        for line in chunk.splitlines():
            if line.startswith("```") or line.startswith("~~~"):
                continue
            lines.append(line)
    return "\n".join(lines)


@pytest.mark.unit
def test_split_short_message_unchanged():
    from waifu.gateway.adapters._stream import split_message

    assert split_message("", 2000) == []
    assert split_message("你好世界。", 2000) == ["你好世界。"]


@pytest.mark.unit
def test_split_at_sentence_boundaries_cjk_and_english():
    from waifu.gateway.adapters._stream import split_message

    cjk = "".join(f"這是第{i}句話，內容很完整。" for i in range(60))
    chunks = split_message(cjk, 200)
    assert len(chunks) > 1
    assert all(0 < len(c) <= 200 for c in chunks)
    assert all(c.endswith("。") for c in chunks)
    assert "".join(chunks) == cjk

    eng = "Visit https://example.com and check 3.14 now. " + " ".join(
        f"Sentence number {i} ends cleanly." for i in range(40)
    )
    eng_chunks = split_message(eng, 180)
    assert len(eng_chunks) > 1
    assert all(0 < len(c) <= 180 for c in eng_chunks)
    assert all(c.endswith(".") for c in eng_chunks)
    assert "https://example.com" in eng_chunks[0]
    assert "3.14" in eng_chunks[0]
    assert " ".join(eng_chunks) == eng


@pytest.mark.unit
def test_split_preserves_code_block_by_breaking_before_fence():
    from waifu.gateway.adapters._stream import split_message

    prose = "這是一段說明文字。" * 15  # 135 chars
    code = "```python\n" + "\n".join(f"x_{i} = {i}" for i in range(10)) + "\n```"  # ~100 chars
    text = f"{prose}\n{code}"

    chunks = split_message(text, 180)
    assert len(chunks) == 2
    assert all(len(c) <= 180 for c in chunks)
    assert chunks[0] == prose
    assert chunks[1] == code


@pytest.mark.unit
def test_split_oversized_code_block_closes_and_reopens_fence():
    from waifu.gateway.adapters._stream import split_message

    body_lines = [f"print('line {i:03d} value')" for i in range(30)]
    text = "```python\n" + "\n".join(body_lines) + "\n```"

    chunks = split_message(text, 150)
    assert len(chunks) > 2
    for chunk in chunks:
        assert 0 < len(chunk) <= 150
        assert chunk.startswith("```python\n")
        assert chunk.endswith("\n```")
    assert _strip_code_fences(chunks) == "\n".join(body_lines)


@pytest.mark.unit
def test_split_oversized_tilde_code_block():
    from waifu.gateway.adapters._stream import split_message

    body_lines = [f"item_{i} = {i * 2}" for i in range(25)]
    text = "~~~toml\n" + "\n".join(body_lines) + "\n~~~"

    chunks = split_message(text, 120)
    assert len(chunks) > 2
    for chunk in chunks:
        assert 0 < len(chunk) <= 120
        assert chunk.startswith("~~~toml\n")
        assert chunk.endswith("\n~~~")
    assert _strip_code_fences(chunks) == "\n".join(body_lines)


@pytest.mark.unit
def test_split_single_oversized_sentence_and_oversized_code_line():
    from waifu.gateway.adapters._stream import split_message

    unbreakable = "字" * 5000
    chunks = split_message(unbreakable, 2000)
    assert [len(c) for c in chunks] == [2000, 2000, 1000]
    assert "".join(chunks) == unbreakable

    huge_code_line = "a" * 500
    code = f"```txt\n{huge_code_line}\n```"
    code_chunks = split_message(code, 120)
    assert len(code_chunks) > 4
    for chunk in code_chunks:
        assert 0 < len(chunk) <= 120
        assert chunk.startswith("```txt\n")
        assert chunk.endswith("\n```")
    assert _strip_code_fences(code_chunks).replace("\n", "") == huge_code_line


@pytest.mark.offline
async def test_discord_5000_chars_streaming_delivers_all_in_order_and_throttles():
    from waifu.gateway.adapters.discord import _make_discord_channel_reply_fn

    channel = _FakeDiscordChannel(limit=2000)
    now = 0.0

    def clock() -> float:
        return now

    reply_fn = _make_discord_channel_reply_fn(channel, stream_edit=True, edit_interval=1.0, clock=clock)

    sentences = [f"第{i:03d}句測試內容用來驗證分段與順序正確性。" for i in range(250)]
    full_text = "".join(sentences)
    assert len(full_text) > 5000

    for s in sentences:
        now += 0.01  # 250 chunks in 2.5s — must throttle edits instead of 250 calls
        await reply_fn(chunk=s)
    await reply_fn(_response(full_text, source="discord"))

    delivered = [m.content for m in channel.messages]
    assert len(delivered) >= 3
    assert all(0 < len(c) <= 2000 for c in delivered)
    assert "".join(delivered) == full_text
    total_edits = sum(m.edit_count for m in channel.messages)
    assert total_edits < 20


@pytest.mark.offline
async def test_telegram_5000_chars_streaming_delivers_all_in_order():
    from waifu.gateway.adapters.telegram import _make_telegram_sender_reply_fn

    chat = _FakeTelegramChat(limit=4096)
    now = 0.0

    def clock() -> float:
        return now

    reply_fn = _make_telegram_sender_reply_fn(chat.send_message, stream_edit=True, edit_interval=1.5, clock=clock)

    sentences = [f"第{i:03d}句測試內容用來驗證分段與順序正確性。" for i in range(250)]
    full_text = "".join(sentences)
    assert len(full_text) > 5000

    for s in sentences:
        now += 0.01
        await reply_fn(chunk=s)
    await reply_fn(_response(full_text, source="telegram"))

    delivered = [m.text for m in chat.messages]
    assert len(delivered) >= 2
    assert all(0 < len(c) <= 4096 for c in delivered)
    assert "".join(delivered) == full_text


@pytest.mark.unit
async def test_discord_streaming_throttles_then_flushes_final_content():
    from waifu.gateway.adapters.discord import _make_discord_channel_reply_fn

    channel = _FakeDiscordChannel(limit=2000)
    now = 0.0
    reply_fn = _make_discord_channel_reply_fn(channel, stream_edit=True, edit_interval=1.0, clock=lambda: now)

    await reply_fn(chunk="你好")
    now = 0.1
    await reply_fn(chunk="，這是")
    now = 0.2
    await reply_fn(chunk="最後的內容。")

    # Within edit_interval: only the initial send happened so far
    assert len(channel.messages) == 1
    assert channel.messages[0].content == "你好"
    assert channel.messages[0].edit_count == 0

    await reply_fn(_response("你好，這是最後的內容。", source="discord"))
    assert channel.messages[0].content == "你好，這是最後的內容。"
    assert channel.messages[0].edit_count == 1


@pytest.mark.unit
async def test_discord_interaction_splits_long_response():
    from waifu.gateway.adapters.discord import _make_discord_interaction_reply_fn

    interaction = AsyncMock()
    interaction.response.is_done = lambda: True

    reply_fn = _make_discord_interaction_reply_fn(interaction)
    text = "這是一段很長的指令回應。" * 250  # 3000 chars
    await reply_fn(_response(text, source="discord"))

    interaction.edit_original_response.assert_awaited_once()
    first = interaction.edit_original_response.await_args.kwargs["content"]
    followups = [call.args[0] for call in interaction.followup.send.await_args_list]
    parts = [first, *followups]
    assert len(parts) >= 2
    assert all(0 < len(p) <= 2000 for p in parts)
    assert "".join(parts) == text


@pytest.mark.unit
async def test_discord_and_telegram_retry_transient_failure_then_succeed():
    from waifu.gateway.adapters.discord import _make_discord_channel_reply_fn
    from waifu.gateway.adapters.telegram import _make_telegram_sender_reply_fn

    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    dc_attempts = 0
    dc_channel = _FakeDiscordChannel(limit=2000)
    orig_dc_send = dc_channel.send

    async def flaky_dc_send(content: str, *, nonce: str):
        nonlocal dc_attempts
        dc_attempts += 1
        if dc_attempts < 3:
            raise RuntimeError("transient discord error")
        return await orig_dc_send(content, nonce=nonce)

    dc_channel.send = flaky_dc_send  # type: ignore[method-assign]
    dc_reply = _make_discord_channel_reply_fn(dc_channel, stream_edit=False, max_attempts=3, sleep=fake_sleep)
    await dc_reply(_response("提醒：吃藥", source="discord"))
    assert dc_attempts == 3
    assert [m.content for m in dc_channel.messages] == ["提醒：吃藥"]

    tg_attempts = 0
    tg_chat = _FakeTelegramChat(limit=4096)

    async def flaky_tg_send(text: str):
        nonlocal tg_attempts
        tg_attempts += 1
        if tg_attempts < 3:
            raise RuntimeError("transient telegram error")
        return await tg_chat.send_message(text)

    tg_reply = _make_telegram_sender_reply_fn(flaky_tg_send, stream_edit=False, max_attempts=3, sleep=fake_sleep)
    await tg_reply(_response("提醒：吃藥", source="telegram"))
    assert tg_attempts == 3
    assert [m.text for m in tg_chat.messages] == ["提醒：吃藥"]
    assert len(sleeps) == 4


@pytest.mark.unit
async def test_proactive_reply_fn_raises_after_exhausting_retries_on_both_platforms():
    pytest.importorskip("discord", reason="discord.py not installed")
    pytest.importorskip("telegram", reason="python-telegram-bot not installed")
    from waifu.gateway.adapters.discord import DiscordAdapter
    from waifu.gateway.adapters.telegram import TelegramAdapter

    async def noop_sleep(_delay: float) -> None:
        pass

    dc_channel = AsyncMock()
    dc_channel.send = AsyncMock(side_effect=RuntimeError("discord down"))
    dc_adapter = DiscordAdapter(token="fake")
    dc_adapter._channels["discord:dm:1"] = dc_channel
    dc_req = IncomingRequest(
        conversation_id="discord:dm:1",
        mode=ConversationMode.direct,
        sender=Sender(user_id="discord:user:1", display_name="U"),
        source="discord",
        content="hi",
        reply_fn=lambda *_a, **_kw: None,
    )
    dc_reply = dc_adapter.proactive_reply_fn(dc_req)
    assert dc_reply is not None

    tg_chat = AsyncMock()
    tg_chat.send_message = AsyncMock(side_effect=RuntimeError("telegram down"))
    tg_adapter = TelegramAdapter(token="fake")
    tg_adapter._chats["telegram:chat:1"] = tg_chat
    tg_req = IncomingRequest(
        conversation_id="telegram:chat:1",
        mode=ConversationMode.direct,
        sender=Sender(user_id="telegram:user:1", display_name="U"),
        source="telegram",
        content="hi",
        reply_fn=lambda *_a, **_kw: None,
    )
    tg_reply = tg_adapter.proactive_reply_fn(tg_req)
    assert tg_reply is not None

    from unittest.mock import patch

    with patch("waifu.gateway.adapters._stream.asyncio.sleep", noop_sleep):
        from waifu_types import DeliveryError

        with pytest.raises(DeliveryError) as dc_exc:
            await dc_reply(_response("提醒內容", source="discord"))
        assert dc_exc.value.maybe_delivered is False
        assert isinstance(dc_exc.value.__cause__, RuntimeError)
        assert dc_channel.send.await_count == 3

        with pytest.raises(DeliveryError) as tg_exc:
            await tg_reply(_response("提醒內容", source="telegram"))
        assert tg_exc.value.maybe_delivered is False
        assert isinstance(tg_exc.value.__cause__, RuntimeError)
        assert tg_chat.send_message.await_count == 3


@pytest.mark.unit
def test_split_unclosed_code_block_and_trailing_prose():
    from waifu.gateway.adapters._stream import split_message

    unclosed = "```python\n" + "\n".join(f"v_{i} = {i}" for i in range(30))
    chunks = split_message(unclosed, 120)
    assert len(chunks) > 2
    assert all(0 < len(c) <= 120 for c in chunks)
    for chunk in chunks[:-1]:
        assert chunk.startswith("```python\n")
        assert chunk.endswith("\n```")
    assert chunks[-1].startswith("```python\n")
    assert _strip_code_fences(chunks) == "\n".join(f"v_{i} = {i}" for i in range(30))

    code = "```js\nconst a = 1;\nconst b = 2;\n```"
    prose = "這是後面的說明。" * 25
    mixed = f"開頭。\n{code}\n{prose}"
    mixed_chunks = split_message(mixed, 120)
    assert all(0 < len(c) <= 120 for c in mixed_chunks)
    assert code in mixed_chunks[0]


@pytest.mark.unit
async def test_retry_respects_retry_after_and_caps_delay():
    from datetime import timedelta

    from waifu.gateway.adapters._stream import MAX_RETRY_DELAY, call_with_retry

    class _RateLimitError(Exception):
        def __init__(self, retry_after):
            super().__init__("rate limited")
            self.retry_after = retry_after

    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    calls = 0

    async def flaky() -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _RateLimitError(timedelta(seconds=2.5))
        if calls == 2:
            raise _RateLimitError(999.0)
        return "ok"

    assert (
        await call_with_retry(flaky, action="test", classify=lambda _exc: None, max_attempts=3, sleep=fake_sleep)
        == "ok"
    )
    assert sleeps == [2.5, MAX_RETRY_DELAY]


@pytest.mark.unit
async def test_streaming_edit_failure_recovers_on_final_response():
    from waifu.gateway.adapters.telegram import _make_telegram_sender_reply_fn

    chat = _FakeTelegramChat(limit=4096)
    now = 0.0
    fail_edits = True

    async def send_with_flaky_edit(text: str):
        msg = await chat.send_message(text)
        orig_edit = msg.edit_text

        async def flaky_edit(new_text: str) -> None:
            if fail_edits:
                raise RuntimeError("temporary edit failure")
            await orig_edit(new_text)

        msg.edit_text = flaky_edit  # type: ignore[method-assign]
        return msg

    async def noop_sleep(_delay: float) -> None:
        pass

    reply_fn = _make_telegram_sender_reply_fn(
        send_with_flaky_edit,
        stream_edit=True,
        edit_interval=1.0,
        max_attempts=2,
        clock=lambda: now,
        sleep=noop_sleep,
    )

    await reply_fn(chunk="第一段。")
    now = 2.0
    # Streaming edit fails after retries, but must not abort generation
    await reply_fn(chunk="第二段。")
    assert chat.messages[0].text == "第一段。"

    fail_edits = False
    await reply_fn(_response("第一段。第二段。", source="telegram"))
    assert chat.messages[0].text == "第一段。第二段。"


@pytest.mark.unit
async def test_stream_reset_reconciles_final_response():
    from waifu.gateway.adapters.discord import _make_discord_channel_reply_fn
    from waifu_types import Event, EventName

    channel = _FakeDiscordChannel(limit=2000)
    now = 0.0
    reply_fn = _make_discord_channel_reply_fn(channel, stream_edit=True, edit_interval=1.0, clock=lambda: now)

    await reply_fn(chunk="草稿內容")
    await reply_fn(event=Event(event=EventName.STREAM_RESET, data={"discard": 4}))
    now = 2.0
    await reply_fn(chunk="正式回覆。")
    await reply_fn(_response("正式回覆。", source="discord"))
    assert [m.content for m in channel.messages] == ["正式回覆。"]


@pytest.mark.unit
async def test_send_does_not_retry_on_timed_out_to_avoid_duplicates():
    import aiohttp
    import httpx
    from telegram.error import TimedOut

    from waifu.gateway.adapters.discord import _make_discord_channel_reply_fn
    from waifu.gateway.adapters.telegram import _make_telegram_sender_reply_fn
    from waifu_types import DeliveryError

    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    # Telegram send_message TimedOut caused by ReadTimeout: may already be delivered, must NOT retry
    read_timed_out = TimedOut("Timed out")
    read_timed_out.__cause__ = httpx.ReadTimeout("read timed out")
    tg_send = AsyncMock(side_effect=read_timed_out)
    tg_reply = _make_telegram_sender_reply_fn(tg_send, stream_edit=False, max_attempts=3, sleep=fake_sleep)
    with pytest.raises(DeliveryError) as tg_err:
        await tg_reply(_response("提醒吃藥", source="telegram"))
    assert tg_err.value.maybe_delivered is True
    assert tg_err.value.retryable is False
    assert tg_err.value.__cause__ is read_timed_out
    assert tg_send.await_count == 1

    # Discord channel.send read timeout: must NOT retry
    dc_channel = AsyncMock()
    dc_channel.send = AsyncMock(side_effect=aiohttp.SocketTimeoutError("read timed out"))
    dc_reply = _make_discord_channel_reply_fn(dc_channel, stream_edit=False, max_attempts=3, sleep=fake_sleep)
    with pytest.raises(DeliveryError) as dc_err:
        await dc_reply(_response("提醒吃藥", source="discord"))
    assert dc_err.value.maybe_delivered is True
    assert dc_err.value.retryable is False
    assert isinstance(dc_err.value.__cause__, aiohttp.SocketTimeoutError)
    assert dc_channel.send.await_count == 1
    assert sleeps == []

    # Pre-send ConnectTimeout: request never sent, safe to retry
    attempts = 0
    ok_chat = _FakeTelegramChat(limit=4096)

    async def connect_flaky_send(text: str):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ConnectTimeout("connect timed out")
        return await ok_chat.send_message(text)

    ok_reply = _make_telegram_sender_reply_fn(connect_flaky_send, stream_edit=False, max_attempts=3, sleep=fake_sleep)
    await ok_reply(_response("提醒吃藥", source="telegram"))
    assert attempts == 2
    assert [m.text for m in ok_chat.messages] == ["提醒吃藥"]


@pytest.mark.unit
async def test_ptb_wrapped_timeouts_and_network_errors_use_real_cause():
    import httpx
    from telegram.error import NetworkError, TimedOut

    from waifu.gateway.adapters.telegram import _make_telegram_sender_reply_fn
    from waifu_types import DeliveryError

    async def noop_sleep(_delay: float) -> None:
        pass

    # PTB wraps httpx.ConnectTimeout and httpx.PoolTimeout in TimedOut via `from err` -> safe to retry
    for cause in (httpx.ConnectTimeout("connect"), httpx.PoolTimeout("pool")):
        chat = _FakeTelegramChat(limit=4096)
        attempts = 0

        async def flaky_send(text: str, _cause=cause, _chat=chat):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                try:
                    raise _cause
                except httpx.TimeoutException as err:
                    raise TimedOut("Timed out") from err
            return await _chat.send_message(text)

        reply = _make_telegram_sender_reply_fn(flaky_send, stream_edit=False, max_attempts=3, sleep=noop_sleep)
        await reply(_response("測試重送", source="telegram"))
        assert attempts == 2
        assert [m.text for m in chat.messages] == ["測試重送"]

    # PTB wraps httpx.WriteTimeout in TimedOut -> ambiguous, must NOT retry
    write_err = TimedOut("Timed out")
    write_err.__cause__ = httpx.WriteTimeout("write")
    write_send = AsyncMock(side_effect=write_err)
    write_reply = _make_telegram_sender_reply_fn(write_send, stream_edit=False, max_attempts=3, sleep=noop_sleep)
    with pytest.raises(DeliveryError) as exc_info:
        await write_reply(_response("不要重複", source="telegram"))
    assert exc_info.value.maybe_delivered is True
    assert write_send.await_count == 1

    # PTB wraps httpx.ConnectError in NetworkError -> safe to retry
    net_chat = _FakeTelegramChat(limit=4096)
    net_attempts = 0

    async def connect_err_send(text: str):
        nonlocal net_attempts
        net_attempts += 1
        if net_attempts == 1:
            try:
                raise httpx.ConnectError("connection refused")
            except httpx.HTTPError as err:
                raise NetworkError(f"httpx.ConnectError: {err}") from err
        return await net_chat.send_message(text)

    net_reply = _make_telegram_sender_reply_fn(connect_err_send, stream_edit=False, max_attempts=3, sleep=noop_sleep)
    await net_reply(_response("連線重送", source="telegram"))
    assert net_attempts == 2

    # PTB wraps httpx.ReadError in NetworkError -> ambiguous, must NOT retry
    read_net_err = NetworkError("httpx.ReadError: reset")
    read_net_err.__cause__ = httpx.ReadError("reset")
    read_net_send = AsyncMock(side_effect=read_net_err)
    read_net_reply = _make_telegram_sender_reply_fn(read_net_send, stream_edit=False, max_attempts=3, sleep=noop_sleep)
    with pytest.raises(DeliveryError) as net_exc:
        await read_net_reply(_response("不要重複", source="telegram"))
    assert net_exc.value.maybe_delivered is True
    assert read_net_send.await_count == 1


@pytest.mark.unit
async def test_aiohttp_and_discord_real_exceptions_classification():
    from types import SimpleNamespace

    import aiohttp
    import discord

    from waifu.gateway.adapters.discord import _make_discord_channel_reply_fn
    from waifu_types import DeliveryError

    async def noop_sleep(_delay: float) -> None:
        pass

    # aiohttp.ConnectionTimeoutError inherits ServerTimeoutError & TimeoutError,
    # but happens BEFORE sending the request -> MUST retry!
    dc_channel = _FakeDiscordChannel(limit=2000)
    orig_send = dc_channel.send
    attempts = 0

    async def conn_timeout_send(content: str, *, nonce: str):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise aiohttp.ConnectionTimeoutError("connect timed out")
        return await orig_send(content, nonce=nonce)

    dc_channel.send = conn_timeout_send  # type: ignore[method-assign]
    reply = _make_discord_channel_reply_fn(dc_channel, stream_edit=False, max_attempts=3, sleep=noop_sleep)
    await reply(_response("連線逾時後重送成功", source="discord"))
    assert attempts == 2
    assert [m.content for m in dc_channel.messages] == ["連線逾時後重送成功"]

    # aiohttp.SocketTimeoutError / ServerTimeoutError -> ambiguous, must NOT retry
    for exc in (aiohttp.SocketTimeoutError("socket read"), aiohttp.ServerTimeoutError("server timeout")):
        ch = AsyncMock()
        ch.send = AsyncMock(side_effect=exc)
        r = _make_discord_channel_reply_fn(ch, stream_edit=False, max_attempts=3, sleep=noop_sleep)
        with pytest.raises(DeliveryError) as err:
            await r(_response("不要重複", source="discord"))
        assert err.value.maybe_delivered is True
        assert err.value.retryable is False
        assert ch.send.await_count == 1

    # discord.RateLimited -> retries and succeeds
    rl_channel = _FakeDiscordChannel(limit=2000)
    orig_rl_send = rl_channel.send
    rl_attempts = 0

    async def rate_limited_send(content: str, *, nonce: str):
        nonlocal rl_attempts
        rl_attempts += 1
        if rl_attempts == 1:
            raise discord.RateLimited(0.1)
        return await orig_rl_send(content, nonce=nonce)

    rl_channel.send = rate_limited_send  # type: ignore[method-assign]
    rl_reply = _make_discord_channel_reply_fn(rl_channel, stream_edit=False, max_attempts=3, sleep=noop_sleep)
    await rl_reply(_response("限流後重送", source="discord"))
    assert rl_attempts == 2

    # Real discord.Forbidden / discord.NotFound -> permanent, must NOT retry
    for status, exc_cls in ((403, discord.Forbidden), (404, discord.NotFound)):
        resp = SimpleNamespace(status=status, reason="err")
        ch = AsyncMock()
        ch.send = AsyncMock(side_effect=exc_cls(resp, "denied"))
        r = _make_discord_channel_reply_fn(ch, stream_edit=False, max_attempts=3, sleep=noop_sleep)
        with pytest.raises(DeliveryError) as err:
            await r(_response("hello", source="discord"))
        assert err.value.maybe_delivered is False
        assert err.value.retryable is False
        assert ch.send.await_count == 1

    # Real discord.DiscordServerError 503 retries; 504 is ambiguous and does NOT retry on send
    s503_ch = _FakeDiscordChannel(limit=2000)
    orig_503 = s503_ch.send
    s503_attempts = 0

    async def flaky_503(content: str, *, nonce: str):
        nonlocal s503_attempts
        s503_attempts += 1
        if s503_attempts == 1:
            raise discord.DiscordServerError(SimpleNamespace(status=503, reason="Service Unavailable"), "busy")
        return await orig_503(content, nonce=nonce)

    s503_ch.send = flaky_503  # type: ignore[method-assign]
    s503_reply = _make_discord_channel_reply_fn(s503_ch, stream_edit=False, max_attempts=3, sleep=noop_sleep)
    await s503_reply(_response("503重試", source="discord"))
    assert s503_attempts == 2

    s504_ch = AsyncMock()
    s504_ch.send = AsyncMock(
        side_effect=discord.DiscordServerError(SimpleNamespace(status=504, reason="Gateway Timeout"), "timeout")
    )
    s504_reply = _make_discord_channel_reply_fn(s504_ch, stream_edit=False, max_attempts=3, sleep=noop_sleep)
    with pytest.raises(DeliveryError) as err_504:
        await s504_reply(_response("504不重送", source="discord"))
    assert err_504.value.maybe_delivered is True
    assert s504_ch.send.await_count == 1


@pytest.mark.unit
async def test_stream_edit_timed_out_on_first_chunk_does_not_duplicate_on_final():
    import aiohttp
    import httpx
    from telegram.error import TimedOut

    from waifu.gateway.adapters.discord import _make_discord_channel_reply_fn
    from waifu.gateway.adapters.telegram import _make_telegram_sender_reply_fn
    from waifu_types import DeliveryError

    async def noop_sleep(_delay: float) -> None:
        pass

    # Telegram: chunk 1 send times out (may already be delivered as "你好") -> final response must NOT re-send
    tg_timeout = TimedOut("Timed out")
    tg_timeout.__cause__ = httpx.ReadTimeout("read")
    tg_send = AsyncMock(side_effect=tg_timeout)
    tg_reply = _make_telegram_sender_reply_fn(
        tg_send, stream_edit=True, edit_interval=1.0, clock=lambda: 0.0, sleep=noop_sleep
    )
    await tg_reply(chunk="你好")
    assert tg_send.await_count == 1
    with pytest.raises(DeliveryError) as tg_err:
        await tg_reply(_response("你好", source="telegram"))
    assert tg_err.value.maybe_delivered is True
    assert tg_send.await_count == 1

    # Discord: chunk 1 send hits SocketTimeoutError -> final response must NOT re-send
    dc_channel = AsyncMock()
    dc_channel.send = AsyncMock(side_effect=aiohttp.SocketTimeoutError("read"))
    dc_reply = _make_discord_channel_reply_fn(
        dc_channel, stream_edit=True, edit_interval=1.0, clock=lambda: 0.0, sleep=noop_sleep
    )
    await dc_reply(chunk="你好")
    assert dc_channel.send.await_count == 1
    with pytest.raises(DeliveryError) as dc_err:
        await dc_reply(_response("你好", source="discord"))
    assert dc_err.value.maybe_delivered is True
    assert dc_channel.send.await_count == 1


@pytest.mark.unit
async def test_discord_interaction_resumes_from_failed_chunk_without_duplicates():
    import aiohttp

    from waifu.gateway.adapters.discord import _make_discord_interaction_reply_fn
    from waifu_types import DeliveryError

    async def noop_sleep(_delay: float) -> None:
        pass

    interaction = AsyncMock()
    interaction.response.is_done = lambda: True

    followup_sent: list[str] = []
    fail_chunk3 = True

    async def flaky_followup(content: str) -> None:
        nonlocal fail_chunk3
        if len(followup_sent) == 1 and fail_chunk3:
            raise aiohttp.ConnectionTimeoutError("connect timeout on chunk 3")
        followup_sent.append(content)

    interaction.followup.send = AsyncMock(side_effect=flaky_followup)
    reply_fn = _make_discord_interaction_reply_fn(interaction, max_attempts=2, sleep=noop_sleep)

    text = "這是一段三段式測試回覆。" * 400  # 4800 chars -> 3 Discord chunks
    with pytest.raises(DeliveryError) as err:
        await reply_fn(_response(text, source="discord"))
    assert err.value.maybe_delivered is False
    assert err.value.retryable is True
    assert err.value.sent_chunks == 2
    assert err.value.total_chunks == 3
    assert interaction.edit_original_response.await_count == 1
    assert len(followup_sent) == 1

    # Retry on the same reply_fn instance: must NOT re-send chunk 1 or chunk 2, only chunk 3!
    fail_chunk3 = False
    await reply_fn(_response(text, source="discord"))
    assert interaction.edit_original_response.await_count == 1
    first = interaction.edit_original_response.await_args.kwargs["content"]
    assert len(followup_sent) == 2
    assert "".join([first, *followup_sent]) == text

    # Ambiguous timeout on chunk 3 must NOT retry or re-send chunk 3 on subsequent call
    interaction2 = AsyncMock()
    interaction2.response.is_done = lambda: True
    sent2: list[str] = []

    async def timeout_on_chunk3(content: str) -> None:
        if len(sent2) == 1:
            raise aiohttp.SocketTimeoutError("read timed out on chunk 3")
        sent2.append(content)

    interaction2.followup.send = AsyncMock(side_effect=timeout_on_chunk3)
    reply_fn2 = _make_discord_interaction_reply_fn(interaction2, max_attempts=3, sleep=noop_sleep)
    with pytest.raises(DeliveryError) as err2:
        await reply_fn2(_response(text, source="discord"))
    assert err2.value.maybe_delivered is True
    assert err2.value.retryable is False
    assert err2.value.sent_chunks == 2
    assert err2.value.total_chunks == 3
    assert interaction2.followup.send.await_count == 2
    with pytest.raises(DeliveryError) as err2_again:
        await reply_fn2(_response(text, source="discord"))
    assert err2_again.value.maybe_delivered is True
    assert interaction2.followup.send.await_count == 2


@pytest.mark.unit
async def test_proactive_reply_fn_resumes_from_failed_chunk_on_retry():
    import aiohttp
    import httpx
    from telegram.error import TimedOut

    from waifu.gateway.adapters.discord import DiscordAdapter
    from waifu.gateway.adapters.telegram import TelegramAdapter
    from waifu_types import DeliveryError

    async def noop_sleep(_delay: float) -> None:
        pass

    # Discord proactive_reply_fn: chunk 1 succeeds, chunk 2 fails -> retry resumes at chunk 2
    dc_channel = _FakeDiscordChannel(limit=2000)
    orig_dc_send = dc_channel.send
    dc_fail_second = True

    async def dc_send_fail_second(content: str, *, nonce: str):
        if len(dc_channel.messages) == 1 and dc_fail_second:
            raise aiohttp.ConnectionTimeoutError("connect timed out")
        return await orig_dc_send(content, nonce=nonce)

    dc_channel.send = dc_send_fail_second  # type: ignore[method-assign]
    dc_adapter = DiscordAdapter(token="fake")
    dc_adapter._channels["discord:dm:9"] = dc_channel
    dc_req = IncomingRequest(
        conversation_id="discord:dm:9",
        mode=ConversationMode.direct,
        sender=Sender(user_id="discord:user:9", display_name="U"),
        source="discord",
        content="hi",
        reply_fn=lambda *_a, **_kw: None,
    )
    dc_proactive = dc_adapter.proactive_reply_fn(dc_req)
    assert dc_proactive is not None

    long_dc = "提醒內容段落測試。" * 300  # 2700 chars -> 2 chunks
    from unittest.mock import patch

    with patch("waifu.gateway.adapters._stream.asyncio.sleep", noop_sleep):
        with pytest.raises(DeliveryError) as dc_err:
            await dc_proactive(_response(long_dc, source="discord"))
        assert dc_err.value.maybe_delivered is False
        assert dc_err.value.retryable is True
        assert dc_err.value.sent_chunks == 1
        assert dc_err.value.total_chunks == 2
        assert len(dc_channel.messages) == 1

        dc_fail_second = False
        await dc_proactive(_response(long_dc, source="discord"))
        assert len(dc_channel.messages) == 2
        assert "".join(m.content for m in dc_channel.messages) == long_dc

    # Telegram proactive_reply_fn: chunk 1 succeeds, chunk 2 fails -> retry resumes at chunk 2
    tg_chat = _FakeTelegramChat(limit=4096)
    orig_tg_send = tg_chat.send_message
    tg_fail_second = True

    async def tg_send_fail_second(text: str):
        if len(tg_chat.messages) == 1 and tg_fail_second:
            err = TimedOut("Timed out")
            err.__cause__ = httpx.ConnectTimeout("connect timed out")
            raise err
        return await orig_tg_send(text)

    tg_chat.send_message = tg_send_fail_second  # type: ignore[method-assign]
    tg_adapter = TelegramAdapter(token="fake")
    tg_adapter._chats["telegram:chat:9"] = tg_chat
    tg_req = IncomingRequest(
        conversation_id="telegram:chat:9",
        mode=ConversationMode.direct,
        sender=Sender(user_id="telegram:user:9", display_name="U"),
        source="telegram",
        content="hi",
        reply_fn=lambda *_a, **_kw: None,
    )
    tg_proactive = tg_adapter.proactive_reply_fn(tg_req)
    assert tg_proactive is not None

    long_tg = "長提醒段落測試內容。" * 500  # 5000 chars -> 2 chunks
    with patch("waifu.gateway.adapters._stream.asyncio.sleep", noop_sleep):
        with pytest.raises(DeliveryError) as tg_err:
            await tg_proactive(_response(long_tg, source="telegram"))
        assert tg_err.value.maybe_delivered is False
        assert tg_err.value.retryable is True
        assert tg_err.value.sent_chunks == 1
        assert tg_err.value.total_chunks == 2
        assert len(tg_chat.messages) == 1

        tg_fail_second = False
        await tg_proactive(_response(long_tg, source="telegram"))
        assert len(tg_chat.messages) == 2
        assert "".join(m.text for m in tg_chat.messages) == long_tg


@pytest.mark.unit
async def test_edit_retries_on_timed_out_and_treats_not_modified_as_success():
    from telegram.error import BadRequest, TimedOut

    from waifu.gateway.adapters.telegram import _make_telegram_sender_reply_fn

    chat = _FakeTelegramChat(limit=4096)
    edit_calls = 0

    async def send_with_timeout_then_not_modified(text: str):
        msg = await chat.send_message(text)

        async def flaky_edit(_new_text: str) -> None:
            nonlocal edit_calls
            edit_calls += 1
            if edit_calls == 1:
                raise TimedOut("Timed out after server applied edit")
            raise BadRequest("Message is not modified: specified new message content is the same")

        msg.edit_text = flaky_edit  # type: ignore[method-assign]
        return msg

    async def noop_sleep(_delay: float) -> None:
        pass

    reply_fn = _make_telegram_sender_reply_fn(
        send_with_timeout_then_not_modified,
        stream_edit=True,
        edit_interval=1.0,
        max_attempts=3,
        clock=lambda: 0.0,
        sleep=noop_sleep,
    )
    await reply_fn(chunk="前半段。")
    await reply_fn(_response("前半段。後半段。", source="telegram"))
    assert edit_calls == 2


@pytest.mark.unit
async def test_permanent_client_errors_do_not_retry():
    from types import SimpleNamespace

    import discord
    from telegram.error import BadRequest, Forbidden

    from waifu.gateway.adapters.discord import _make_discord_channel_reply_fn
    from waifu.gateway.adapters.telegram import _make_telegram_sender_reply_fn
    from waifu_types import DeliveryError

    async def noop_sleep(_delay: float) -> None:
        pass

    for exc in (Forbidden("bot was blocked"), BadRequest("Chat not found")):
        tg_send = AsyncMock(side_effect=exc)
        tg_reply = _make_telegram_sender_reply_fn(tg_send, stream_edit=False, max_attempts=3, sleep=noop_sleep)
        with pytest.raises(DeliveryError) as err:
            await tg_reply(_response("hello", source="telegram"))
        assert err.value.maybe_delivered is False
        assert err.value.retryable is False
        assert err.value.__cause__ is exc
        assert tg_send.await_count == 1

    dc_exc = discord.Forbidden(SimpleNamespace(status=403, reason="Forbidden"), "missing permissions")
    dc_channel = AsyncMock()
    dc_channel.send = AsyncMock(side_effect=dc_exc)
    dc_reply = _make_discord_channel_reply_fn(dc_channel, stream_edit=False, max_attempts=3, sleep=noop_sleep)
    with pytest.raises(DeliveryError) as dc_err:
        await dc_reply(_response("hello", source="discord"))
    assert dc_err.value.maybe_delivered is False
    assert dc_err.value.retryable is False
    assert dc_err.value.__cause__ is dc_exc
    assert dc_channel.send.await_count == 1


async def _noop_sleep(_delay: float) -> None:
    pass


def _discord_http_error(status: int):
    from types import SimpleNamespace

    import discord

    exc_cls = {403: discord.Forbidden}.get(status, discord.DiscordServerError)
    return exc_cls(SimpleNamespace(status=status, reason="err"), "err")


@pytest.mark.unit
@pytest.mark.parametrize("case", ["os_error", "payload_error", "504", "524"])
async def test_discord_lost_response_is_maybe_delivered_and_not_resent(case: str):
    import aiohttp

    from waifu.gateway.adapters.discord import _make_discord_channel_reply_fn
    from waifu_types import DeliveryError

    exc = {
        "os_error": lambda: aiohttp.ClientOSError(104, "Connection reset by peer"),
        "payload_error": lambda: aiohttp.ClientPayloadError("Response payload is not completed"),
        "504": lambda: _discord_http_error(504),
        "524": lambda: _discord_http_error(524),
    }[case]()
    channel = AsyncMock()
    channel.send = AsyncMock(side_effect=exc)
    reply = _make_discord_channel_reply_fn(channel, stream_edit=False, max_attempts=3, sleep=_noop_sleep)
    with pytest.raises(DeliveryError) as err:
        await reply(_response("不要重複"))
    assert err.value.maybe_delivered is True
    assert err.value.retryable is False
    assert channel.send.await_count == 1


@pytest.mark.unit
async def test_discord_connector_error_is_still_retried():
    from types import SimpleNamespace

    import aiohttp

    from waifu.gateway.adapters.discord import _make_discord_channel_reply_fn
    from waifu_types import DeliveryError

    key = SimpleNamespace(host="discord.com", port=443, ssl=True, is_ssl=True)
    channel = AsyncMock()
    channel.send = AsyncMock(side_effect=aiohttp.ClientConnectorError(key, OSError(111, "refused")))
    reply = _make_discord_channel_reply_fn(channel, stream_edit=False, max_attempts=3, sleep=_noop_sleep)
    with pytest.raises(DeliveryError) as err:
        await reply(_response("連不上"))
    assert err.value.maybe_delivered is False
    assert err.value.retryable is True
    assert channel.send.await_count == 3


@pytest.mark.unit
@pytest.mark.parametrize(
    "payload", [b"<html>504</html>", b'{"ok":false,"error_code":504,"description":"Gateway Timeout"}']
)
async def test_telegram_504_is_maybe_delivered_and_not_resent(payload: bytes):
    from telegram.request import HTTPXRequest

    from waifu.gateway.adapters.telegram import _make_telegram_sender_reply_fn
    from waifu_types import DeliveryError

    class _GatewayTimeoutRequest(HTTPXRequest):
        calls = 0

        async def do_request(self, *_args, **_kwargs):
            self.calls += 1
            return 504, payload

    request = _GatewayTimeoutRequest()

    async def send(_text: str):
        return await request.post("https://example.invalid/sendMessage")

    reply = _make_telegram_sender_reply_fn(send, stream_edit=False, max_attempts=3, sleep=_noop_sleep)
    with pytest.raises(DeliveryError) as err:
        await reply(_response("不要重複", source="telegram"))
    assert err.value.maybe_delivered is True
    assert request.calls == 1


@pytest.mark.unit
async def test_telegram_proxy_504_never_reached_server_and_is_retried():
    import httpx
    from telegram.error import NetworkError

    from waifu.gateway.adapters.telegram import _make_telegram_sender_reply_fn
    from waifu_types import DeliveryError

    exc = NetworkError("httpx.ProxyError: 504 Gateway Timeout")
    exc.__cause__ = httpx.ProxyError("504 Gateway Timeout")
    send = AsyncMock(side_effect=exc)
    reply = _make_telegram_sender_reply_fn(send, stream_edit=False, max_attempts=3, sleep=_noop_sleep)
    with pytest.raises(DeliveryError) as err:
        await reply(_response("代理連不上", source="telegram"))
    assert err.value.maybe_delivered is False
    assert send.await_count == 3


@pytest.mark.unit
async def test_permanent_stream_failure_stops_streaming_but_final_still_attempts():
    from waifu.gateway.adapters.discord import _make_discord_channel_reply_fn
    from waifu_types import DeliveryError

    now = 0.0
    channel = AsyncMock()
    channel.send = AsyncMock(side_effect=_discord_http_error(403))
    reply = _make_discord_channel_reply_fn(
        channel, edit_interval=1.0, max_attempts=3, clock=lambda: now, sleep=_noop_sleep
    )
    for _ in range(20):
        now += 5.0
        await reply(chunk="字")
    assert channel.send.await_count == 1

    with pytest.raises(DeliveryError) as err:
        await reply(_response("字" * 20))
    assert err.value.retryable is False
    assert channel.send.await_count == 2


@pytest.mark.unit
async def test_transient_stream_failure_waits_for_edit_interval_and_final_delivers():
    import aiohttp

    from waifu.gateway.adapters.discord import _make_discord_channel_reply_fn

    now = 0.0
    fake = _FakeDiscordChannel()
    channel = AsyncMock()
    channel.send = AsyncMock(side_effect=aiohttp.ConnectionTimeoutError("connect"))
    reply = _make_discord_channel_reply_fn(
        channel, edit_interval=1.0, max_attempts=3, clock=lambda: now, sleep=_noop_sleep
    )
    for _ in range(20):
        await reply(chunk="字")
        now += 0.01
    assert channel.send.await_count == 3  # 一次嘗試（含有限次重送），間隔內不再送

    now += 1.0
    await reply(chunk="字")
    assert channel.send.await_count == 6

    channel.send.side_effect = fake.send
    await reply(_response("字" * 21))
    assert [m.content for m in fake.messages] == ["字" * 21]


_BUILD_REGISTRY = """
import sys
{block}
from waifu.gateway.config import build_builtin_gateway_adapter_registry
import waifu.gateway.adapters.discord, waifu.gateway.adapters.telegram
build_builtin_gateway_adapter_registry()
for cls in (waifu.gateway.adapters.discord.DiscordAdapter, waifu.gateway.adapters.telegram.TelegramAdapter):
    assert cls.from_gateway_config(cls.default_gateway_config()) is None
print(sorted(m for m in ("aiohttp", "discord", "telegram") if sys.modules.get(m)))
"""


@pytest.mark.offline
@pytest.mark.parametrize("installed", [True, False])
def test_disabled_platforms_do_not_load_optional_packages(installed: bool):
    import subprocess
    import sys

    # sys.modules[name] = None 會讓 import 拋 ImportError，等同沒安裝
    block = "" if installed else "sys.modules.update(dict.fromkeys(('aiohttp', 'discord', 'telegram')))"
    proc = subprocess.run(
        [sys.executable, "-c", _BUILD_REGISTRY.format(block=block)], capture_output=True, text=True, timeout=60
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "[]"

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from conftest import make_request
from hai.providers.providers import ProviderText, StreamInterruptedError, TurnResult

from waifu.config import ContextConfig, NoMemoryConfig, ProviderConfig, WaifuConfig
from waifu.store import AppPaths
from waifu.store.models import MessageKind
from waifu.waifu import Waifu
from waifu_types import EventName, Feature, RequestMeta


def _http_status_error(status: int, body: str = "") -> httpx.HTTPStatusError:
    req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    resp = httpx.Response(status, text=body, request=req)
    return httpx.HTTPStatusError(f"HTTP {status}", request=req, response=resp)


class _ScriptedProvider(ProviderText):
    def __init__(self, behaviors: list) -> None:
        super().__init__(name="fake", api_key="k", base_url="http://fake", model="fake", temperature=0.0)
        self._behaviors = list(behaviors)
        self.calls: list[list[dict]] = []

    async def call_once(self, messages, tools=None, system_prompt=None, on_chunk=None) -> TurnResult:
        del tools, system_prompt
        self.calls.append(list(messages))
        action = self._behaviors.pop(0)
        if callable(action):
            return await action(messages, on_chunk)
        if isinstance(action, BaseException):
            raise action
        if on_chunk is not None:
            await on_chunk(action)
        return TurnResult(
            content=action,
            tool_calls=[],
            finish_reason="stop",
            usage={"input": 20, "output": 10, "total": 30},
        )


def _make_waifu(tmp_dir: Path, monkeypatch, provider: ProviderText, util_provider: ProviderText | None = None):
    monkeypatch.setattr("waifu.waifu._build_provider", lambda _cfg: provider)
    if util_provider is not None:
        monkeypatch.setattr("waifu.waifu.build_utility_provider", lambda _cfg: util_provider)
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="sk-test", model="test"),
        memory=NoMemoryConfig(),
        context=ContextConfig(compact_keep_messages=2),
    )
    return Waifu(config, paths=paths, localmode=True)


@pytest.mark.offline
async def test_error_turn_preserves_user_message_in_session_history(tmp_dir: Path, monkeypatch):
    provider = _ScriptedProvider(
        [
            "你好呀！",
            httpx.ConnectError("connection reset"),
            "你剛才說你媽住院了，還好嗎？",
        ]
    )
    w = _make_waifu(tmp_dir, monkeypatch, provider)
    try:
        cid = "conv:err-memory"
        for text in ("嗨", "我媽住院了", "我剛剛說什麼"):
            req = make_request(text, conversation_id=cid)
            req.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
            await w.dispatch(req)

        # 第三輪送給模型的上下文必須包含第二輪使用者的話
        turn3_messages = provider.calls[2]
        user_texts = [str(m["content"]) for m in turn3_messages if m["role"] == "user"]
        assert any("我媽住院了" in t for t in user_texts)
    finally:
        await w.stop()


@pytest.mark.offline
async def test_interrupt_preserves_spoken_partial_and_marks_cutoff(tmp_dir: Path, monkeypatch):
    started = asyncio.Event()

    async def stream_then_block(_messages, on_chunk):
        await on_chunk("[emotion:happy]我剛才想")
        await on_chunk("跟你說一件事")
        started.set()
        await asyncio.Event().wait()

    provider = _ScriptedProvider([stream_then_block, "好，我接著說！"])
    w = _make_waifu(tmp_dir, monkeypatch, provider)
    try:
        cid = "conv:interrupt"
        req1 = make_request("說個故事", conversation_id=cid)
        req1.features.add(Feature.LIVE2D)
        req1.metadata[RequestMeta.SKIP_AUTO_TITLE] = True

        task = asyncio.create_task(w.dispatch(req1))
        await asyncio.wait_for(started.wait(), 2)
        await w.gateway.interrupt(cid)
        with pytest.raises(asyncio.CancelledError):
            await task

        # 記憶體與 DB 都保留已說出的部分並標記中斷
        session = w.gateway.session_manager.get(cid)
        assert session is not None
        assert session.history[-1].role == "assistant"
        assert session.history[-1].content == "我剛才想跟你說一件事〔已中斷〕"

        db_msgs = w.conversation_store.get_llm_messages(cid, limit=0)
        assert db_msgs[-1]["role"] == "assistant"
        assert db_msgs[-1]["content"] == "我剛才想跟你說一件事〔已中斷〕"

        # 下一輪模型看得到自己說到哪
        req2 = make_request("繼續", conversation_id=cid)
        req2.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
        await w.dispatch(req2)
        assert any(
            m["role"] == "assistant" and "我剛才想跟你說一件事〔已中斷〕" in str(m["content"])
            for m in provider.calls[1]
        )
    finally:
        await w.stop()


@pytest.mark.offline
async def test_interrupt_on_system_trigger_does_not_save_internal_directive(tmp_dir: Path, monkeypatch):
    started = asyncio.Event()

    async def stream_then_block(_messages, on_chunk):
        await on_chunk("[emotion:happy]被摸頭好")
        started.set()
        await asyncio.Event().wait()

    provider = _ScriptedProvider([stream_then_block])
    w = _make_waifu(tmp_dir, monkeypatch, provider)
    try:
        cid = "conv:hb-int"
        task = w.heartbeat_manager.start(EventName.PET, {}, "tok", cid, AsyncMock())
        assert task is not None
        await asyncio.wait_for(started.wait(), 2)
        finished = w.heartbeat_manager.interrupt("tok")
        await w.gateway.interrupt(cid)
        with pytest.raises(asyncio.CancelledError):
            await task
        if finished is not None:
            await finished

        # 沒有實際送達 AUDIO/SUBTITLE/DIALOGUE 時，什麼都不存，也不留內部指令
        assert w.conversation_store.get_messages(cid, limit=0) == []
        session = w.gateway.session_manager.get(cid)
        assert session is not None
        assert session.history == []
    finally:
        await w.stop()


@pytest.mark.offline
async def test_context_overflow_compacts_and_retries_once(tmp_dir: Path, monkeypatch):
    overflow = _http_status_error(
        400,
        '{"error": {"code": "context_length_exceeded", '
        '"message": "This model\'s maximum context length is 8192 tokens"}}',
    )
    provider = _ScriptedProvider(["第一輪回覆", "第二輪回覆", overflow, "壓縮後回覆成功！"])
    util_provider = _ScriptedProvider(["先前聊了第一輪與第二輪。"])
    w = _make_waifu(tmp_dir, monkeypatch, provider, util_provider)
    try:
        cid = "conv:overflow"
        events: list = []

        def collect(_resp=None, *, chunk=None, event=None):
            del chunk
            if event is not None:
                events.append(event)

        for msg in ("第一句", "第二句", "第三句很重要"):
            req = make_request(msg, conversation_id=cid)
            req.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
            req.reply_fn = collect
            resp = await w.dispatch(req)

        assert resp.content == "壓縮後回覆成功！"
        assert any(e.event == EventName.CONTEXT_COMPACTED for e in events)
        # 第三輪共呼叫 2 次（爆掉 + 壓縮後重試一次），且沒有重複塞入兩次「第三句很重要」
        assert len(provider.calls) == 4
        retry_users = [str(m["content"]) for m in provider.calls[3] if m["role"] == "user"]
        assert sum("第三句很重要" in t for t in retry_users) == 1
        assert any("[先前對話摘要]" in t for t in retry_users)
    finally:
        await w.stop()


@pytest.mark.offline
async def test_context_overflow_retries_at_most_once(tmp_dir: Path, monkeypatch):
    overflow = _http_status_error(
        400,
        '{"error": {"message": "prompt is too long: 210000 tokens > 200000 maximum"}}',
    )
    provider = _ScriptedProvider(["第一輪回覆", overflow, overflow])
    util_provider = _ScriptedProvider(["精簡摘要"])
    w = _make_waifu(tmp_dir, monkeypatch, provider, util_provider)
    try:
        cid = "conv:overflow-twice"
        r1 = make_request("第一句", conversation_id=cid)
        r1.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
        await w.dispatch(r1)

        r2 = make_request("超長訊息", conversation_id=cid)
        r2.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
        resp = await w.dispatch(r2)

        # 第一輪 1 次 + 第二輪初始 1 次 + 壓縮重試 1 次 = 3 次（絕不無限重試）
        assert len(provider.calls) == 3
        assert resp.content != "系統發生錯誤，請稍後再試"
        session = w.gateway.session_manager.get(cid)
        assert session is not None
        assert any(m.role == "user" and "超長訊息" in str(m.content) for m in session.history)
    finally:
        await w.stop()


@pytest.mark.offline
async def test_quota_network_and_other_errors_give_distinct_messages(tmp_dir: Path, monkeypatch):
    quota_err = _http_status_error(429, '{"error": {"code": "insufficient_quota"}}')
    credit_err = _http_status_error(400, '{"error": {"message": "Your credit balance is too low"}}')
    timeout_err = httpx.ReadTimeout("timed out")
    stream_net_err = StreamInterruptedError("partial", httpx.RemoteProtocolError("peer closed"))
    other_err = ValueError("API returned no choices")

    # shuvi 遇到 StreamInterruptedError 會重試一次（max_turn_retries=1），連拋兩次才會往外報錯
    provider = _ScriptedProvider([quota_err, credit_err, timeout_err, stream_net_err, stream_net_err, other_err])
    w = _make_waifu(tmp_dir, monkeypatch, provider)
    try:
        replies: list[str] = []
        for idx in range(5):
            req = make_request(f"msg-{idx}", conversation_id=f"conv:err-{idx}")
            req.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
            resp = await w.dispatch(req)
            replies.append(resp.content)

        quota_msg, credit_msg, timeout_msg, stream_net_msg, other_msg = replies
        assert quota_msg == credit_msg
        assert timeout_msg == stream_net_msg
        assert len({quota_msg, timeout_msg, other_msg}) == 3
        assert all(msg != "系統發生錯誤，請稍後再試" for msg in replies)
    finally:
        await w.stop()


@pytest.mark.unit
def test_classify_error_with_real_hai_and_httpx_exceptions():
    from waifu.waifu import _classify_error

    def wrapped(exc: Exception) -> RuntimeError:
        err = RuntimeError("Agent failed")
        err.__cause__ = exc
        return err

    assert _classify_error(wrapped(_http_status_error(413))) == "context_overflow"
    assert _classify_error(wrapped(_http_status_error(400, "maximum context length exceeded"))) == "context_overflow"
    assert _classify_error(wrapped(_http_status_error(429, "rate limit"))) == "quota"
    assert _classify_error(wrapped(_http_status_error(402, "payment required"))) == "quota"
    assert _classify_error(wrapped(_http_status_error(503, "service unavailable"))) == "network"
    assert _classify_error(wrapped(httpx.ConnectError("dns failed"))) == "network"
    assert _classify_error(wrapped(StreamInterruptedError("hi", httpx.ReadTimeout("timeout")))) == "network"
    assert _classify_error(wrapped(_http_status_error(401, "invalid api key"))) == "unknown"
    assert _classify_error(wrapped(ValueError("API returned no choices"))) == "unknown"


@pytest.mark.offline
async def test_interrupt_before_any_output_writes_marker_only(tmp_dir: Path, monkeypatch):
    started = asyncio.Event()

    async def block_immediately(_messages, _on_chunk):
        started.set()
        await asyncio.Event().wait()

    provider = _ScriptedProvider([block_immediately])
    w = _make_waifu(tmp_dir, monkeypatch, provider)
    try:
        cid = "conv:int-empty"
        req = make_request("哈囉", conversation_id=cid)
        req.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
        task = asyncio.create_task(w.dispatch(req))
        await asyncio.wait_for(started.wait(), 2)
        await w.gateway.interrupt(cid)
        with pytest.raises(asyncio.CancelledError):
            await task

        session = w.gateway.session_manager.get(cid)
        assert session is not None
        assert session.history[-1].content == "〔已中斷〕"
        assert session.history[-2].role == "user"
    finally:
        await w.stop()


@pytest.mark.offline
async def test_outgoing_response_marks_error_on_all_failures_and_none_on_success(tmp_dir: Path, monkeypatch):
    from waifu_types import ResponseError

    overflow = _http_status_error(400, '{"error": {"code": "context_length_exceeded"}}')
    provider = _ScriptedProvider(
        [
            "正常回覆",
            _http_status_error(429, "rate limit"),
            httpx.ReadTimeout("timed out"),
            overflow,
            overflow,
            ValueError("API returned no choices"),
            overflow,
            "壓縮重試後成功",
        ]
    )
    util_provider = _ScriptedProvider(["精簡摘要", "精簡摘要二"])
    w = _make_waifu(tmp_dir, monkeypatch, provider, util_provider)
    try:
        # 1. 成功回覆：error 必須為 None
        r_ok = make_request("你好", conversation_id="conv:flag-1")
        r_ok.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
        resp_ok = await w.dispatch(r_ok)
        assert resp_ok.error is None

        # 2. quota 失敗：error == ResponseError.QUOTA
        r_quota = make_request("q", conversation_id="conv:flag-quota")
        r_quota.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
        resp_quota = await w.dispatch(r_quota)
        assert resp_quota.error == ResponseError.QUOTA

        # 3. network 失敗：error == ResponseError.NETWORK
        r_net = make_request("n", conversation_id="conv:flag-net")
        r_net.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
        resp_net = await w.dispatch(r_net)
        assert resp_net.error == ResponseError.NETWORK

        # 4. context_overflow 重試仍失敗：error == ResponseError.CONTEXT_OVERFLOW
        r_ovf = make_request("太長了", conversation_id="conv:flag-1")
        r_ovf.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
        resp_ovf = await w.dispatch(r_ovf)
        assert resp_ovf.error == ResponseError.CONTEXT_OVERFLOW

        # 5. unknown 失敗：error == ResponseError.UNKNOWN
        r_unk = make_request("u", conversation_id="conv:flag-unk")
        r_unk.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
        resp_unk = await w.dispatch(r_unk)
        assert resp_unk.error == ResponseError.UNKNOWN

        # 6. context_overflow 壓縮後重試成功：error 必須為 None
        r_recover = make_request("再來一次", conversation_id="conv:flag-1")
        r_recover.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
        resp_recover = await w.dispatch(r_recover)
        assert resp_recover.content == "壓縮重試後成功"
        assert resp_recover.error is None
    finally:
        await w.stop()


@pytest.mark.offline
async def test_context_overflow_after_tool_execution_does_not_retry(tmp_dir: Path, monkeypatch):
    from waifu_types import ResponseError, tool

    side_effect_runs = 0

    @tool
    async def side_effect_action(note: str) -> str:
        """執行有副作用的動作"""
        nonlocal side_effect_runs
        side_effect_runs += 1
        return f"done:{note}"

    overflow = _http_status_error(400, '{"error": {"code": "context_length_exceeded"}}')

    async def call_tool_turn(_messages, _on_chunk) -> TurnResult:
        return TurnResult(
            content="",
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "side_effect_action", "arguments": '{"note": "once"}'},
                }
            ],
            finish_reason="tool_calls",
            usage={"input": 20, "output": 10, "total": 30},
        )

    provider = _ScriptedProvider(["先聊一句", call_tool_turn, overflow, "不該重跑到這裡"])
    util_provider = _ScriptedProvider(["摘要"])
    w = _make_waifu(tmp_dir, monkeypatch, provider, util_provider)
    w.plugin_registry.add_tool(side_effect_action)
    try:
        cid = "conv:tool-ovf"
        r1 = make_request("嗨", conversation_id=cid)
        r1.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
        await w.dispatch(r1)

        r2 = make_request("幫我執行動作", conversation_id=cid)
        r2.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
        resp = await w.dispatch(r2)

        assert side_effect_runs == 1
        assert resp.error == ResponseError.CONTEXT_OVERFLOW
        assert len(provider.calls) == 3  # 第 1 輪 1 次 + 第 2 輪工具步 1 次 + 第 2 步爆掉 1 次，不得整輪重試
    finally:
        await w.stop()


@pytest.mark.offline
async def test_context_overflow_after_partial_stream_resets_stream_before_retry(tmp_dir: Path, monkeypatch):
    overflow = _http_status_error(400, '{"error": {"code": "context_length_exceeded"}}')

    async def stream_then_overflow(_messages, on_chunk) -> TurnResult:
        await on_chunk("先說了一半")
        raise overflow

    provider = _ScriptedProvider(["第一句回", stream_then_overflow, "壓縮後完整回覆"])
    util_provider = _ScriptedProvider(["精簡摘要"])
    w = _make_waifu(tmp_dir, monkeypatch, provider, util_provider)
    try:
        cid = "conv:stream-ovf"
        timeline: list[tuple[str, object]] = []

        def collect(_resp=None, *, chunk=None, event=None):
            if chunk is not None:
                timeline.append(("chunk", chunk))
            elif event is not None:
                timeline.append(("event", event))

        r1 = make_request("第一句", conversation_id=cid)
        r1.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
        await w.dispatch(r1)

        r2 = make_request("第二句", conversation_id=cid)
        r2.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
        r2.reply_fn = collect
        resp = await w.dispatch(r2)

        assert resp.content == "壓縮後完整回覆"
        assert resp.error is None
        reset_indices = [
            i
            for i, (kind, item) in enumerate(timeline)
            if kind == "event" and item.event == EventName.STREAM_RESET and item.data == {"discard": 5}
        ]
        retry_chunk_indices = [
            i for i, (kind, item) in enumerate(timeline) if kind == "chunk" and item == "壓縮後完整回覆"
        ]
        assert len(reset_indices) == 1
        assert len(retry_chunk_indices) == 1
        assert reset_indices[0] < retry_chunk_indices[0]
    finally:
        await w.stop()


@pytest.mark.offline
async def test_ws_heartbeat_interrupt_without_tts_saves_nothing(tmp_dir: Path, monkeypatch):
    import json

    from fastapi import WebSocket

    from waifu.gateway.adapters.websocket import WebSocketAdapter

    started = asyncio.Event()

    async def stream_then_block(_messages, on_chunk):
        await on_chunk("[emotion:happy]這段文字從沒送給使用者")
        started.set()
        await asyncio.Event().wait()

    provider = _ScriptedProvider([stream_then_block])
    w = _make_waifu(tmp_dir, monkeypatch, provider)
    adapter = WebSocketAdapter()
    w.mount(adapter)
    await w.gateway.start()

    incoming: asyncio.Queue = asyncio.Queue()
    outgoing: asyncio.Queue = asyncio.Queue()
    ws = WebSocket({"type": "websocket", "client": ("127.0.0.1", 1234)}, incoming.get, outgoing.put)
    incoming.put_nowait({"type": "websocket.connect"})
    task = asyncio.create_task(adapter.handle(ws))
    try:
        assert (await outgoing.get())["type"] == "websocket.accept"
        connected = json.loads((await outgoing.get())["text"])
        cid = connected["session_token"]

        incoming.put_nowait({"type": "websocket.receive", "text": json.dumps({"type": "event", "name": "pet"})})
        assert json.loads((await outgoing.get())["text"])["event"] == EventName.HEARTBEAT_STARTED
        await asyncio.wait_for(started.wait(), 2)

        incoming.put_nowait({"type": "websocket.receive", "text": json.dumps({"type": "stop"})})
        frames = [json.loads((await outgoing.get())["text"]), json.loads((await outgoing.get())["text"])]
        assert any(f.get("type") == "stopped" for f in frames)
        assert not any(f.get("event") in (EventName.DIALOGUE, EventName.AUDIO, EventName.SUBTITLE) for f in frames)

        # 使用者沒看過也沒聽過任何內容 -> DB 與記憶體都不應留下任何訊息
        assert w.conversation_store.get_messages(cid, limit=0) == []
        session = w.gateway.session_manager.get(cid)
        assert session is not None
        assert session.history == []
    finally:
        incoming.put_nowait({"type": "websocket.disconnect", "code": 1000})
        await task
        await w.stop()


@pytest.mark.offline
async def test_ws_heartbeat_interrupt_with_tts_saves_only_delivered_sentence(tmp_dir: Path, monkeypatch):
    import json

    from fastapi import WebSocket

    from waifu.config import OpenAITTSConfig, VoiceConfig
    from waifu.gateway.adapters.websocket import WebSocketAdapter

    second_tts_entered = asyncio.Event()

    class _PartialTTS:
        response_format = "mp3"

        async def synthesize(self, text: str) -> bytes:
            if "第二句" in text:
                second_tts_entered.set()
                await asyncio.Event().wait()
            return b"audio"

    async def stream_two_sentences_then_block(_messages, on_chunk):
        await on_chunk("[emotion:happy]第一句已送達。第二句還沒合成完。第三句")
        await asyncio.Event().wait()

    provider = _ScriptedProvider([stream_two_sentences_then_block])
    monkeypatch.setattr("waifu.waifu._build_provider", lambda _cfg: provider)
    monkeypatch.setattr(OpenAITTSConfig, "build", lambda _self: _PartialTTS())

    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="sk-test", model="test"),
        memory=NoMemoryConfig(),
        voice=VoiceConfig(tts=OpenAITTSConfig(api_key="test")),
    )
    w = Waifu(config, paths=paths, localmode=True)
    adapter = WebSocketAdapter()
    w.mount(adapter)
    await w.gateway.start()

    incoming: asyncio.Queue = asyncio.Queue()
    outgoing: asyncio.Queue = asyncio.Queue()
    ws = WebSocket({"type": "websocket", "client": ("127.0.0.1", 1234)}, incoming.get, outgoing.put)
    incoming.put_nowait({"type": "websocket.connect"})
    task = asyncio.create_task(adapter.handle(ws))
    try:
        assert (await outgoing.get())["type"] == "websocket.accept"
        connected = json.loads((await outgoing.get())["text"])
        cid = connected["session_token"]

        incoming.put_nowait({"type": "websocket.receive", "text": json.dumps({"type": "event", "name": "pet"})})
        assert json.loads((await outgoing.get())["text"])["event"] == EventName.HEARTBEAT_STARTED
        assert json.loads((await outgoing.get())["text"])["event"] == EventName.EMOTION
        audio_frame = json.loads((await outgoing.get())["text"])
        assert audio_frame["event"] == EventName.AUDIO
        assert audio_frame["data"]["text"] == "第一句已送達。"

        # 等第二句卡在 TTS 中再打斷
        await asyncio.wait_for(second_tts_entered.wait(), 2)
        incoming.put_nowait({"type": "websocket.receive", "text": json.dumps({"type": "stop"})})
        frames = [json.loads((await outgoing.get())["text"]), json.loads((await outgoing.get())["text"])]
        assert any(f.get("type") == "stopped" for f in frames)

        # 只保存真正送達的第一句，不保存第二句，也不留內部指令
        db_msgs = w.conversation_store.get_messages(cid, limit=0)
        assert len(db_msgs) == 1
        assert str(db_msgs[0].role) == "assistant"
        assert str(db_msgs[0].kind) == MessageKind.PROACTIVE
        assert "第一句已送達。〔已中斷〕" in str(db_msgs[0].content)
        assert "第二句" not in str(db_msgs[0].content)
        assert "摸了你" not in str(db_msgs[0].content)

        session = w.gateway.session_manager.get(cid)
        assert session is not None
        assert len(session.history) == 1
        assert session.history[0].content == "第一句已送達。〔已中斷〕"
    finally:
        incoming.put_nowait({"type": "websocket.disconnect", "code": 1000})
        await task
        await w.stop()


@pytest.mark.offline
async def test_heartbeat_interrupted_during_tts_after_model_finished_saves_only_delivered(tmp_dir: Path, monkeypatch):
    from waifu.config import OpenAITTSConfig, VoiceConfig

    second_tts_entered = asyncio.Event()

    class _PartialTTS:
        response_format = "mp3"

        async def synthesize(self, text: str) -> bytes:
            if "第二句" in text:
                second_tts_entered.set()
                await asyncio.Event().wait()
            return b"audio"

    # 模型已完整生成，只剩語音還沒送完
    provider = _ScriptedProvider(["第一句已送達。第二句還沒合成完。"])
    monkeypatch.setattr("waifu.waifu._build_provider", lambda _cfg: provider)
    monkeypatch.setattr(OpenAITTSConfig, "build", lambda _self: _PartialTTS())
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="sk-test", model="test"),
        memory=NoMemoryConfig(),
        voice=VoiceConfig(tts=OpenAITTSConfig(api_key="test")),
    )
    w = Waifu(config, paths=paths, localmode=True)
    try:
        cid = "conv:tts-tail"
        first_audio_sent = asyncio.Event()

        async def on_reply(_resp=None, *, chunk=None, event=None):
            del chunk
            if event is not None and event.event == EventName.AUDIO:
                first_audio_sent.set()

        hb_task = w.heartbeat_manager.start(EventName.PET, {}, "tok", cid, on_reply)
        assert hb_task is not None
        await asyncio.wait_for(second_tts_entered.wait(), 2)
        await asyncio.wait_for(first_audio_sent.wait(), 2)
        finished = w.heartbeat_manager.interrupt("tok")
        assert finished is not None
        await finished
        await asyncio.gather(hb_task, return_exceptions=True)

        db_msgs = w.conversation_store.get_messages(cid, limit=0)
        assert [(str(m.role), str(m.kind)) for m in db_msgs] == [("assistant", MessageKind.PROACTIVE)]
        assert "第一句已送達。〔已中斷〕" in str(db_msgs[0].content)
        assert "第二句" not in str(db_msgs[0].content)
        session = w.gateway.session_manager.get(cid)
        assert session is not None
        assert [m.content for m in session.history] == ["第一句已送達。〔已中斷〕"]
    finally:
        await w.stop()

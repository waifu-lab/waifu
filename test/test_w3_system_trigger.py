import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from conftest import make_request
from hai.providers.anthropic import AnthropicText
from hai.providers.google import GoogleText
from hai.providers.ollama import OllamaText
from hai.providers.openai import OpenAICompatibleText, OpenAIText
from hai.providers.providers import ProviderText, TurnResult

from waifu.config import (
    FileMemoryConfig,
    HeartbeatEventConfig,
    HistoryTreeMemoryConfig,
    MoodConfig,
    NoMemoryConfig,
    ProviderConfig,
    WaifuConfig,
)
from waifu.gateway.session import Session
from waifu.heartbeat import HeartbeatManager
from waifu.store import AppPaths, FileMemoryStore, HistoryTreeStore
from waifu.store.models import MessageKind
from waifu.waifu import Waifu
from waifu_types import (
    AssistantMessage,
    CharacterInfo,
    ConversationMode,
    EventName,
    HookContext,
    RequestMeta,
    ToolCall,
    ToolCallFunction,
    ToolMessage,
    UserMessage,
)


class _RecordingProvider(ProviderText):
    def __init__(self, replies: list[str] | None = None) -> None:
        super().__init__(name="fake", api_key="k", base_url="http://fake", model="fake", temperature=0.0)
        self._replies = list(replies or ["好的！"])
        self.calls: list[list[dict]] = []

    async def call_once(self, messages, tools=None, system_prompt=None, on_chunk=None) -> TurnResult:
        del tools, system_prompt
        self.calls.append(list(messages))
        text = self._replies.pop(0) if self._replies else "好的！"
        if on_chunk is not None:
            await on_chunk(text)
        return TurnResult(
            content=text,
            tool_calls=[],
            finish_reason="stop",
            usage={"input": 10, "output": 5, "total": 15},
        )


class _RecordingAnthropicProvider(AnthropicText):
    def __init__(self, replies: list[str] | None = None) -> None:
        super().__init__(api_key="k", model="claude-sonnet-4-5", temperature=0.0)
        self._replies = list(replies or ["好的！"])
        self.calls: list[list[dict]] = []

    async def call_once(self, messages, tools=None, system_prompt=None, on_chunk=None) -> TurnResult:
        del tools, system_prompt
        self.calls.append(list(messages))
        text = self._replies.pop(0) if self._replies else "好的！"
        if on_chunk is not None:
            await on_chunk(text)
        return TurnResult(
            content=text,
            tool_calls=[],
            finish_reason="stop",
            usage={"input": 10, "output": 5, "total": 15},
        )


@pytest.mark.unit
def test_needs_assistant_merge_by_hai_provider():
    from waifu.agent.runner import needs_assistant_merge

    assert needs_assistant_merge(AnthropicText(api_key="k")) is True
    assert needs_assistant_merge(GoogleText(api_key="k")) is True
    assert needs_assistant_merge(OllamaText()) is True
    assert needs_assistant_merge(OpenAICompatibleText(base_url="http://local/v1/chat/completions")) is True
    assert needs_assistant_merge(OpenAIText(api_key="k")) is False


@pytest.mark.unit
async def test_history_tree_and_file_memory_skip_system_trigger(tmp_dir: Path):
    ingested: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/documents":
            ingested.append(json.loads(request.content))
        return httpx.Response(200, json={"status": "ok"})

    ht = HistoryTreeStore(base_url="http://ht.local", transport=httpx.MockTransport(handler))
    fm = FileMemoryStore(memory_dir=tmp_dir / "mem")

    req = make_request("使用者回到電腦前了，請自然地打個招呼。", conversation_id="ws:s1", source="heartbeat")
    req.metadata[RequestMeta.SYSTEM_TRIGGER] = True
    ctx = HookContext(
        request=req,
        session=Session(conversation_id="ws:s1"),
        messages=[],
        character=CharacterInfo(name="Shuvi"),
        user_key="owner",
        new_messages=[AssistantMessage(content="歡迎回來！")],
        response="歡迎回來！",
    )

    await ht.save_for_context(ctx, "ws:s1", [])
    await fm.save_for_context(ctx, "ws:s1", [])

    assert ingested == []
    assert not (tmp_dir / "mem" / "_users").exists()


@pytest.mark.unit
async def test_active_greeting_cooldown_first_today_and_four_hours():
    tz = timezone(timedelta(hours=8))
    now = [datetime(2026, 12, 25, 9, 0, tzinfo=tz)]
    dispatch = AsyncMock()
    manager = HeartbeatManager(
        dispatch_fn=dispatch,
        is_paused=lambda: False,
        now=lambda: now[0],
    )
    reply = AsyncMock()

    # 當天第一次回來 -> 打招呼
    await manager.dispatch(EventName.ACTIVE, {}, "s1", "conv-1", reply)
    assert dispatch.await_count == 1
    assert dispatch.await_args.args[0].conversation_id == "conv-1"
    assert dispatch.await_args.args[0].metadata.get(RequestMeta.SYSTEM_TRIGGER) is True

    # 連續再回來 4 次（未滿 4 小時）-> 全部略過
    for _ in range(4):
        now[0] += timedelta(minutes=5)
        await manager.dispatch(EventName.ACTIVE, {}, "s1", "conv-1", reply)
    assert dispatch.await_count == 1

    # 距離上次打招呼 3 小時 59 分 -> 略過
    now[0] = datetime(2026, 12, 25, 12, 59, tzinfo=tz)
    await manager.dispatch(EventName.ACTIVE, {}, "s1", "conv-1", reply)
    assert dispatch.await_count == 1

    # 滿 4 小時 -> 打招呼
    now[0] = datetime(2026, 12, 25, 13, 0, tzinfo=tz)
    await manager.dispatch(EventName.ACTIVE, {}, "s1", "conv-1", reply)
    assert dispatch.await_count == 2

    # 帶 idle_seconds < 4 小時 -> 略過
    now[0] = datetime(2026, 12, 25, 17, 30, tzinfo=tz)
    await manager.dispatch(EventName.ACTIVE, {"idle_seconds": 1800}, "s1", "conv-1", reply)
    assert dispatch.await_count == 2

    # 帶 away_seconds >= 4 小時 -> 打招呼
    now[0] = datetime(2026, 12, 25, 23, 55, tzinfo=tz)
    await manager.dispatch(EventName.ACTIVE, {"away_seconds": 4 * 3600}, "s1", "conv-1", reply)
    assert dispatch.await_count == 3

    # 隔天第一次（只隔 10 分鐘）-> 打招呼
    now[0] = datetime(2026, 12, 26, 0, 5, tzinfo=tz)
    await manager.dispatch(EventName.ACTIVE, {}, "s1", "conv-1", reply)
    assert dispatch.await_count == 4


@pytest.mark.unit
async def test_active_cooldown_applies_to_existing_config_toml_event():
    tz = timezone(timedelta(hours=8))
    now = [datetime(2026, 12, 25, 10, 0, tzinfo=tz)]
    dispatch = AsyncMock()
    manager = HeartbeatManager(
        dispatch_fn=dispatch,
        is_paused=lambda: False,
        events=[
            HeartbeatEventConfig(
                event_name=EventName.ACTIVE,
                kind="llm",
                prompt="自訂歡迎回來提示",
            )
        ],
        now=lambda: now[0],
    )
    reply = AsyncMock()
    await manager.dispatch(EventName.ACTIVE, {}, "s1", "conv-1", reply)
    await manager.dispatch(EventName.ACTIVE, {}, "s1", "conv-1", reply)
    assert dispatch.await_count == 1


@pytest.mark.unit
def test_merge_consecutive_assistant_messages():
    from waifu.agent.runner import merge_consecutive_assistant_messages

    tc = ToolCall(id="call_1", function=ToolCallFunction(name="read", arguments="{}"))
    msgs = [
        UserMessage(content=[{"type": "text", "text": "早安"}]),
        AssistantMessage(content="早安呀！"),
        AssistantMessage(content="歡迎回來～"),
        AssistantMessage(content="被摸頭好開心！"),
        UserMessage(content=[{"type": "text", "text": "幫我讀檔"}]),
        AssistantMessage(content="好喔", tool_calls=[tc]),
        ToolMessage(tool_call_id="call_1", content="file data"),
        AssistantMessage(content="讀完了"),
        AssistantMessage(content="還有事嗎？", tool_calls=[tc]),
        ToolMessage(tool_call_id="call_1", content="more"),
        AssistantMessage(content="完成"),
    ]

    merged = merge_consecutive_assistant_messages(msgs)

    assert [m.role for m in merged] == [
        "user",
        "assistant",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    assert merged[1].content == "早安呀！\n\n歡迎回來～\n\n被摸頭好開心！"
    assert merged[5].content == "讀完了\n\n還有事嗎？"
    assert merged[5].tool_calls == [tc]
    # 不可改動原始物件
    assert msgs[1].content == "早安呀！"


@pytest.mark.offline
async def test_pet_active_idle_do_not_pollute_history_or_history_tree(tmp_dir: Path, monkeypatch):
    ingested_docs: list[dict] = []

    def ht_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/documents":
            ingested_docs.append(json.loads(request.content))
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/query":
            return httpx.Response(200, json={"facts": []})
        if request.url.path == "/profile":
            return httpx.Response(200, json={"relationship": [], "traits": []})
        raise AssertionError(f"unexpected path: {request.url.path}")

    provider = _RecordingAnthropicProvider(["早安！", "嘿嘿好舒服～", "歡迎回來！", "最近還好嗎？", "我記得喔！"])
    monkeypatch.setattr("waifu.waifu._build_provider", lambda _cfg: provider)

    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="sk-test", model="test"),
        memory=HistoryTreeMemoryConfig(base_url="http://ht.local"),
        mood=MoodConfig(enabled=True),
    )
    w = Waifu(config, paths=paths, localmode=True)
    assert isinstance(w._memory_hook.store, HistoryTreeStore)
    w._memory_hook.store._transport = httpx.MockTransport(ht_handler)

    try:
        cid = "conv:main"
        # 1. 一般對話
        req1 = make_request("早安", conversation_id=cid)
        req1.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
        await w.dispatch(req1)
        assert len(ingested_docs) == 1

        # 2. 觸發摸頭、回來、定時（idle）各一次，全部沿用目前對話
        reply = AsyncMock()
        await w.heartbeat_manager.dispatch(EventName.PET, {}, "tok", cid, reply)
        await w.heartbeat_manager.dispatch(EventName.ACTIVE, {}, "tok", cid, reply)
        await w.heartbeat_manager.dispatch(EventName.IDLE, {"idle_seconds": 901}, "tok", cid, reply)

        # 不得建立任何 heartbeat:{uuid} 對話
        all_convs = [str(c.id) for c in w.conversation_store.list(limit=50)]
        assert all_convs == [cid]

        # DB 歷史：只有使用者原本的「早安」+ 1 則一般回覆 + 3 則 proactive 角色訊息，完全不含內部指令
        db_msgs = w.conversation_store.get_messages(cid, limit=0)
        assert [(str(m.role), str(m.kind)) for m in db_msgs] == [
            ("user", MessageKind.MESSAGE),
            ("assistant", MessageKind.MESSAGE),
            ("assistant", MessageKind.PROACTIVE),
            ("assistant", MessageKind.PROACTIVE),
            ("assistant", MessageKind.PROACTIVE),
        ]
        all_db_text = " ".join(str(m.content) for m in db_msgs)
        for directive in ("摸了你", "回到電腦前", "主動找使用者"):
            assert directive not in all_db_text

        # 記憶體中的 session.history 也不含內部指令
        session = w.gateway.session_manager.get(cid)
        assert session is not None
        assert [m.role for m in session.history] == ["user", "assistant", "assistant", "assistant", "assistant"]
        session_text = " ".join(str(m.content) for m in session.history)
        for directive in ("摸了你", "回到電腦前", "主動找使用者"):
            assert directive not in session_text

        # HistoryTree 只收到第 1 輪一般對話，3 次系統觸發完全沒寫入
        assert len(ingested_docs) == 1
        for doc in ingested_docs:
            for directive in ("摸了你", "回到電腦前", "主動找使用者"):
                assert directive not in doc["text"]

        # 3. 下一輪一般對話送給 provider 時，連續 assistant 訊息會合併成一則
        req2 = make_request("剛才你說了什麼", conversation_id=cid)
        req2.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
        await w.dispatch(req2)

        sent_roles = [m["role"] for m in provider.calls[-1]]
        assert sent_roles == ["user", "assistant", "user"]
        assert "早安！" in provider.calls[-1][1]["content"]
        assert "嘿嘿好舒服～" in provider.calls[-1][1]["content"]
        assert "歡迎回來！" in provider.calls[-1][1]["content"]
        assert "最近還好嗎？" in provider.calls[-1][1]["content"]
    finally:
        await w.stop()


@pytest.mark.offline
async def test_system_trigger_does_not_write_file_memory(tmp_dir: Path, monkeypatch):
    provider = _RecordingProvider(["喵～"])
    monkeypatch.setattr("waifu.waifu._build_provider", lambda _cfg: provider)

    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="sk-test", model="test"),
        memory=FileMemoryConfig(),
    )
    w = Waifu(config, paths=paths, localmode=True)
    try:
        await w.heartbeat_manager.dispatch(EventName.PET, {}, "tok", "conv:pet", AsyncMock())
        assert not (paths.memory_dir / "_users").exists()
    finally:
        await w.stop()


@pytest.mark.offline
@pytest.mark.parametrize("event_name", [EventName.PET, EventName.IDLE])
async def test_user_chat_preempts_running_heartbeat_without_leaving_internal_directive(
    tmp_dir: Path, monkeypatch, event_name: str
):
    import asyncio

    hb_started = asyncio.Event()
    hb_cancelled = asyncio.Event()
    call_count = 0

    class _BlockingThenReplyProvider(ProviderText):
        def __init__(self) -> None:
            super().__init__(name="fake", api_key="k", base_url="http://fake", model="fake", temperature=0.0)

        async def call_once(self, messages, tools=None, system_prompt=None, on_chunk=None) -> TurnResult:
            nonlocal call_count
            del messages, tools, system_prompt
            call_count += 1
            if call_count == 1:
                hb_started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    hb_cancelled.set()
                    raise
            text = "馬上回覆你！"
            if on_chunk is not None:
                await on_chunk(text)
            return TurnResult(
                content=text,
                tool_calls=[],
                finish_reason="stop",
                usage={"input": 5, "output": 5, "total": 10},
            )

    monkeypatch.setattr("waifu.waifu._build_provider", lambda _cfg: _BlockingThenReplyProvider())
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="sk-test", model="test"),
        memory=NoMemoryConfig(),
        mood=MoodConfig(enabled=True),
    )
    w = Waifu(config, paths=paths, localmode=True)
    try:
        cid = f"conv:preempt-{event_name}"
        hb_task = w.heartbeat_manager.start(event_name, {"idle_seconds": 901}, "tok", cid, AsyncMock())
        assert hb_task is not None
        await asyncio.wait_for(hb_started.wait(), 2)

        # 使用者正常訊息必須搶先執行，不被正在生成的 heartbeat 卡住
        user_req = make_request("請問現在幾點", conversation_id=cid)
        user_req.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
        resp = await asyncio.wait_for(w.dispatch(user_req), 2)

        assert resp.content == "馬上回覆你！"
        assert hb_cancelled.is_set()
        await asyncio.gather(hb_task, return_exceptions=True)

        # 被搶掉的系統觸發不可留下內部指令
        db_msgs = w.conversation_store.get_messages(cid, limit=0)
        assert [(str(m.role), str(m.kind)) for m in db_msgs] == [
            ("user", MessageKind.MESSAGE),
            ("assistant", MessageKind.MESSAGE),
        ]
        all_text = " ".join(str(m.content) for m in db_msgs)
        assert "摸了你" not in all_text
        assert "主動找使用者" not in all_text
    finally:
        await w.stop()


@pytest.mark.offline
async def test_active_greeting_cooldown_persists_across_waifu_restart(tmp_dir: Path, monkeypatch):
    tz = timezone(timedelta(hours=8))
    clock = [datetime(2026, 12, 25, 9, 0, tzinfo=tz)]

    class _Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            del tz
            return clock[0]

    monkeypatch.setattr("waifu.heartbeat.manager.datetime", _Clock)

    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="sk-test", model="test"),
        memory=NoMemoryConfig(),
    )

    p1 = _RecordingProvider(["早安，歡迎回來！"])
    monkeypatch.setattr("waifu.waifu._build_provider", lambda _cfg: p1)
    w1 = Waifu(config, paths=paths, localmode=True)
    try:
        await w1.heartbeat_manager.dispatch(EventName.ACTIVE, {}, "tok1", "conv:restart", AsyncMock())
        assert len(p1.calls) == 1
    finally:
        await w1.stop()

    # 10 分鐘後重開程式：同一天且未滿 4 小時 -> 不可再打招呼
    clock[0] = datetime(2026, 12, 25, 9, 10, tzinfo=tz)
    p2 = _RecordingProvider(["不該觸發", "下午好，歡迎回來！"])
    monkeypatch.setattr("waifu.waifu._build_provider", lambda _cfg: p2)
    w2 = Waifu(config, paths=paths, localmode=True)
    try:
        await w2.heartbeat_manager.dispatch(EventName.ACTIVE, {}, "tok2", "conv:restart", AsyncMock())
        assert len(p2.calls) == 0

        # 距離 09:00 滿 4 小時 -> 可再次打招呼
        clock[0] = datetime(2026, 12, 25, 13, 0, tzinfo=tz)
        await w2.heartbeat_manager.dispatch(EventName.ACTIVE, {}, "tok2", "conv:restart", AsyncMock())
        assert len(p2.calls) == 1
    finally:
        await w2.stop()

    # 隔天重開程式（只隔不到 12 小時但已換日）-> 當天第一次應打招呼
    clock[0] = datetime(2026, 12, 26, 0, 5, tzinfo=tz)
    p3 = _RecordingProvider(["隔天歡迎回來！"])
    monkeypatch.setattr("waifu.waifu._build_provider", lambda _cfg: p3)
    w3 = Waifu(config, paths=paths, localmode=True)
    try:
        await w3.heartbeat_manager.dispatch(EventName.ACTIVE, {}, "tok3", "conv:restart", AsyncMock())
        assert len(p3.calls) == 1
    finally:
        await w3.stop()

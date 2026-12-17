import inspect
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from conftest import make_request
from fastapi import FastAPI
from fastapi.testclient import TestClient
from hai.providers.providers import ProviderText, TurnResult

from waifu.config import GatewayConfig, GroupBatchConfig, MoodConfig, NoMemoryConfig, ProviderConfig, WaifuConfig
from waifu.gateway.adapters.discord import DiscordAdapter
from waifu.router import include_routers
from waifu.store import AppPaths
from waifu.waifu import Waifu
from waifu_types import AssistantMessage, EventName, IncomingRequest, RequestMeta

pytestmark = pytest.mark.offline


class FakeProvider(ProviderText):
    def __init__(self, handler) -> None:
        super().__init__(name="fake", api_key="k", base_url="http://fake", model="fake", temperature=0.0)
        self._handler = handler

    async def call_once(self, messages, tools=None, system_prompt=None, on_chunk=None) -> TurnResult:
        res = self._handler(messages, tools, system_prompt, on_chunk)
        if inspect.isawaitable(res):
            return await res
        return res


def _turn(content: str) -> TurnResult:
    return TurnResult(content=content, tool_calls=[], finish_reason="stop", usage={"input": 1, "output": 1, "total": 2})


def test_mood_api_and_heartbeat_idle_flow(tmp_dir):
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="sk-test", model="test-model"),
        memory=NoMemoryConfig(),
        mood=MoodConfig(enabled=True, baseline=80, user_response=5, no_response=-10, regression_per_min=0),
    )

    @asynccontextmanager
    async def lifespan(app):
        w = Waifu(config, paths=paths, localmode=True)

        async def fake_run(_ctx, _prompt, _tools, context_manager, _stream, _observer):
            msg = AssistantMessage(content="Hey, what are you up to?")
            context_manager.append(msg)
            trace = SimpleNamespace(
                start_time="",
                end_time="",
                duration_ms=0.0,
                token_usage=SimpleNamespace(input=1, output=1, total=2, last_input=1),
                inner_iterations=1,
                outer_retries=0,
                outcome=None,
                tool_calls=[],
                verifications=[],
                session_id=None,
            )
            return SimpleNamespace(messages=[msg], trace=trace)

        w._agent_runner.run = fake_run  # type: ignore[method-assign]
        app.state.waifu = w
        include_routers(app, mood_tracker=w.mood_tracker)
        yield
        await w.stop()

    with TestClient(FastAPI(lifespan=lifespan)) as client:
        w = client.app.state.waifu
        assert EventName.IDLE in w.heartbeat_manager.registered_events

        assert client.get("/mood/ws:room1").json() == {
            "conversation_id": "ws:room1",
            "score": 80.0,
            "band": "normal",
            "awaiting_response": False,
        }

        replies: list = []
        client.portal.call(
            w.heartbeat_manager.dispatch,
            EventName.IDLE,
            {"idle_seconds": 900},
            "tok1",
            "ws:room1",
            lambda response=None, **_kw: replies.append(response) if response else None,
        )
        assert len(replies) == 1
        assert replies[0].content == "Hey, what are you up to?"

        # Heartbeat proactive speech itself did NOT trigger user_response bonus
        assert client.get("/mood/ws:room1").json() == {
            "conversation_id": "ws:room1",
            "score": 80.0,
            "band": "normal",
            "awaiting_response": True,
        }

        # User responds -> +5 and clears awaiting_response
        req = make_request("doing great!", conversation_id="ws:room1", source="websocket")
        req.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
        client.portal.call(w.dispatch, req)
        assert client.get("/mood/ws:room1").json() == {
            "conversation_id": "ws:room1",
            "score": 85.0,
            "band": "normal",
            "awaiting_response": False,
        }


async def test_mood_disabled_does_not_register_idle_event(tmp_dir):
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    w = Waifu(
        WaifuConfig(
            provider=ProviderConfig(provider="openai", api_key="sk-test", model="test-model"),
            memory=NoMemoryConfig(),
            mood=MoodConfig(enabled=False),
        ),
        paths=paths,
        localmode=True,
    )
    try:
        assert EventName.IDLE not in w.heartbeat_manager.registered_events
    finally:
        await w.stop()


async def test_discord_adapter_group_batch_integration(tmp_dir):
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="sk-test", model="test-model"),
        memory=NoMemoryConfig(),
        gateway=GatewayConfig(
            group_batch=GroupBatchConfig(enabled=True, window_s=60, max_reply=2, prefix="#", max_buffer=30)
        ),
    )
    w = Waifu(config, paths=paths, localmode=True)
    try:
        w._utility_ai._provider = FakeProvider(lambda *_a: _turn("[1]"))

        dispatched: list[IncomingRequest] = []

        async def capture(req: IncomingRequest) -> None:
            dispatched.append(req)

        w.gateway.dispatch = capture  # type: ignore[method-assign]
        adapter = DiscordAdapter(token="fake-token", group_sessions_per_user=False)
        w.mount(adapter)
        adapter._core = w.gateway

        bot_user = SimpleNamespace(id=999, display_name="Bot")
        channel = SimpleNamespace(id=42)

        def fake_message(user_id: int, name: str, content: str, *, mentions=()) -> SimpleNamespace:
            return SimpleNamespace(
                author=SimpleNamespace(id=user_id, display_name=name),
                channel=channel,
                clean_content=content,
                mentions=list(mentions),
                reference=None,
                attachments=[],
            )

        await adapter._handle_message(fake_message(1, "Alice", "random chat"), bot_user, is_dm=False)
        await adapter._handle_message(fake_message(2, "Bob", "anyone know Python?"), bot_user, is_dm=False)
        assert dispatched == []

        await w.group_batcher.flush("discord:channel:42")
        assert len(dispatched) == 1
        assert dispatched[0].content == "[群組訊息]\n[Bob]: anyone know Python?"
        assert dispatched[0].sender.display_name == "Bob"
        assert dispatched[0].metadata[RequestMeta.PRIORITY] == "low"

        # Prefix message clears pending batch and dispatches immediately
        await adapter._handle_message(fake_message(1, "Alice", "pending one"), bot_user, is_dm=False)
        await adapter._handle_message(fake_message(2, "Bob", "#quick question"), bot_user, is_dm=False)
        assert w.group_batcher.pending("discord:channel:42") == []
        assert dispatched[-1].content == "quick question"

        # @bot clears pending batch and dispatches immediately
        await adapter._handle_message(fake_message(1, "Alice", "pending two"), bot_user, is_dm=False)
        await adapter._handle_message(fake_message(2, "Bob", "@Bot hello", mentions=[bot_user]), bot_user, is_dm=False)
        assert w.group_batcher.pending("discord:channel:42") == []
        assert dispatched[-1].content == "@Bot hello"
    finally:
        await w.stop()

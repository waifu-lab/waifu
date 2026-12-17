import copy
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, List

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from hai.providers.providers import ProviderText, TurnResult

from waifu import Waifu
from waifu.config import AutoMemoryConfig, ContextConfig, PermissionsConfig, ProviderConfig, WaifuConfig
from waifu.router import include_routers
from waifu.store import AppPaths, FileMemoryStore
from waifu.store.models import MessageKind
from waifu_types import ConversationMode, IncomingRequest, RequestMeta, Sender, tool

pytestmark = pytest.mark.offline


class _RecordingProvider(ProviderText):
    def __init__(self, handler: Callable[[List[dict[str, Any]], int], TurnResult]) -> None:
        super().__init__(name="fake-main", api_key="k", base_url="http://fake", model="fake-model", temperature=0.0)
        self._handler = handler
        self.calls: list[list[dict[str, Any]]] = []

    async def call_once(self, messages, tools=None, system_prompt=None, on_chunk=None) -> TurnResult:  # noqa: ARG002
        snapshot = copy.deepcopy(messages)
        self.calls.append(snapshot)
        return self._handler(snapshot, len(self.calls))


def _req(cid: str, content: str) -> IncomingRequest:
    return IncomingRequest(
        conversation_id=cid,
        mode=ConversationMode.session,
        sender=Sender(user_id="owner", display_name="Owner"),
        source="test",
        content=content,
        metadata={RequestMeta.OWNER: True, RequestMeta.SKIP_AUTO_TITLE: True},
        reply_fn=lambda *_a, **_kw: None,
    )


async def test_file_backend_with_character_preserves_tool_calls_across_turns(tmp_dir: Path):
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()

    # Create a minimal character card so character="hikari" is active and auto backend -> FileMemoryStore
    char_dir = paths.characters_dir / "hikari"
    char_dir.mkdir(parents=True)
    (char_dir / "card.json").write_text(
        '{"name": "hikari", "description": "Helpful companion.", "first_mes": ""}',
        encoding="utf-8",
    )

    def _handle(_messages: list[dict[str, Any]], call_no: int) -> TurnResult:
        if call_no == 1:
            return TurnResult(
                content="",
                tool_calls=[
                    {
                        "id": "call_ping_1",
                        "type": "function",
                        "function": {"name": "ping", "arguments": "{}"},
                    }
                ],
                finish_reason="tool_calls",
                usage={"input": 10, "output": 5, "total": 15},
            )
        if call_no == 2:
            return TurnResult(
                content="Ping returned pong!",
                tool_calls=[],
                finish_reason="stop",
                usage={"input": 20, "output": 5, "total": 25},
            )
        return TurnResult(
            content=f"Follow-up #{call_no}",
            tool_calls=[],
            finish_reason="stop",
            usage={"input": 30, "output": 5, "total": 35},
        )

    provider = _RecordingProvider(_handle)
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="sk-test", model="test-model"),
        character="hikari",
        memory=AutoMemoryConfig(),
        context=ContextConfig(history_strategy="sliding"),
        permissions=PermissionsConfig(confirm_tools=[]),
    )

    w = Waifu(config, paths=paths, localmode=True)
    w._provider = provider
    w._agent_runner.provider = provider
    w.plugin_registry.add_tool(tool(name="ping", description="Return pong")(lambda: "pong"))
    assert isinstance(w._memory_hook.store, FileMemoryStore)

    await w.start()
    try:
        cid = "ws:tool-calls-regression"
        resp1 = await w.dispatch(_req(cid, "please ping"))
        assert resp1.content == "Ping returned pong!"

        # Turn 2: FileMemoryStore exists on disk now; verify tool message still preceded by assistant tool_calls
        resp2 = await w.dispatch(_req(cid, "thanks, what happened?"))
        assert resp2.content == "Follow-up #3"

        turn2_msgs = provider.calls[2]
        tool_indices = [i for i, m in enumerate(turn2_msgs) if m.get("role") == "tool"]
        assert len(tool_indices) == 1
        prev_msg = turn2_msgs[tool_indices[0] - 1]
        assert prev_msg["role"] == "assistant"
        assert prev_msg["tool_calls"][0]["id"] == "call_ping_1"

        # Turn 3 after session eviction (DB reload): tool_calls still intact
        w.gateway.session_manager.delete(cid)
        resp3 = await w.dispatch(_req(cid, "one more check"))
        assert resp3.content == "Follow-up #4"

        turn3_msgs = provider.calls[3]
        tool_indices_3 = [i for i, m in enumerate(turn3_msgs) if m.get("role") == "tool"]
        assert len(tool_indices_3) == 1
        prev_msg_3 = turn3_msgs[tool_indices_3[0] - 1]
        assert prev_msg_3["role"] == "assistant"
        assert prev_msg_3["tool_calls"][0]["id"] == "call_ping_1"
    finally:
        await w.stop()


def test_new_command_resets_provider_history_while_preserving_db_messages(tmp_dir: Path):
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()

    provider = _RecordingProvider(
        lambda _msgs, call_no: TurnResult(
            content=f"reply {call_no}",
            tool_calls=[],
            finish_reason="stop",
            usage={"input": 10, "output": 5, "total": 15},
        )
    )
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="sk-test", model="test-model"),
        context=ContextConfig(history_strategy="summary"),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        w = Waifu(config, paths=paths, localmode=True)
        w._provider = provider
        w._agent_runner.provider = provider
        include_routers(
            app,
            conversation_store=w.conversation_store,
            compactor=w.compactor,
            plan_store=w.plan_store,
        )
        app.state.waifu = w
        await w.start()
        yield
        await w.stop()

    with TestClient(FastAPI(lifespan=lifespan)) as client:
        w: Waifu = client.app.state.waifu
        cid = "conv:slash-new"

        r1 = client.portal.call(w.dispatch, _req(cid, "old secret topic"))
        assert r1.content == "reply 1"

        r_new = client.portal.call(w.dispatch, _req(cid, "/new"))
        assert "new context" in r_new.content.lower()

        r2 = client.portal.call(w.dispatch, _req(cid, "brand new topic"))
        assert r2.content == "reply 2"

        # Provider on turn 2 must ONLY see the new user message (no old messages, no summary header)
        turn2_msgs = provider.calls[1]
        assert len(turn2_msgs) == 1
        assert turn2_msgs[0]["role"] == "user"
        assert "brand new topic" in str(turn2_msgs[0]["content"])
        assert "old secret topic" not in str(turn2_msgs)
        assert "[先前對話摘要]" not in str(turn2_msgs)

        # GET /conversations/{id}/messages still returns full history including the reset summary row
        res = client.get(f"/conversations/{cid}/messages")
        assert res.status_code == 200
        ui_msgs = res.json()
        assert [m["kind"] for m in ui_msgs] == [
            MessageKind.MESSAGE,
            MessageKind.MESSAGE,
            MessageKind.SUMMARY,
            MessageKind.MESSAGE,
            MessageKind.MESSAGE,
        ]
        all_texts = [p.get("text", "") for m in ui_msgs for p in m["parts"]]
        assert "old secret topic" in all_texts
        assert "reply 1" in all_texts
        assert "brand new topic" in all_texts
        assert "reply 2" in all_texts

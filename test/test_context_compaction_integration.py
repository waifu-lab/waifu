from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from hai.providers.providers import ProviderText, TurnResult

from waifu.config import ContextConfig, NoMemoryConfig, ProviderConfig, WaifuConfig
from waifu.router import include_routers
from waifu.store import AppPaths
from waifu.store.models import MessageKind
from waifu.waifu import Waifu
from waifu_types import AssistantMessage, ConversationMode, EventName, IncomingRequest, RequestMeta, Sender

pytestmark = pytest.mark.offline


class _FakeUtilityProvider(ProviderText):
    def __init__(self, replies: list[str] | None = None, *, fail: bool = False) -> None:
        super().__init__(name="fake-util", api_key="k", base_url="http://fake", model="fake", temperature=0.0)
        self._replies = list(replies or [])
        self._fail = fail
        self.prompts: list[str] = []

    async def call_once(self, messages, tools=None, system_prompt=None, on_chunk=None) -> TurnResult:  # noqa: ARG002
        self.prompts.append(messages[0]["content"])
        if self._fail:
            raise RuntimeError("utility provider down")
        text = self._replies.pop(0) if self._replies else "Summary default"
        return TurnResult(
            content=text,
            tool_calls=[],
            finish_reason="stop",
            usage={"input": 10, "output": 5, "total": 15},
        )


def _make_waifu(
    tmp_dir,
    *,
    context: ContextConfig,
    util_provider: _FakeUtilityProvider,
    last_inputs: list[int] | None = None,
):
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="sk-test", model="test-model"),
        memory=NoMemoryConfig(),
        context=context,
    )
    w = Waifu(config, paths=paths, localmode=True)
    w._utility_ai._provider = util_provider
    seen_histories: list[list] = []
    usage_queue = list(last_inputs or [])

    async def fake_run(ctx, system_prompt, tools, context_manager, output_stream, observer):  # noqa: ARG001
        seen_histories.append(list(context_manager.history))
        reply = AssistantMessage(content=f"reply #{len(seen_histories)}")
        context_manager.append(reply)
        last_in = usage_queue.pop(0) if usage_queue else 20
        trace = SimpleNamespace(
            start_time="",
            end_time="",
            duration_ms=0.0,
            token_usage=SimpleNamespace(input=last_in * 2, output=5, total=last_in * 2 + 5, last_input=last_in),
            inner_iterations=1,
            outer_retries=0,
            outcome=None,
            tool_calls=[],
            verifications=[],
            session_id=None,
        )
        return SimpleNamespace(messages=list(context_manager.history), trace=trace)

    w._agent_runner.run = fake_run  # type: ignore[method-assign]
    return w, seen_histories


def _req(cid: str, content: str, events: list | None = None) -> IncomingRequest:
    return IncomingRequest(
        conversation_id=cid,
        mode=ConversationMode.session,
        sender=Sender(user_id="u1", display_name="Alice"),
        source="test",
        content=content,
        metadata={RequestMeta.SKIP_AUTO_TITLE: True},
        reply_fn=lambda _r=None, **kw: events.append(kw["event"]) if events is not None and kw.get("event") else None,
    )


async def test_auto_compaction_rolling_summary_and_events(tmp_dir):
    util = _FakeUtilityProvider(["First summary of turns 1-2.", "Second rolling summary."])
    w, seen = _make_waifu(
        tmp_dir,
        context=ContextConfig(
            history_strategy="summary",
            context_token_budget=100,
            compact_threshold=0.8,  # triggers when > 80 tokens
            compact_keep_messages=2,
        ),
        util_provider=util,
        last_inputs=[40, 90, 50, 95, 45],
    )
    try:
        cid = "conv:compact"
        events: list = []

        # Turn 1 (last_input=40) & Turn 2 (last_input=90): no compaction before turn 2
        await w.dispatch(_req(cid, "turn 1", events))
        await w.dispatch(_req(cid, "turn 2", events))
        assert events == []

        # Verify context_tokens persisted separately from summed input_tokens
        db_msgs = w.conversation_store.get_messages(cid, limit=0)
        assert db_msgs[-1].context_tokens == 90
        assert db_msgs[-1].input_tokens == 180

        # Turn 3: prior context_tokens=90 > 80 -> auto-compacts turns 1..2 (summarizes first 2, keeps last 2)
        await w.dispatch(_req(cid, "turn 3", events))
        assert len(events) == 1
        assert events[0].event == EventName.CONTEXT_COMPACTED
        assert events[0].data["before_tokens"] == 90
        assert events[0].data["summarized_messages"] == 2
        assert events[0].data["after_tokens"] < 90

        # Old messages are NOT deleted in DB; summary row is stored with kind="summary"
        all_msgs = w.conversation_store.get_messages(cid, limit=0)
        assert [m.kind for m in all_msgs].count(MessageKind.SUMMARY) == 1
        assert len([m for m in all_msgs if m.kind == MessageKind.MESSAGE]) == 6  # 3 turns * 2

        # get_llm_messages returns summary user message + tail after cutoff
        llm_msgs = w.conversation_store.get_llm_messages(cid, limit=0)
        assert llm_msgs[0]["role"] == "user"
        assert "[先前對話摘要]\nFirst summary of turns 1-2." in llm_msgs[0]["content"][0]["text"]
        assert len(llm_msgs) == 5  # summary + 2 kept + turn 3 user/assistant

        # Turn 3 LLM context started with the summary
        assert "[先前對話摘要]\nFirst summary of turns 1-2." in seen[2][0].content[0]["text"]

        # Turn 4 sets last_input=95; Turn 5 triggers SECOND rolling compaction including First summary!
        await w.dispatch(_req(cid, "turn 4", events))
        await w.dispatch(_req(cid, "turn 5", events))
        assert len(events) == 2
        assert len(util.prompts) == 2
        assert "## 先前摘要" in util.prompts[1]
        assert "First summary of turns 1-2." in util.prompts[1]

        llm_msgs_2 = w.conversation_store.get_llm_messages(cid, limit=0)
        assert "[先前對話摘要]\nSecond rolling summary." in llm_msgs_2[0]["content"][0]["text"]
    finally:
        await w.stop()


async def test_compaction_error_propagates_without_silent_fallback(tmp_dir):
    util = _FakeUtilityProvider(fail=True)
    w, _ = _make_waifu(
        tmp_dir,
        context=ContextConfig(
            history_strategy="summary",
            context_token_budget=None,
            max_history_messages=2,
            compact_keep_messages=1,
        ),
        util_provider=util,
    )
    try:
        cid = "conv:fail"
        await w.dispatch(_req(cid, "msg 1"))
        with pytest.raises(RuntimeError, match="utility provider down"):
            await w.dispatch(_req(cid, "msg 2"))
    finally:
        await w.stop()


def test_compact_command_and_conversation_api(tmp_dir):
    util = _FakeUtilityProvider(["Manual API summary.", "Slash command summary."])

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        w, _ = _make_waifu(
            tmp_dir,
            context=ContextConfig(history_strategy="sliding", compact_keep_messages=2),
            util_provider=util,
            last_inputs=[30, 60, 80, 100],
        )
        app.state.waifu = w
        include_routers(
            app,
            conversation_store=w.conversation_store,
            compactor=w.compactor,
            plan_store=w.plan_store,
        )
        yield
        await w.stop()

    with TestClient(FastAPI(lifespan=lifespan)) as client:
        w: Waifu = client.app.state.waifu
        cid = "conv:api"

        # 1 turn = 2 messages <= keep(2) -> POST /compact returns 400
        client.portal.call(w.dispatch, _req(cid, "hello"))
        res_too_few = client.post(f"/conversations/{cid}/compact")
        assert res_too_few.status_code == 400

        # Add second turn (4 messages > keep(2))
        client.portal.call(w.dispatch, _req(cid, "second"))
        conv_info = client.get(f"/conversations/{cid}").json()
        assert conv_info["context_tokens"] == 60

        res_ok = client.post(f"/conversations/{cid}/compact")
        assert res_ok.status_code == 200
        body = res_ok.json()
        assert body["id"] == cid
        assert body["before_tokens"] == 60
        assert body["summarized_messages"] == 2

        # GET /messages exposes all messages with kind="summary" on the summary row
        ui_msgs = client.get(f"/conversations/{cid}/messages").json()
        assert [m["kind"] for m in ui_msgs] == ["message", "message", "message", "message", "summary"]

        # Add more turns and invoke /compact chat command
        client.portal.call(w.dispatch, _req(cid, "third"))
        cmd_events: list = []
        resp = client.portal.call(w.dispatch, _req(cid, "/compact", cmd_events))
        assert "Compacted" in resp.content
        assert len(cmd_events) == 1
        assert cmd_events[0].event == EventName.CONTEXT_COMPACTED
        assert len(util.prompts) == 2
        assert "Manual API summary." in util.prompts[1]

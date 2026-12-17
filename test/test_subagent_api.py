import asyncio
import inspect
import json
from contextlib import asynccontextmanager

import pytest
from conftest import make_request
from fastapi import FastAPI
from fastapi.testclient import TestClient
from hai.providers.providers import ProviderText, TurnResult
from hai.tool import Tool

from waifu.agent.subagent import SubAgentSpec
from waifu.config import NoMemoryConfig, PermissionsConfig, ProviderConfig, WaifuConfig
from waifu.router import include_routers
from waifu.store import AppPaths
from waifu.waifu import Waifu
from waifu_types import Event, EventName, RequestMeta

pytestmark = pytest.mark.offline


class FakeProvider(ProviderText):
    def __init__(self, handler, *, model: str = "fake") -> None:
        super().__init__(name=model, api_key="k", base_url="http://fake", model=model, temperature=0.0)
        self._handler = handler
        self.calls: list[dict] = []

    async def call_once(self, messages, tools=None, system_prompt=None, on_chunk=None) -> TurnResult:
        entry = {
            "messages": messages,
            "tools": [t.name for t in (tools or [])],
            "system_prompt": system_prompt,
            "on_chunk": on_chunk,
        }
        self.calls.append(entry)
        res = self._handler(entry, len(self.calls))
        if inspect.isawaitable(res):
            return await res
        return res


def _turn(content: str = "", tool_calls: list | None = None) -> TurnResult:
    return TurnResult(
        content=content,
        tool_calls=tool_calls or [],
        finish_reason="tool_calls" if tool_calls else "stop",
        usage={"input": 1, "output": 1, "total": 2},
    )


def test_agents_management_api_crud(tmp_dir):
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="sk-test", model="test-model"),
        memory=NoMemoryConfig(),
    )

    @asynccontextmanager
    async def lifespan(app):
        w = Waifu(config, paths=paths, localmode=True)
        app.state.waifu = w
        include_routers(app, agent_registry=w.agent_registry)
        yield
        await w.stop()

    with TestClient(FastAPI(lifespan=lifespan)) as client:
        assert client.get("/agents").json() == []
        assert client.get("/agents/researcher").status_code == 404

        body = {
            "description": "Research topics",
            "model": "utility",
            "tools": ["websearch", "webfetch"],
            "max_iterations": 6,
            "verifier": "checker",
            "prompt": "Find accurate sources.",
        }
        res = client.put("/agents/researcher", json=body)
        assert res.status_code == 200
        expected = {"name": "researcher", **body}
        assert res.json() == expected
        assert (paths.agents_dir / "researcher.md").is_file()

        assert client.get("/agents").json() == [expected]
        assert client.get("/agents/researcher").json() == expected
        assert client.post("/agents/reload").json() == {"status": "reloaded", "count": 1}
        assert client.get("/agents/researcher").json() == expected

        assert client.put("/agents/bad name!", json=body).status_code == 400

        assert client.delete("/agents/researcher").json() == {"status": "deleted", "name": "researcher"}
        assert not (paths.agents_dir / "researcher.md").exists()
        assert client.get("/agents/researcher").status_code == 404
        assert client.delete("/agents/researcher").status_code == 404


async def test_waifu_delegate_confirmation_history_and_interrupt(tmp_dir):
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="sk-test", model="test-model"),
        memory=NoMemoryConfig(),
        permissions=PermissionsConfig(confirm_tools=["danger"], approval_timeout_s=5),
    )
    w = Waifu(config, paths=paths, localmode=True)
    try:
        danger_calls: list[str] = []
        w.plugin_registry.add_tool(Tool("danger", "Dangerous action", {}, lambda: danger_calls.append("ran") or "ok"))
        w.agent_registry.put(
            SubAgentSpec(
                name="worker",
                description="Runs dangerous tool",
                model="utility",
                tools=["danger"],
                prompt="Run danger once.",
            )
        )

        def main_handler(_call, count):
            if count == 1:
                return _turn(
                    tool_calls=[
                        {
                            "id": "call-delegate",
                            "type": "function",
                            "function": {
                                "name": "delegate",
                                "arguments": json.dumps({"agent": "worker", "task": "do it"}),
                            },
                        }
                    ]
                )
            return _turn("Main persona: all done!")

        def sub_handler(_call, count):
            if count == 1:
                return _turn(
                    tool_calls=[
                        {"id": "call-danger", "type": "function", "function": {"name": "danger", "arguments": "{}"}}
                    ]
                )
            return _turn("SUB_INTERNAL_RESULT")

        w._agent_runner.provider = FakeProvider(main_handler, model="main")
        w._sub_agent_runner.main_provider = w._agent_runner.provider
        w._sub_agent_runner.utility_provider = FakeProvider(sub_handler, model="utility")

        events: list[Event] = []
        approvals_seen: list[str] = []

        def reply(_resp=None, *, chunk=None, event=None):
            del chunk
            if event is None:
                return
            events.append(event)
            if event.event == EventName.APPROVAL_REQUESTED:
                approvals_seen.append(event.data["tool"])
                w.approval_service.decide(event.data["id"], True, event.data["action_hash"])

        req = make_request("please run it", conversation_id="room:1")
        req.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
        req.reply_fn = reply

        response = await w.dispatch(req)
        assert response.content == "Main persona: all done!"
        assert approvals_seen == ["danger"]
        assert danger_calls == ["ran"]
        assert any(e.event == EventName.DELEGATE_STARTED and e.data["agent"] == "worker" for e in events)
        assert any(
            e.event == EventName.TOOL_CALL and e.data.get("agent") == "worker" and e.data["name"] == "danger"
            for e in events
        )
        assert any(
            e.event == EventName.DELEGATE_FINISHED and e.data == {"agent": "worker", "outcome": "completed"}
            for e in events
        )

        stored = w.conversation_store.get_llm_messages("room:1", limit=0)
        assert all(m.get("content") != "Run danger once." for m in stored)
        assert not any(m.get("role") == "assistant" and m.get("content") == "SUB_INTERNAL_RESULT" for m in stored)

        # Interrupting main request via gateway cancels running sub-agent
        sub_started = asyncio.Event()
        sub_cancelled = False

        async def blocking_sub(_call, _count):
            nonlocal sub_cancelled
            sub_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                sub_cancelled = True
                raise
            return _turn("never")

        w._agent_runner.provider = FakeProvider(
            lambda _c, _n: _turn(
                tool_calls=[
                    {
                        "id": "call-slow",
                        "type": "function",
                        "function": {
                            "name": "delegate",
                            "arguments": json.dumps({"agent": "worker", "task": "hang"}),
                        },
                    }
                ]
            ),
            model="main",
        )
        w._sub_agent_runner.utility_provider = FakeProvider(blocking_sub, model="utility")

        req2 = make_request("hang now", conversation_id="room:2")
        req2.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
        dispatch_task = asyncio.create_task(w.dispatch(req2))
        await sub_started.wait()
        await w.gateway.interrupt("room:2")
        with pytest.raises(asyncio.CancelledError):
            await dispatch_task
        assert sub_cancelled is True
    finally:
        await w.stop()

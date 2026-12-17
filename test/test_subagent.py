import asyncio
import inspect
import json
from unittest.mock import Mock

import pytest
from conftest import make_request
from hai.providers.providers import ProviderText, TurnResult
from hai.tool import Tool

from waifu.agent.subagent import AgentRegistry, SubAgentRunner, SubAgentSpec, make_delegate_tools
from waifu.config import PermissionsConfig
from waifu.service.approval import ApprovalService
from waifu.service.permission import PermissionService, ToolCallService
from waifu_types import Event, EventName, RequestMeta

pytestmark = pytest.mark.unit


class FakeProvider(ProviderText):
    def __init__(self, handler, *, model: str = "fake-main") -> None:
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


def test_registry_load_skips_malformed_and_supports_put_delete(tmp_dir):
    agents_dir = tmp_dir / "agents"
    agents_dir.mkdir()
    (agents_dir / "researcher.md").write_text(
        "---\n"
        "name: researcher\n"
        "description: 查資料並整理重點\n"
        "model: utility        # main | utility\n"
        "tools: [websearch, webfetch]\n"
        "max_iterations: 6\n"
        "verifier: checker     # optional\n"
        "---\n"
        "You are a focused researcher.\n",
        encoding="utf-8",
    )
    (agents_dir / "broken.md").write_text("---\nname: broken\nmodel: nope\n---\nbody\n", encoding="utf-8")

    registry = AgentRegistry(agents_dir)
    assert registry.load() == 1
    spec = registry.get("researcher")
    assert spec is not None
    assert spec.description == "查資料並整理重點"
    assert spec.model == "utility"
    assert spec.tools == ["websearch", "webfetch"]
    assert spec.max_iterations == 6
    assert spec.verifier == "checker"
    assert spec.prompt.strip() == "You are a focused researcher."
    assert registry.get("broken") is None

    saved = registry.put(
        SubAgentSpec(
            name="checker",
            description="Review answers",
            model="main",
            tools=[],
            max_iterations=2,
            prompt="Check accuracy.",
        )
    )
    assert saved.path == agents_dir / "checker.md"
    assert saved.path.is_file()
    assert registry.reload() == 2
    assert registry.get("checker") is not None

    assert registry.delete("checker") is True
    assert not (agents_dir / "checker.md").exists()
    assert registry.delete("checker") is False
    assert len(registry) == 1


def test_delegate_tool_absent_when_empty_and_lists_agents_when_present(tmp_dir):
    registry = AgentRegistry(tmp_dir / "agents")
    provider = FakeProvider(lambda _c, _n: _turn("ok"))
    runner = SubAgentRunner(registry, main_provider=provider)
    calls = ToolCallService(
        PermissionService(PermissionsConfig()),
        ApprovalService(10),
        Mock(),
        tool_providers=[lambda req, visible: make_delegate_tools(runner, req, visible)],
    )

    req = make_request("hi")
    req.metadata[RequestMeta.OWNER] = True
    assert calls.tools_for(req, []) == []

    registry.put(SubAgentSpec(name="alpha", description="First helper"))
    registry.put(SubAgentSpec(name="beta", description="Second helper"))
    (delegate,) = calls.tools_for(req, [])
    assert delegate.name == "delegate"
    assert delegate.parameters["properties"]["agent"]["enum"] == ["alpha", "beta"]
    assert "alpha" in delegate.description and "First helper" in delegate.description
    assert "beta" in delegate.description and "Second helper" in delegate.description


async def test_delegate_tool_intersection_no_recursion_events_and_model_selection(tmp_dir):
    registry = AgentRegistry(tmp_dir / "agents")
    registry.put(
        SubAgentSpec(
            name="researcher",
            description="Search web",
            model="utility",
            tools=["websearch", "boom", "shell", "delegate"],
            max_iterations=4,
            prompt="Research carefully.",
        )
    )
    registry.put(SubAgentSpec(name="writer", description="Write text", model="main", prompt="Write cleanly."))

    def utility_handler(_call, count):
        if count == 1:
            return _turn(
                tool_calls=[
                    {"id": "tc-1", "type": "function", "function": {"name": "websearch", "arguments": '{"q":"waifu"}'}}
                ]
            )
        if count == 2:
            return _turn(
                tool_calls=[{"id": "tc-2", "type": "function", "function": {"name": "boom", "arguments": "{}"}}]
            )
        return _turn("Research summary: waifu works.")

    main_provider = FakeProvider(lambda _c, _n: _turn("Polished draft."), model="main-model")
    utility_provider = FakeProvider(utility_handler, model="utility-model")
    runner = SubAgentRunner(registry, main_provider=main_provider, utility_provider=utility_provider)

    calls = ToolCallService(
        PermissionService(PermissionsConfig(public_tools=["websearch", "webfetch", "boom", "delegate"])),
        ApprovalService(10),
        Mock(),
        tool_providers=[lambda req, visible: make_delegate_tools(runner, req, visible)],
    )

    def _boom() -> str:
        raise RuntimeError("kaboom")

    base_tools = [
        Tool("websearch", "", {}, lambda q: f"hits:{q}"),
        Tool("webfetch", "", {}, lambda: "page"),
        Tool("boom", "", {}, _boom),
        Tool("shell", "", {}, lambda: "secret"),
    ]

    events: list[Event] = []
    req = make_request("help")
    req.reply_fn = lambda *, event: events.append(event)

    tools = {t.name: t for t in calls.tools_for(req, base_tools)}
    result = await tools["delegate"].invoke(json.dumps({"agent": "researcher", "task": "look up waifu"}))
    assert result == "Research summary: waifu works."

    assert len(main_provider.calls) == 0
    assert len(utility_provider.calls) == 3
    assert utility_provider.calls[0]["tools"] == ["websearch", "boom"]
    assert utility_provider.calls[0]["on_chunk"] is None

    assert events[0] == Event(event=EventName.DELEGATE_STARTED, data={"agent": "researcher", "task": "look up waifu"})
    tool_events = [e for e in events if e.event in (EventName.TOOL_CALL, EventName.TOOL_RESULT, EventName.TOOL_ERROR)]
    assert [e.event for e in tool_events] == [
        EventName.TOOL_CALL,
        EventName.TOOL_RESULT,
        EventName.TOOL_CALL,
        EventName.TOOL_ERROR,
        EventName.TOOL_RESULT,
    ]
    assert all(e.data["agent"] == "researcher" for e in tool_events)
    assert events[-1] == Event(event=EventName.DELEGATE_FINISHED, data={"agent": "researcher", "outcome": "completed"})

    writer_out = await tools["delegate"].invoke(json.dumps({"agent": "writer", "task": "write intro"}))
    assert writer_out == "Polished draft."
    assert len(main_provider.calls) == 1
    assert main_provider.calls[0]["tools"] == []


async def test_delegate_verifier_retries_on_failure(tmp_dir):
    registry = AgentRegistry(tmp_dir / "agents")
    registry.put(
        SubAgentSpec(
            name="researcher",
            description="Researcher",
            model="main",
            verifier="checker",
            prompt="Answer thoroughly.",
        )
    )
    registry.put(
        SubAgentSpec(
            name="checker",
            description="Verifier",
            model="utility",
            tools=["websearch"],
            prompt="Verify citations.",
        )
    )

    def main_handler(_call, count):
        if count == 1:
            return _turn("Uncited claim.")
        return _turn("Cited claim [source].")

    def checker_handler(_call, count):
        if count == 1:
            return _turn('{"pass": false, "reason": "missing citation"}')
        return _turn('{"pass": true, "reason": "citation present"}')

    main_provider = FakeProvider(main_handler, model="main")
    utility_provider = FakeProvider(checker_handler, model="utility")
    runner = SubAgentRunner(registry, main_provider=main_provider, utility_provider=utility_provider)

    events: list[Event] = []
    req = make_request("check")
    req.reply_fn = lambda *, event: events.append(event)

    out = await runner.run("researcher", "explain X", req, [Tool("websearch", "", {}, lambda: "x")])
    assert out == "Cited claim [source]."
    assert len(main_provider.calls) == 2
    assert len(utility_provider.calls) == 2
    assert all(call["tools"] == [] for call in utility_provider.calls)
    first_verify_text = utility_provider.calls[0]["messages"][0]["content"][0]["text"]
    assert "explain X" in first_verify_text and "Uncited claim." in first_verify_text
    retry_msg = main_provider.calls[1]["messages"][-1]["content"][0]["text"]
    assert "missing citation" in retry_msg
    assert events[-1] == Event(event=EventName.DELEGATE_FINISHED, data={"agent": "researcher", "outcome": "completed"})


async def test_delegate_cancellation_cancels_subagent(tmp_dir):
    registry = AgentRegistry(tmp_dir / "agents")
    registry.put(SubAgentSpec(name="slow", description="Slow worker", model="main"))

    started = asyncio.Event()
    sub_cancelled = False

    async def slow_handler(_call, _count):
        nonlocal sub_cancelled
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            sub_cancelled = True
            raise
        return _turn("unreachable")

    runner = SubAgentRunner(registry, main_provider=FakeProvider(slow_handler))
    events: list[Event] = []
    req = make_request("go")
    req.reply_fn = lambda *, event: events.append(event)

    task = asyncio.create_task(runner.run("slow", "wait forever", req, []))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert sub_cancelled is True
    assert events == [
        Event(event=EventName.DELEGATE_STARTED, data={"agent": "slow", "task": "wait forever"}),
        Event(event=EventName.DELEGATE_FINISHED, data={"agent": "slow", "outcome": "cancelled"}),
    ]

import asyncio
import json
import sys
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, List, Optional

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from shuvi.types import ExecutionTrace, TokenUsage

from waifu import Waifu
from waifu.config import PermissionsConfig, ProviderConfig, WaifuConfig, WorkerConfig
from waifu.gateway.adapters.websocket import WebSocketAdapter
from waifu.router import include_routers
from waifu.store import AppPaths
from waifu.store.models import WorkerTask
from waifu_types import (
    AssistantMessage,
    ConversationMode,
    Event,
    EventName,
    HookContext,
    IncomingRequest,
    RequestMeta,
    Sender,
)

pytestmark = pytest.mark.offline


@pytest.fixture(autouse=True)
def _skip_forced_worker_approval(monkeypatch):
    # 這裡測的是 worker 流程本身，核准流程由 test_approval_api 涵蓋
    monkeypatch.setattr("waifu.service.permission._ALWAYS_CONFIRM", frozenset())


@dataclass
class _FakeAgentResult:
    messages: List[Any]
    trace: ExecutionTrace = field(
        default_factory=lambda: ExecutionTrace(
            start_time="2026-01-01T00:00:00Z",
            token_usage=TokenUsage(input=10, output=10, last_input=10),
        )
    )


class _ScriptedAgentRunner:
    def __init__(self, handler: Callable[[HookContext, str, list[Any]], Any]) -> None:
        self._handler = handler
        self.seen_prompts: list[str] = []

    async def run(self, ctx: HookContext, system_prompt: str, tools: Any, context_manager: Any, *_args: Any) -> Any:
        self.seen_prompts.append(system_prompt)
        reply = await self._handler(ctx, system_prompt, list(tools))
        assistant_msg = AssistantMessage(content=reply)
        context_manager.history.append(assistant_msg)
        return _FakeAgentResult(messages=[assistant_msg])


def _make_config(
    workers: Optional[List[WorkerConfig]] = None, confirm_tools: Optional[List[str]] = None
) -> WaifuConfig:
    perms = PermissionsConfig() if confirm_tools is None else PermissionsConfig(confirm_tools=confirm_tools)
    return WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="sk-test", model="test-model"),
        permissions=perms,
        workers=workers or [],
    )


def test_plan_tool_persistence_event_prompt_and_api(tmp_dir: Path):
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = _make_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        w = Waifu(config, paths=paths, localmode=True)
        app.state.waifu = w
        include_routers(
            app,
            conversation_store=w.conversation_store,
            compactor=w.compactor,
            plan_store=w.plan_store,
        )
        await w.start()
        yield
        await w.stop()

    with TestClient(FastAPI(lifespan=lifespan)) as client:
        w: Waifu = client.app.state.waifu
        cid = "conv:plan"
        client.portal.call(w.conversation_store.create_with_id, cid, "Plan Test")

        events: list[Event] = []

        async def _capture_reply(_response=None, *, chunk=None, event=None):
            del chunk
            if event is not None:
                events.append(event)

        req = IncomingRequest(
            conversation_id=cid,
            mode=ConversationMode.session,
            sender=Sender(user_id="owner", display_name="Owner"),
            source="test",
            content="make a plan",
            metadata={RequestMeta.OWNER: True},
            reply_fn=_capture_reply,
        )

        async def _run_plan_checks():
            tools = {t.name: t for t in w._tool_calls.tools_for(req, [])}
            assert "plan" in tools
            plan_tool = tools["plan"]

            items = [
                {"content": "Step 1", "status": "completed"},
                {"content": "Step 2", "status": "in_progress"},
                {"content": "Step 3", "status": "pending"},
            ]
            out = await plan_tool.invoke(json.dumps({"items": items}))
            assert "Plan updated" in out
            assert len(events) == 1
            assert events[0].event == EventName.PLAN_UPDATED
            assert events[0].data == {"items": items}

            session = w.gateway.session_manager.get_or_create(cid)
            ctx = HookContext(request=req, session=session, messages=[])
            prompt = w._context_builder.build_system_prompt_layers(ctx).render_runtime()
            assert "## Current plan" in prompt
            assert "- [in_progress] Step 2" in prompt

            # Reject >1 in_progress and return error string without mutating DB or emitting event
            bad = [
                {"content": "A", "status": "in_progress"},
                {"content": "B", "status": "in_progress"},
            ]
            err_out = await plan_tool.invoke(json.dumps({"items": bad}))
            assert err_out.startswith("Error:")
            assert len(events) == 1
            assert w.plan_store.get(cid) == items

            # Overwrite with all completed -> disappears from runtime prompt
            done_items = [
                {"content": "Step 1", "status": "completed"},
                {"content": "Step 2", "status": "completed"},
                {"content": "Step 3", "status": "completed"},
            ]
            await plan_tool.invoke(json.dumps({"items": done_items}))
            assert len(events) == 2
            prompt_done = w._context_builder.build_system_prompt_layers(ctx).render_runtime()
            assert "## Current plan" not in prompt_done

        client.portal.call(_run_plan_checks)

        res = client.get(f"/conversations/{cid}/plan")
        assert res.status_code == 200
        assert res.json() == {
            "conversation_id": cid,
            "items": [
                {"content": "Step 1", "status": "completed"},
                {"content": "Step 2", "status": "completed"},
                {"content": "Step 3", "status": "completed"},
            ],
        }

        assert client.get("/conversations/missing/plan").status_code == 404


def _collect_ws_worker_dialogue(ws: Any, cid: str) -> list[dict[str, Any]]:
    received_events: list[dict[str, Any]] = []
    connected = ws.receive_json()
    assert connected["type"] == "connected"

    ws.send_json({"type": "chat", "conversation_id": cid, "content": "please build feature"})
    while True:
        msg = ws.receive_json()
        if msg["type"] == "done":
            assert msg["content"] == "Delegated to helper."
            break
        if msg["type"] == "event":
            received_events.append(msg)

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        msg = ws.receive_json()
        if msg["type"] != "event":
            continue
        received_events.append(msg)
        if msg["event"] == EventName.DIALOGUE:
            assert msg["data"]["text"] == "Worker finished and reported back!"
            return received_events
    raise AssertionError("Timed out waiting for proactive dialogue event")


def test_worker_assign_progress_completion_proactive_ws_and_api(tmp_dir: Path):
    script = tmp_dir / "echo_worker.py"
    script.write_text(
        "import sys, time\n"
        "task = sys.argv[1] if len(sys.argv) > 1 else ''\n"
        "print('step 1: starting ' + task, flush=True)\n"
        "time.sleep(0.15)\n"
        "print('step 2: finished ' + task, flush=True)\n",
        encoding="utf-8",
    )

    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = _make_config(
        workers=[
            WorkerConfig(
                name="helper",
                kind="command",
                description="Runs fake coding jobs",
                command=sys.executable,
                args=[str(script), "{prompt}"],
                cwd=str(tmp_dir),
            )
        ],
        confirm_tools=[],
    )

    assigned_task_ids: list[str] = []
    worker_result_seen: list[str] = []

    async def _handle_turn(ctx: HookContext, system_prompt: str, tools: list[Any]) -> str:
        assert "## External Coding Workers" in system_prompt
        assert "`helper`: Runs fake coding jobs" in system_prompt
        if ctx.request.metadata.get(RequestMeta.WORKER_RESULT):
            worker_result_seen.append(ctx.request.content)
            return "Worker finished and reported back!"

        by_name = {t.name: t for t in tools}
        assert {"assign_worker", "worker_status", "cancel_worker"}.issubset(by_name)
        res = await by_name["assign_worker"].invoke(json.dumps({"worker": "helper", "task": "build feature"}))
        assigned_task_ids.append(res.split()[2])
        return "Delegated to helper."

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        w = Waifu(config, paths=paths, localmode=False)
        w._agent_runner = _ScriptedAgentRunner(_handle_turn)  # type: ignore[assignment]
        ws_adapter = WebSocketAdapter()
        w.mount(ws_adapter)
        for router in ws_adapter.routers():
            app.include_router(router)
        include_routers(
            app,
            conversation_store=w.conversation_store,
            compactor=w.compactor,
            plan_store=w.plan_store,
            worker_service=w.worker_service,
        )
        app.state.waifu = w
        await w.start()
        yield
        await w.stop()

    with TestClient(FastAPI(lifespan=lifespan), client=("127.0.0.1", 50000)) as client:
        cid = "conv:worker-ws"
        with client.websocket_connect("/ws") as ws:
            received_events = _collect_ws_worker_dialogue(ws, cid)

        assert len(assigned_task_ids) == 1
        task_id = assigned_task_ids[0]
        assert len(worker_result_seen) == 1
        assert "step 2: finished build feature" in worker_result_seen[0]

        progress_texts = [e["data"]["text"] for e in received_events if e["event"] == EventName.WORKER_PROGRESS]
        assert any("step 1: starting build feature" in t for t in progress_texts)
        assert any("step 2: finished build feature" in t for t in progress_texts)

        # Verify log file on disk
        log_file = paths.workers_dir / f"{task_id}.log"
        assert log_file.is_file()
        log_entries = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(log_entries) >= 2

        # Verify HTTP API endpoints
        workers_res = client.get("/workers")
        assert workers_res.status_code == 200
        workers_data = workers_res.json()
        assert len(workers_data) == 1
        assert workers_data[0]["name"] == "helper"
        assert workers_data[0]["available"] is True

        tasks_res = client.get(f"/workers/tasks?conversation_id={cid}")
        assert tasks_res.status_code == 200
        tasks_data = tasks_res.json()
        assert len(tasks_data) == 1
        assert tasks_data[0]["id"] == task_id
        assert tasks_data[0]["status"] == "succeeded"

        detail_res = client.get(f"/workers/tasks/{task_id}")
        assert detail_res.status_code == 200
        detail = detail_res.json()
        assert detail["status"] == "succeeded"
        assert "step 2: finished build feature" in (detail["result"] or "")
        assert len(detail["log"]) >= 2

        assert client.get("/workers/tasks/nonexistent").status_code == 404

        # Verify proactive completion message persisted to conversation history
        msgs_res = client.get(f"/conversations/{cid}/messages")
        assert msgs_res.status_code == 200
        texts = [p.get("text", "") for m in msgs_res.json() for p in m["parts"]]
        assert "Worker finished and reported back!" in texts


def test_worker_cancel_stop_interrupted_and_stale_startup(tmp_dir: Path):
    sleeper = tmp_dir / "sleep_worker.py"
    sleeper.write_text(
        "import time\nprint('sleeping', flush=True)\ntime.sleep(60)\n",
        encoding="utf-8",
    )

    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = _make_config(
        workers=[
            WorkerConfig(
                name="sleeper",
                kind="command",
                description="Long running sleeper",
                command=sys.executable,
                args=[str(sleeper)],
                cwd=str(tmp_dir),
            )
        ],
        confirm_tools=[],
    )

    req = IncomingRequest(
        conversation_id="conv:cancel",
        mode=ConversationMode.session,
        sender=Sender(user_id="owner", display_name="Owner"),
        source="test",
        content="run sleeper",
        metadata={RequestMeta.OWNER: True},
        reply_fn=lambda *a, **kw: None,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        w = Waifu(config, paths=paths, localmode=True)
        include_routers(app, worker_service=w.worker_service)
        app.state.waifu = w
        await w.start()
        yield
        await w.stop()

    interrupted_task_id = ""
    with TestClient(FastAPI(lifespan=lifespan)) as client:
        w: Waifu = client.app.state.waifu

        # 1. Cancel a running worker via HTTP API
        cancel_task_id = client.portal.call(w.worker_service.assign, "sleeper", "wait forever", None, req)
        assert client.get(f"/workers/tasks/{cancel_task_id}").json()["status"] == "running"

        cancel_res = client.post(f"/workers/tasks/{cancel_task_id}/cancel")
        assert cancel_res.status_code == 200
        assert cancel_res.json() == {"id": cancel_task_id, "status": "cancelled"}

        detail = client.get(f"/workers/tasks/{cancel_task_id}").json()
        assert detail["status"] == "cancelled"
        assert detail["finished_at"] is not None

        assert client.post("/workers/tasks/does-not-exist/cancel").status_code == 404

        # 2. Leave a second worker running when Waifu.stop() executes -> marked interrupted
        interrupted_task_id = client.portal.call(w.worker_service.assign, "sleeper", "stop test", None, req)
        assert client.get(f"/workers/tasks/{interrupted_task_id}").json()["status"] == "running"

    # 3. Verify interrupted_task_id persisted as interrupted & stale running task is marked on startup
    async def _verify_after_restart():
        w2 = Waifu(config, paths=paths, localmode=True)
        try:
            assert w2.worker_service.get_task(interrupted_task_id)["status"] == "interrupted"

            stale_row = WorkerTask.create(
                conversation_id="conv:stale",
                worker="sleeper",
                task="crashed before shutdown",
                cwd=str(tmp_dir),
                status="running",
            )
            await w2.start()
            stale_info = w2.worker_service.get_task(str(stale_row.id))
            assert stale_info["status"] == "interrupted"
            assert stale_info["finished_at"] is not None
        finally:
            await w2.stop()

    asyncio.run(_verify_after_restart())


def test_worker_offline_completion_without_active_client(tmp_dir: Path):
    script = tmp_dir / "quick_worker.py"
    script.write_text("print('offline ok', flush=True)\n", encoding="utf-8")

    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = _make_config(
        workers=[
            WorkerConfig(
                name="quick",
                kind="command",
                description="Quick worker",
                command=sys.executable,
                args=[str(script)],
                cwd=str(tmp_dir),
            )
        ],
        confirm_tools=[],
    )

    done_event = asyncio.Event()

    async def _handle_turn(ctx: HookContext, _prompt: str, _tools: list[Any]) -> str:
        if ctx.request.metadata.get(RequestMeta.WORKER_RESULT):
            done_event.set()
            return "Saved offline report."
        return "ok"

    async def _run():
        w = Waifu(config, paths=paths, localmode=True)
        w._agent_runner = _ScriptedAgentRunner(_handle_turn)  # type: ignore[assignment]
        await w.start()
        try:
            req = IncomingRequest(
                conversation_id="conv:offline",
                mode=ConversationMode.session,
                sender=Sender(user_id="ws:disconnected-token", display_name="User"),
                source="websocket",
                content="start",
                metadata={RequestMeta.OWNER: True},
                reply_fn=lambda *a, **kw: None,
            )
            task_id = w.worker_service.assign("quick", "do quick job", None, req)
            await asyncio.wait_for(done_event.wait(), timeout=10.0)
            # Wait briefly for DB persistence of assistant reply
            for _ in range(50):
                msgs = w.conversation_store.get_llm_messages("conv:offline", limit=0)
                if any(m.get("content") == "Saved offline report." for m in msgs):
                    break
                await asyncio.sleep(0.05)

            info = w.worker_service.get_task(task_id)
            assert info["status"] == "succeeded"
            assert info["result"] == "offline ok"
            msgs = w.conversation_store.get_llm_messages("conv:offline", limit=0)
            assert any(m.get("content") == "Saved offline report." for m in msgs)
        finally:
            await w.stop()

    asyncio.run(_run())

import hashlib
from contextlib import asynccontextmanager

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from hai.tool import Tool

from waifu.config import NoMemoryConfig, PermissionsConfig, ProviderConfig, WaifuConfig
from waifu.gateway.adapters import HTTPAdapter, WaifuNodeAdapter, WebSocketAdapter
from waifu.router import include_routers
from waifu.store import AppPaths
from waifu.waifu import Waifu
from waifu_types import EventName, OutgoingResponse

pytestmark = pytest.mark.offline


@pytest.fixture
def host():
    return "127.0.0.1"


@pytest.fixture
def client(tmp_dir, host):
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="sk-test", model="test-model"),
        memory=NoMemoryConfig(),
        permissions=PermissionsConfig(owners=["waifu_node:owner"], confirm_tools=["demo"], approval_timeout_s=5),
    )
    calls = []

    def demo(value):
        calls.append(value)
        return value

    async def run(ctx, _prompt, tools, *_args):
        request = ctx.request
        available = {tool.name: tool for tool in tools}
        if request.content == "list":
            result = ",".join(sorted(available))
        else:
            result = await available["demo"].invoke('{"value":"ok"}')
        return OutgoingResponse(
            request_id=request.request_id,
            conversation_id=request.conversation_id,
            source=request.source,
            content=result,
        )

    @asynccontextmanager
    async def lifespan(app):
        w = Waifu(config, paths=paths)
        w.plugin_registry.add_tool(Tool("demo", "", {}, demo))
        w._agent_runner.run = run
        app.state.calls = calls
        w.mount(WebSocketAdapter()).mount(HTTPAdapter()).mount(WaifuNodeAdapter())
        for adapter in w.gateway.adapters:
            for router in adapter.routers():
                app.include_router(router)
        include_routers(app, approval_service=w.approval_service, tool_audit=w.tool_audit, gateway=w.gateway)
        await w.gateway.start()
        yield
        await w.stop()

    with TestClient(FastAPI(lifespan=lifespan), client=(host, 50000)) as client:
        yield client


def _request(ws):
    assert ws.receive_json()["type"] == "connected"
    ws.send_json({"type": "chat", "request_id": "r", "conversation_id": "room", "content": "call"})
    event = ws.receive_json()
    assert event["event"] == EventName.APPROVAL_REQUESTED
    return event["data"]


def test_approval_hash_single_use_and_audit(client):
    with client.websocket_connect("/ws") as ws:
        data = _request(ws)
        pending = client.get("/approvals?status=pending").json()
        assert [item["id"] for item in pending] == [data["id"]]
        url = f"/approvals/{data['id']}/decide"
        assert client.post(url, json={"approve": True, "action_hash": "wrong"}).status_code == 409
        assert client.app.state.calls == []
        body = {"approve": True, "action_hash": data["action_hash"]}
        assert client.post(url, json=body).json()["status"] == "approved"
        assert client.post(url, json=body).status_code == 409
        assert ws.receive_json()["event"] == EventName.APPROVAL_RESOLVED
        assert ws.receive_json()["content"] == "ok"
    assert client.app.state.calls == ["ok"]
    assert client.get("/approvals").json() == []
    assert client.get("/audit/tool-calls?conversation_id=other").json() == []
    (row,) = client.get("/audit/tool-calls?conversation_id=room&limit=1").json()
    assert row["tool"] == "demo" and row["request_id"] == "r"
    assert row["args_sha256"] == hashlib.sha256(b'{"value":"ok"}').hexdigest()
    assert row["decision"] == "approved"
    assert row["approval_id"] == data["id"]
    assert row["latency_ms"] >= 0 and row["created_at"]
    assert row["error"] is False


def test_same_conversation_approve_bypasses_lane(client):
    with client.websocket_connect("/ws") as ws:
        data = _request(ws)
        ws.send_json({"type": "chat", "conversation_id": "room", "content": f"/approve {data['id']}"})
        assert "approved" in ws.receive_json()["content"]
        assert ws.receive_json()["data"]["status"] == "approved"
        assert ws.receive_json()["content"] == "ok"
    assert client.app.state.calls == ["ok"]


def test_websocket_deny(client):
    with client.websocket_connect("/ws") as ws:
        data = _request(ws)
        ws.send_json({"type": "approval", "id": data["id"], "approve": False, "action_hash": data["action_hash"]})
        assert ws.receive_json()["data"]["status"] == "rejected"
        assert ws.receive_json()["content"].startswith("[denied]")
    assert client.app.state.calls == []
    assert client.get("/audit/tool-calls").json()[0]["decision"] == "rejected"


@pytest.mark.parametrize("node_id", ["guest", "owner"])
def test_direct_node_tool_call_respects_permissions(client, node_id):
    with client.websocket_connect("/node") as ws:
        ws.send_json({"type": "node_hello", "protocol": "1", "node_id": node_id})
        assert ws.receive_json()["type"] == "node_welcome"
        ws.send_json({"type": "node_tool_call", "request_id": "n", "tool": "demo", "params": {"value": "ok"}})
        if node_id == "owner":
            data = ws.receive_json()["data"]
            response = client.post(
                f"/approvals/{data['id']}/decide", json={"approve": True, "action_hash": data["action_hash"]}
            )
            assert response.status_code == 200
            assert ws.receive_json()["event"] == EventName.APPROVAL_RESOLVED
        result = ws.receive_json()
        assert result["type"] == "node_tool_result"
        assert result["ok"] == (node_id == "owner")
    assert client.app.state.calls == (["ok"] if node_id == "owner" else [])
    (row,) = client.get("/audit/tool-calls").json()
    assert row["conversation_id"] == f"waifu_node:{node_id}"
    assert row["decision"] == ("approved" if node_id == "owner" else "rejected")


def test_pause_interrupts_wait_and_blocks_new_requests(client):
    with client.websocket_connect("/ws") as ws:
        data = _request(ws)
        assert client.post("/admin/pause").json() == {"paused": True}
        assert ws.receive_json()["data"] == {"id": data["id"], "status": "cancelled"}
        assert client.get("/approvals").json() == []
        assert client.get("/admin/state").json() == {"paused": True}
        ws.send_json({"type": "chat", "content": "list"})
        assert ws.receive_json()["content"] == "目前暫停中"
        assert client.post("/admin/resume").json() == {"paused": False}
        ws.send_json({"type": "chat", "content": "list"})
        assert "demo" in ws.receive_json()["content"]
    assert client.app.state.calls == []
    assert client.get("/audit/tool-calls").json()[0]["decision"] == "rejected"


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "192.0.2.1"])
def test_peer_controls_http_and_websocket_permissions(client, host):
    owner = host != "192.0.2.1"
    body = {"content": "list", "metadata": {"owner": True}}
    http = client.post("/chat/", json=body)
    assert ("demo" in http.text) == owner
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        ws.send_json({"type": "chat", **body})
        tools = ws.receive_json()["content"].split(",")
        assert ("demo" in tools) == owner
        if not owner:
            assert tools == ["webfetch", "websearch"]
            ws.send_json({"type": "chat", "content": "/deny abc"})
            assert "只有主人" in ws.receive_json()["content"]

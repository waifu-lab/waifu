import json
import shutil
import sys
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from waifu.config import FileMemoryConfig, NoMemoryConfig, ProviderConfig, WaifuConfig
from waifu.router import include_routers
from waifu.store import AppPaths
from waifu.waifu import Waifu
from waifu_types import AssistantMessage, BaseMCPAdapter, tool

pytestmark = pytest.mark.offline


@pytest.fixture
def memory():
    return NoMemoryConfig()


@pytest.fixture
def client(tmp_dir, memory):
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="sk-test", model="test-model"),
        character="demo",
        memory=memory,
    )

    @asynccontextmanager
    async def lifespan(app):
        w = Waifu(config, paths=paths, localmode=True)
        app.state.waifu = w
        include_routers(
            app,
            plugin_service=w.plugin_service,
            mcp_service=w.mcp_service,
            memory_service=w.memory_service,
            skill_service=w.skill_service,
        )
        yield
        await w.stop()

    with TestClient(FastAPI(lifespan=lifespan)) as client:
        yield client


@pytest.fixture
def installed_plugin(client, monkeypatch):
    w = client.app.state.waifu
    folder = w.paths.plugins_dir / "api_demo"
    folder.mkdir()
    monkeypatch.syspath_prepend(str(folder.parent))
    meta = {"name": "demo", "entry": "api_demo.Demo", "version": "1.0", "description": "From metadata"}
    (folder / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    (folder / "__init__.py").write_text(
        "from waifu_types import BasePlugin, tool\n"
        "class Demo(BasePlugin):\n"
        "    name = 'demo'\n"
        "    version = '1.0'\n"
        "    async def on_load(self, ctx):\n"
        "        ctx.register_tool(tool(name=ctx.config['tool'])(lambda: 'ok'))\n",
        encoding="utf-8",
    )
    body = {"plugin_name": "api_demo", "config": {"tool": "first"}}
    assert client.post("/plugins/", json=body).status_code == 200
    yield w
    del sys.modules["api_demo"]


def test_plugin_config_reload(client, installed_plugin):
    w = installed_plugin
    assert client.get("/plugins/").json() == [
        {
            "plugin_name": "api_demo",
            "config": {"tool": "first"},
            "name": "demo",
            "version": "1.0",
            "description": "From metadata",
            "state": "enabled",
            "registered": {
                "tools": ["first"],
                "hooks": [],
                "commands": [],
                "mcps": [],
                "adapter_types": [],
                "routers": [],
                "memory_backends": [],
            },
        }
    ]

    url = "/plugins/demo/config"
    assert client.put(url, json={"config": {"tool": "second"}}).status_code == 200
    assert w.plugin_registry.get_tool("first") is None
    assert w.plugin_registry.get_tool("second") is not None
    assert client.post("/plugins/demo/disable").status_code == 200
    assert client.put(url, json={"config": {"tool": "third"}}).status_code == 200
    row = client.get("/plugins/").json()[0]
    assert row["state"] == "disabled"
    assert row["config"] == {"tool": "third"}
    assert row["registered"]["tools"] == ["third"]
    assert w.plugin_registry.get_tool("third") is None
    assert client.post("/plugins/demo/enable").status_code == 200
    assert w.plugin_registry.get_tool("third") is not None


def test_disabled_plugin_config_without_runtime_instance(client, installed_plugin):
    assert client.post("/plugins/demo/disable").status_code == 200
    client.portal.call(installed_plugin.plugin_manager.unload, "demo")
    assert client.get("/plugins/").json()[0]["state"] == "disabled"
    assert client.put("/plugins/demo/config", json={"config": {"tool": "changed"}}).status_code == 200
    row = client.get("/plugins/").json()[0]
    assert row["state"] == "disabled"
    assert row["registered"]["tools"] == ["changed"]


def test_installed_plugin_missing_directory(client, installed_plugin):
    before = client.get("/plugins/").json()[0]
    shutil.rmtree(installed_plugin.paths.plugins_dir / "api_demo")

    response = client.get("/plugins/")
    assert response.status_code == 200
    assert response.json() == [{**before, "state": "missing", "version": "1.0", "description": ""}]

    client.portal.call(installed_plugin.plugin_manager.unload, "demo")
    row = client.get("/plugins/").json()[0]
    assert row["state"] == "missing"
    assert row["version"] is None
    assert row["registered"] == {}


def test_missing_plugin_config(client):
    assert client.put("/plugins/missing/config", json={"config": {}}).status_code == 404


def test_mcp_connections_and_tools(client, monkeypatch):
    adapter = AsyncMock(spec=BaseMCPAdapter)
    adapter.list_tools.return_value = [tool(name="echo")(lambda: "ok")]
    monkeypatch.setattr("waifu.service.mcp.StdioMCPAdapter", Mock(return_value=adapter))
    body = {"name": "demo", "type": "stdio", "command": ["demo", "--stdio"]}
    assert client.post("/mcp/", json=body).status_code == 200
    assert client.post("/mcp/", json=body).status_code == 409
    server = {"name": "demo", "type": "stdio", "target": body["command"]}
    assert client.get("/mcp/").json() == [{**server, "enabled": True, "connected": True, "tools": ["echo"]}]
    assert client.post("/mcp/demo/disable").status_code == 200
    assert client.get("/mcp/").json() == [{**server, "enabled": False, "connected": False, "tools": []}]


def test_in_memory_store(client):
    assert client.get("/memory/").json() == {"backend": "none", "store": "InMemoryStore", "persistent": False}
    w = client.app.state.waifu
    key = "ws:session/123"
    client.portal.call(w._memory_hook.store.save, key, [AssistantMessage(content="hello")])
    assert client.get(f"/memory/{key}").json() == {"messages": [{"role": "assistant", "content": "hello"}]}
    assert client.delete(f"/memory/{key}").status_code == 200
    assert client.get(f"/memory/{key}").json() == {"messages": []}


@pytest.mark.parametrize("memory", [FileMemoryConfig()])
def test_file_memory_keeps_relationship(client):
    assert client.get("/memory/").json() == {"backend": "file", "store": "FileMemoryStore", "persistent": True}
    w = client.app.state.waifu
    key = "discord:dm:123"
    client.portal.call(w._memory_hook.store.save, key, [AssistantMessage(content="hello")])
    data = client.get(f"/memory/{key}").json()
    assert data["messages"] == [{"role": "assistant", "content": "hello"}]
    assert data["relationship"]
    assert client.delete(f"/memory/{key}").status_code == 200
    assert client.get(f"/memory/{key}").json() == {"messages": [], "relationship": data["relationship"]}


def test_non_fact_memory_returns_501_for_fact_endpoints(client):
    assert client.get("/memory/discord:dm:123/conflicts").status_code == 501
    assert client.get("/memory/discord:dm:123/facts/f-1/history").status_code == 501
    assert client.delete("/memory/discord:dm:123/facts/f-1").status_code == 501

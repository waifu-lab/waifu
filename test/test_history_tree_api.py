import json
from contextlib import asynccontextmanager

import httpx
import pytest
from conftest import make_request
from fastapi import FastAPI
from fastapi.testclient import TestClient

from waifu.config import HistoryTreeMemoryConfig, NoMemoryConfig, ProviderConfig, WaifuConfig
from waifu.router import include_routers
from waifu.store import AppPaths, HistoryTreeStore
from waifu.waifu import Waifu
from waifu_types import RequestMeta

pytestmark = pytest.mark.offline


@pytest.fixture
def history_tree_client(tmp_dir):
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="sk-test", model="test-model"),
        character="Shuvi",
        memory=HistoryTreeMemoryConfig(base_url="http://ht.local", analyze_query=False),
    )
    requests_log: list[tuple[str, str, dict, dict]] = []

    responses: dict[tuple[str, str], object] = {
        ("GET", "/facts"): [
            {"id": "f-1", "subject": "Alice", "predicate": "likes", "object": "cats", "status": "ACTIVE"}
        ],
        ("GET", "/facts/conflicts"): {"conflicts": [{"id": "c-1", "facts": ["f-1", "f-2"]}]},
        ("GET", "/facts/f-1/history"): {"fact_id": "f-1", "versions": [{"status": "ACTIVE"}]},
        ("DELETE", "/facts/f-1"): {"id": "f-1", "status": "ARCHIVED"},
        ("DELETE", "/scopes/discord_dm_123"): {"deleted": True},
        ("POST", "/query"): {"facts": [{"id": "f-1", "subject": "Alice", "predicate": "likes", "object": "cats"}]},
        ("POST", "/documents"): {"status": "ok"},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        requests_log.append((request.method, request.url.path, dict(request.url.params), body))
        key = (request.method, request.url.path)
        assert key in responses, f"unexpected HistoryTree request: {request.method} {request.url}"
        return httpx.Response(200, json=responses[key])

    @asynccontextmanager
    async def lifespan(app):
        w = Waifu(config, paths=paths, localmode=True)
        store = w._memory_hook.store
        assert isinstance(store, HistoryTreeStore)
        store._transport = httpx.MockTransport(handler)
        app.state.waifu = w
        app.state.requests_log = requests_log
        include_routers(app, memory_service=w.memory_service)
        yield
        await w.stop()

    with TestClient(FastAPI(lifespan=lifespan)) as client:
        yield client


def test_history_tree_management_api_endpoints(history_tree_client):
    client = history_tree_client
    assert client.get("/memory/").json() == {
        "backend": "history_tree",
        "store": "HistoryTreeStore",
        "persistent": True,
    }

    res = client.get("/memory/discord:dm:123")
    assert res.status_code == 200
    assert res.json() == {
        "facts": [{"id": "f-1", "subject": "Alice", "predicate": "likes", "object": "cats", "status": "ACTIVE"}]
    }

    res = client.get("/memory/discord:dm:123?status=ARCHIVED&limit=10")
    assert res.status_code == 200

    res = client.get("/memory/discord:dm:123/conflicts")
    assert res.status_code == 200
    assert res.json() == {"conflicts": [{"id": "c-1", "facts": ["f-1", "f-2"]}]}

    res = client.get("/memory/discord:dm:123/facts/f-1/history")
    assert res.status_code == 200
    assert res.json() == {"fact_id": "f-1", "versions": [{"status": "ACTIVE"}]}

    res = client.delete("/memory/discord:dm:123/facts/f-1")
    assert res.status_code == 200
    assert res.json() == {"id": "f-1", "status": "ARCHIVED"}

    res = client.delete("/memory/discord:dm:123")
    assert res.status_code == 200
    assert res.json() == {"status": "cleared", "key": "discord:dm:123"}

    assert client.app.state.requests_log == [
        ("GET", "/facts", {"scope": "discord_dm_123", "status": "ACTIVE", "limit": "50"}, {}),
        ("GET", "/facts", {"scope": "discord_dm_123", "status": "ARCHIVED", "limit": "10"}, {}),
        ("GET", "/facts/conflicts", {"scope": "discord_dm_123"}, {}),
        ("GET", "/facts/f-1/history", {"scope": "discord_dm_123"}, {}),
        ("DELETE", "/facts/f-1", {"scope": "discord_dm_123"}, {}),
        ("DELETE", "/scopes/discord_dm_123", {}, {}),
    ]


def test_waifu_registers_memory_tools_for_history_tree(history_tree_client):
    w = history_tree_client.app.state.waifu
    guest_req = make_request("hi", conversation_id="discord:dm:123")
    guest_names = {t.name for t in w._tool_calls.tools_for(guest_req, w.plugin_registry.get_all_tools())}
    assert {"memory_search", "memory_forget", "memory_remember"}.isdisjoint(guest_names)

    owner_req = make_request("hi", conversation_id="discord:dm:123")
    owner_req.metadata[RequestMeta.OWNER] = True
    owner_tools = {t.name: t for t in w._tool_calls.tools_for(owner_req, w.plugin_registry.get_all_tools())}
    assert {"memory_search", "memory_forget", "memory_remember"} <= set(owner_tools)

    out = history_tree_client.portal.call(owner_tools["memory_search"].invoke, '{"query": "cats"}')
    assert "[f-1]" in out
    history_tree_client.portal.call(owner_tools["memory_remember"].invoke, '{"text": "Alice adopted a cat."}')
    history_tree_client.portal.call(owner_tools["memory_forget"].invoke, '{"fact_id": "f-1"}')

    assert history_tree_client.app.state.requests_log == [
        (
            "POST",
            "/query",
            {},
            {
                "query": "cats",
                "top_k": 5,
                "rerank": False,
                "graph": "world",
                "scope": "discord_dm_123",
                "analyze": False,
            },
        ),
        (
            "POST",
            "/documents",
            {},
            {
                "text": "Alice adopted a cat.",
                "name": "discord_dm_123.md",
                "graph": "world",
                "scope": "discord_dm_123",
                "kind": "conversation",
            },
        ),
        ("DELETE", "/facts/f-1", {"scope": "discord_dm_123"}, {}),
    ]


async def test_waifu_omits_memory_tools_for_non_history_tree_backend(tmp_dir):
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    w = Waifu(
        WaifuConfig(
            provider=ProviderConfig(provider="openai", api_key="sk-test", model="test-model"),
            memory=NoMemoryConfig(),
        ),
        paths=paths,
        localmode=True,
    )
    try:
        owner_req = make_request("hi", conversation_id="discord:dm:123")
        owner_req.metadata[RequestMeta.OWNER] = True
        names = {t.name for t in w._tool_calls.tools_for(owner_req, w.plugin_registry.get_all_tools())}
        assert {"memory_search", "memory_forget", "memory_remember"}.isdisjoint(names)
    finally:
        await w.stop()

import json

import httpx
import pytest
from conftest import make_request
from fastapi import FastAPI
from hai.providers.providers import TurnResult

from waifu.cli.conversation import cmd_conversation
from waifu.config import AutoMemoryConfig, ProviderConfig, WaifuConfig
from waifu.config.sync import ConfigSync
from waifu.gateway.session import Session
from waifu.router import include_routers
from waifu.store import AppPaths, Database, FileMemoryStore, HistoryTreeStore
from waifu.store.repositories import AppConfigRepository
from waifu.waifu import Waifu
from waifu_types import Attachment, CharacterInfo, ConversationMode, HookContext, RequestMeta

pytestmark = pytest.mark.offline


def test_cli_create_uses_selected_character(tmp_dir, monkeypatch):
    from waifu.store import ConversationStore

    monkeypatch.setenv("WAIFU_CONFIG_DIR", str(tmp_dir / "config"))
    monkeypatch.setenv("WAIFU_DATA_DIR", str(tmp_dir / "data"))
    paths = AppPaths.resolve()
    db = Database(paths.db_file)
    db.init()
    try:
        ConfigSync(AppConfigRepository(), paths.config_file).adopt(
            WaifuConfig(provider=ProviderConfig(provider="openai", api_key="test", model="test"), character="Sky")
        )
        cmd_conversation("conversation", ["create", "test"])
        assert ConversationStore().list()[0].character == "Sky"
    finally:
        db.close()


def _request(cid, content="hello", mode=ConversationMode.direct):
    req = make_request(content, conversation_id=cid, source="discord", user_id="123", display_name="Alice")
    req.mode = mode
    req.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
    return req


@pytest.fixture
async def runtime(tmp_dir, monkeypatch):
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="fake", model="fake"), memory=AutoMemoryConfig()
    )
    w = Waifu(config, paths=paths, localmode=True)
    calls = []

    async def record(messages, tools=None, system_prompt=None, on_chunk=None):
        del tools, on_chunk
        calls.append((system_prompt, messages))
        return TurnResult(
            content="reply", tool_calls=[], finish_reason="stop", usage={"input": 10, "output": 5, "total": 15}
        )

    monkeypatch.setattr(w._provider, "call_once", record)
    yield w, paths, calls
    await w.stop()


def _card(name):
    return {
        "name": name,
        "description": "Identity of {{char}}",
        "first_mes": "{{char}} welcomes {{user}}",
        "character_book": {"entries": [{"constant": True, "content": "Lore of {{char}}"}]},
    }


def _background(messages):
    return messages[-1]["content"][0]["text"]


async def test_interleaved_chats_keep_their_roles_and_reset(runtime):
    w, paths, calls = runtime
    service = w.character_service
    assert isinstance(w._memory_hook.store, FileMemoryStore)
    a = service.create_from_card(_card("花火"))
    b = service.create_from_card(_card("Sky"))
    service.get_relationship(a["id"], "discord:123", "Alice")
    service.update_relationship(a["id"], "discord:123", notes="private note")
    service.activate(a["id"])
    await w.gateway.dispatch_and_wait(_request("first"))
    memory = paths.memory_dir / "_users" / "discord_123.md"
    assert memory.read_text(encoding="utf-8") == "# Memory: discord:123\n\n## 記住的事\n"
    memory.write_text("## 記住的事\nlikes tea", encoding="utf-8")
    service.activate(b["id"])
    await w.gateway.dispatch_and_wait(_request("second", mode=ConversationMode.group))
    w.gateway.session_manager.delete("first")
    await w.gateway.dispatch_and_wait(_request("first"))
    service.activate(a["id"])
    await w.gateway.dispatch_and_wait(_request("second"))
    assert len(calls) == 4
    for (system, messages), expected in zip(calls, ["花火", "Sky", "花火", "Sky"], strict=True):
        other = "Sky" if expected == "花火" else "花火"
        assert f"Identity of {expected}" in system and f"Lore of {expected}" in _background(messages)
        assert other not in system
        assert ("private note" in _background(messages)) == (expected == "花火")
        assert messages[0]["content"] == f"{expected} welcomes Alice"
        assert all(other not in str(m["content"]) for m in messages)
    assert "likes tea" not in _background(calls[1][1])
    assert all("likes tea" in _background(messages) for _, messages in calls[2:])

    await w.gateway.dispatch_and_wait(_request("second", "/new"))
    await w.gateway.dispatch_and_wait(_request("second"))
    assert calls[-1][1][0]["content"] == "花火 welcomes Alice"
    assert len(calls[-1][1]) == 2
    service.update_from_card(a["id"], None, memory_mode="story")
    await w.gateway.dispatch_and_wait(_request("first"))
    assert "likes tea" not in _background(calls[-1][1])
    assert "private note" in _background(calls[-1][1])
    await w.gateway.dispatch_and_wait(_request("session", mode=ConversationMode.session))
    assert "private note" not in _background(calls[-1][1])
    service.activate(b["id"])
    service.delete(a["id"])
    await w.gateway.dispatch_and_wait(_request("first"))
    assert "Identity of" not in calls[-1][0]
    assert "private note" not in _background(calls[-1][1])


async def test_request_meta_character_binds_new_conversations_independently(runtime):
    w, _paths, calls = runtime
    service = w.character_service
    a = service.create_from_card(_card("花火"))
    service.create_from_card(_card("Sky"))
    service.activate(a["id"])

    req = make_request("hello", conversation_id="vrchat:wrld_a:7", source="vrchat", user_id="usr_1")
    req.mode = ConversationMode.world
    req.metadata[RequestMeta.CHARACTER] = "Sky"
    req.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
    req.attachments = [Attachment(filename="snap.jpg", content_type="image/jpeg", data=b"\xff\xd8\xff")]

    await w.gateway.dispatch_and_wait(req)
    assert w.conversation_store.get("vrchat:wrld_a:7").character == "Sky"
    system, messages = calls[-1]
    assert "Identity of Sky" in system and "Identity of 花火" not in system
    assert any(
        isinstance(part, dict) and part.get("type") == "image_url"
        for part in messages[-1]["content"]
    )


async def test_character_mode_and_conversation_filters(runtime):
    w, paths, _ = runtime
    app = FastAPI()
    include_routers(
        app,
        character_service=w.character_service,
        conversation_store=w.conversation_store,
        compactor=w.compactor,
        plan_store=w.plan_store,
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        card = _card("花火")
        created = (await client.post("/characters/", json={"card": card})).json()
        url = f"/characters/{created['id']}"
        assert created["memory_mode"] == "companion"
        await client.post(f"{url}/activate")
        assert (await client.put(url, json={"memory_mode": "story"})).status_code == 200
        details = [(await client.get(endpoint)).json() for endpoint in (url, "/characters/active")]
        await client.post("/characters/", json={"card": _card("Sky")})
        summaries = (await client.get("/characters/")).json()
        assert {item["name"]: item["live2d_dir"] for item in summaries} == {
            name: str(paths.characters_dir / name / "live2d") for name in ("花火", "Sky")
        }
        assert next(item for item in summaries if item["active"])["memory_mode"] == "story"
        for character in details:
            assert character["memory_mode"] == "story"
            assert character["live2d_dir"] == str(paths.characters_dir / "花火" / "live2d")
        assert (await client.put(url, json={"memory_mode": "other"})).status_code == 422
        changed = await client.put(url, json={"card": card, "memory_mode": "companion"})
        assert changed.json()["memory_mode"] == "companion"
        w.conversation_store.create_with_id("1", "chat")
        w.conversation_store.create_with_id("2", "chat")
        await client.post("/characters/deactivate")
        w.conversation_store.create_with_id("3", "chat")
        assert (await client.get("/conversations/1")).json()["character"] == "花火"
        assert (await client.get("/conversations/3")).json()["character"] is None
        params = {"character": "花火"}
        rows = (await client.get("/conversations/", params=params)).json()
        assert [(r["id"], r["character"]) for r in rows] == [("2", "花火"), ("1", "花火")]
        rows = (await client.get("/conversations/", params={**params, "q": "chat", "limit": 1})).json()
        assert [r["id"] for r in rows] == ["2"]


@pytest.mark.parametrize("mode", ["companion", "story"])
async def test_history_tree_scopes_and_profile_fields(mode):
    requests = []

    def handler(request):
        body = json.loads(request.content) if request.content else {}
        requests.append((request.url.path, dict(request.url.params), body))
        if request.url.path == "/profile":
            scope = request.url.params["scope"]
            return httpx.Response(
                200,
                json={
                    "traits": [{"object": f"trait-{scope}"}],
                    "relationship": [{"object": f"bond-{scope}"}],
                },
            )
        return httpx.Response(200, json={"chunks": [{"text": "local dialogue"}]})

    store = HistoryTreeStore(base_url="http://tree", transport=httpx.MockTransport(handler))
    req = _request("room:42", mode=ConversationMode.world)
    ctx = HookContext(
        request=req,
        session=Session(conversation_id=req.conversation_id),
        messages=[],
        character=CharacterInfo(name="Sky", memory_mode=mode),
        user_key="discord:123",
        response="hello Alice",
    )
    await store.save_for_context(ctx, req.conversation_id, [])
    path, _, document = requests.pop()
    assert path == "/documents" and document["scope"] == "room_42"
    assert "- character: Sky" in document["text"]
    (memory,) = await store.load_for_context(ctx, req.conversation_id)
    assert "local dialogue" in memory.content
    assert [body["scope"] for path, _, body in requests if path == "/query"] == ["room_42"]
    profiles = [params for path, params, _ in requests if path == "/profile"]
    if mode == "companion":
        assert document["profile"] == {
            "user": "discord:123",
            "agent": "Sky",
            "trait_scope": "user_discord_123",
            "relationship_scope": "rel_Sky_discord_123",
        }
        assert len(requests) == 3
        assert {"scope": "user_discord_123", "user": "discord:123"} in profiles
        assert {"scope": "rel_Sky_discord_123", "agent": "Sky", "user": "discord:123"} in profiles
        assert "trait-user_discord_123" in memory.content
        assert "bond-rel_Sky_discord_123" in memory.content
        assert "bond-user" not in memory.content and "trait-rel" not in memory.content
    else:
        assert "profile" not in document
        assert profiles == [{"scope": "room_42", "agent": "Sky", "user": "discord:123"}]
        assert "bond-room_42" in memory.content and "trait-" not in memory.content


@pytest.mark.parametrize("section", ["memory", "memory.file"])
def test_legacy_file_setting_disappears_after_sync(tmp_dir, section):
    db = Database(tmp_dir / "waifu.db")
    db.init()
    try:
        path = tmp_dir / "config.toml"
        path.write_text(
            '[provider]\nprovider = "openai"\napi_key = "test"\nmodel = "test"\n'
            f"[{section}]\nshare_direct_memories = true\n",
            encoding="utf-8",
        )
        config = ConfigSync(AppConfigRepository(), path).load()
        assert isinstance(config.memory, AutoMemoryConfig)
        assert "share_direct_memories" not in path.read_text(encoding="utf-8")
    finally:
        db.close()

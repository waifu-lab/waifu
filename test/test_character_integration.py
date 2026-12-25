import json
from contextlib import asynccontextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from waifu.card import CardParser, InvalidGreetingError, export_png
from waifu.config import FileMemoryConfig, NoMemoryConfig, ProviderConfig, WaifuConfig
from waifu.gateway.adapters import HTTPAdapter, WebSocketAdapter
from waifu.router import include_routers
from waifu.store import AppPaths
from waifu.store.memory import FileMemoryStore
from waifu.waifu import Waifu
from waifu_types import AssistantMessage, BaseHook, ConversationMode, IncomingRequest, RequestMeta, Sender

pytestmark = pytest.mark.offline


@dataclass
class _CapturedCall:
    system_prompt: str
    messages: list[Any]


def _make_waifu(tmp_dir, *, character: str | None = None, memory=None, app: FastAPI | None = None):
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="sk-test", model="test-model"),
        memory=memory if memory is not None else NoMemoryConfig(),
        character=character,
    )
    w = Waifu(config, paths=paths, localmode=True, app=app)
    calls: list[_CapturedCall] = []

    async def fake_run(ctx, system_prompt, tools, context_manager, output_stream, observer):  # noqa: ARG001
        calls.append(_CapturedCall(system_prompt=system_prompt, messages=list(context_manager.history)))
        reply_msg = AssistantMessage(content="Roger that.")
        context_manager.append(reply_msg)
        trace = SimpleNamespace(
            start_time="",
            end_time="",
            duration_ms=0.0,
            token_usage=SimpleNamespace(input=10, output=5, total=15, last_input=10),
            inner_iterations=1,
            outer_retries=0,
            outcome=None,
            tool_calls=[],
            verifications=[],
            session_id=None,
        )
        return SimpleNamespace(messages=list(context_manager.history), trace=trace)

    w._agent_runner.run = fake_run  # type: ignore[method-assign]
    return w, paths, calls


def _sample_v2_card(name: str = "Momiji") -> dict[str, Any]:
    return {
        "spec": "chara_card_v2",
        "spec_version": "2.0",
        "data": {
            "name": name,
            "description": "{{char}} guards the mountain.",
            "personality": "Loyal and watchful.",
            "scenario": "Autumn patrol.",
            "first_mes": "Halt, {{user}}! State your business.",
            "alternate_greetings": ["Welcome back, {{user}}!"],
            "mes_example": "<START>\n{{user}}: Hi\n{{char}}: Greetings.",
            "creator_notes": "PRIVATE_CREATOR_NOTES",
            "system_prompt": "Stay in role as {{char}}.",
            "post_history_instructions": "Keep replies brief for {{user}}.",
            "tags": ["wolf", "tengu"],
            "creator": "author",
            "character_version": "1.0",
            "character_book": {
                "name": "Mountain",
                "scan_depth": 4,
                "entries": [
                    {
                        "id": 1,
                        "keys": ["waterfall"],
                        "content": "The waterfall is sacred to {{char}}.",
                        "enabled": True,
                        "insertion_order": 10,
                        "position": "before_char",
                    }
                ],
            },
            "extensions": {"x": 1},
        },
    }


async def test_import_activate_prompt_relationship_and_greetings(tmp_dir):
    w, paths, calls = _make_waifu(tmp_dir)
    try:
        card_file = paths.cards_dir / "momiji.json"
        card_file.write_text(json.dumps(_sample_v2_card(), ensure_ascii=False), encoding="utf-8")

        result = w.character_service.import_card(card_file)
        assert result.status == "created"
        assert (paths.characters_dir / "Momiji" / "card.json").exists()
        assert not (paths.characters_dir / "Momiji" / "soul.md").exists()

        w.character_service.activate(result.character_id or "Momiji")
        assert w.config_service.get("character") == "Momiji"

        # Add relationship notes for sender
        w.character_service.get_relationship(result.character_id or "", "owner", "Alice")
        w.character_service.update_relationship(result.character_id or "", "owner", notes="Likes green tea.")

        # 1. Empty conversation -> first_mes inserted before user message, World Info + Relationship + PHI in prompt
        events1: list = []
        req1 = IncomingRequest(
            conversation_id="conv:1",
            mode=ConversationMode.direct,
            sender=Sender(user_id="u-alice", display_name="Alice"),
            source="test",
            content="Tell me about the waterfall.",
            metadata={RequestMeta.SKIP_AUTO_TITLE: True},
            reply_fn=lambda _r=None, **kw: events1.append(kw["event"]) if kw.get("event") else None,
        )
        await w.dispatch(req1)

        assert len(calls) == 1
        sp = calls[0].system_prompt
        assert "Momiji guards the mountain." in sp
        assert "Stay in role as Momiji." in sp
        assert "## Roleplay" not in sp
        assert "anime-style companion" not in sp
        assert "## Momiji's personality" in sp
        background = calls[0].messages[-1].background
        order = [
            "## Current Context",
            "The waterfall is sacred to Momiji.",
            "## About Alice\nLikes green tea.",
            "Keep replies brief for Alice.",
        ]
        assert [background.index(s) for s in order] == sorted(background.index(s) for s in order)
        assert background.endswith("Keep replies brief for Alice.")
        assert all(s not in sp for s in order)
        assert "State your business" not in sp
        assert "PRIVATE_CREATOR_NOTES" not in sp
        assert "Welcome back" not in sp

        # First message seen by LLM and persisted in session & DB is the greeting
        assert calls[0].messages[0].role == "assistant"
        assert calls[0].messages[0].content == "Halt, Alice! State your business."
        assert calls[0].messages[1].role == "user"

        session = w.gateway.session_manager.get("conv:1")
        assert session is not None
        assert [m.role for m in session.history] == ["assistant", "user", "assistant"]
        assert session.history[0].content == "Halt, Alice! State your business."

        stored = w.conversation_store.get_llm_messages("conv:1", limit=0)
        assert [m["role"] for m in stored] == ["assistant", "user", "assistant"]
        assert stored[0]["content"] == "Halt, Alice! State your business."

        # 2. Alternate greeting via RequestMeta.GREETING = 1
        req2 = IncomingRequest(
            conversation_id="conv:2",
            mode=ConversationMode.session,
            sender=Sender(user_id="u-alice", display_name="Alice"),
            source="test",
            content="Hello!",
            metadata={RequestMeta.SKIP_AUTO_TITLE: True, RequestMeta.GREETING: 1},
            reply_fn=lambda *_, **__: None,
        )
        await w.dispatch(req2)
        assert calls[1].messages[0].role == "assistant"
        assert calls[1].messages[0].content == "Welcome back, Alice!"

        # 3. Out-of-range GREETING raises InvalidGreetingError; the client still gets a final reply
        replies3: list = []
        req3 = IncomingRequest(
            conversation_id="conv:3",
            mode=ConversationMode.session,
            sender=Sender(user_id="u-alice", display_name="Alice"),
            source="test",
            content="Hello!",
            metadata={RequestMeta.SKIP_AUTO_TITLE: True, RequestMeta.GREETING: 9},
            reply_fn=lambda r=None, **_kw: replies3.append(r.content) if r is not None else None,
        )
        with pytest.raises(InvalidGreetingError):
            await w.dispatch(req3)
        assert replies3 == ["系統發生錯誤，請稍後再試"]
    finally:
        await w.stop()


def test_character_api_crud_rename_avatar_and_export(tmp_dir):
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="sk-test", model="test-model"),
        memory=NoMemoryConfig(),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        w = Waifu(config, paths=paths, localmode=True, app=app)
        app.state.waifu = w
        include_routers(app, character_service=w.character_service, cards_dir=paths.cards_dir)
        yield
        await w.stop()

    with TestClient(FastAPI(lifespan=lifespan)) as client:
        w: Waifu = client.app.state.waifu
        assert client.get("/characters/active").json() is None

        # Create
        card_data = _sample_v2_card("Aya")["data"]
        created = client.post("/characters/", json={"card": card_data})
        assert created.status_code == 200
        body = created.json()
        char_id = body["id"]
        assert body["name"] == "Aya"
        assert body["active"] is False
        assert body["avatar_url"] is None
        assert body["card"]["name"] == "Aya"

        # Activate (hot applies to ActiveCharacter)
        assert client.post(f"/characters/{char_id}/activate").status_code == 200
        active = client.get("/characters/active").json()
        assert active["id"] == char_id
        assert active["active"] is True
        assert w.active_character.card is not None
        assert w.active_character.name == "Aya"

        # List summary fields
        summaries = client.get("/characters/").json()
        assert len(summaries) == 1
        assert summaries[0]["active"] is True
        assert summaries[0]["tags"] == ["wolf", "tengu"]
        assert summaries[0]["description_preview"] == "{{char}} guards the mountain."

        # PUT rename + update description while active -> keeps active & hot-reloads
        renamed_data = {**card_data, "name": "Aya Shameimaru", "description": "Fastest tengu reporter."}
        updated = client.put(f"/characters/{char_id}", json={"card": renamed_data})
        assert updated.status_code == 200
        assert updated.json()["name"] == "Aya Shameimaru"
        assert updated.json()["active"] is True
        assert not (paths.characters_dir / "Aya").exists()
        assert (paths.characters_dir / "Aya Shameimaru" / "card.json").exists()
        assert client.portal.call(w.config_service.get, "character") == "Aya Shameimaru"
        assert w.active_character.card is not None
        assert w.active_character.name == "Aya Shameimaru"
        assert w.active_character.card.description == "Fastest tengu reporter."

        # Avatar: reject non-PNG, accept PNG, fetch
        assert client.get(f"/characters/{char_id}/avatar").status_code == 404
        bad_upload = client.put(
            f"/characters/{char_id}/avatar",
            files={"file": ("a.jpg", b"not-a-png", "image/jpeg")},
        )
        assert bad_upload.status_code == 400

        png_bytes = export_png(w.active_character.card)
        ok_upload = client.put(
            f"/characters/{char_id}/avatar",
            files={"file": ("avatar.png", png_bytes, "image/png")},
        )
        assert ok_upload.status_code == 200
        assert ok_upload.json()["avatar_url"] == f"/characters/{char_id}/avatar"
        assert client.get(f"/characters/{char_id}/avatar").content == png_bytes

        # Export JSON & PNG
        exp_json = client.get(f"/characters/{char_id}/export?format=json")
        assert exp_json.status_code == 200
        assert exp_json.json()["data"]["name"] == "Aya Shameimaru"

        exp_png = client.get(f"/characters/{char_id}/export?format=png")
        assert exp_png.status_code == 200
        exp_path = tmp_dir / "exported.png"
        exp_path.write_bytes(exp_png.content)
        assert CardParser().load(exp_path).description == "Fastest tengu reporter."

        # Deactivate & delete
        assert client.post("/characters/deactivate").status_code == 200
        assert client.get("/characters/active").json() is None
        assert w.active_character.card is None

        assert client.post(f"/characters/{char_id}/activate").status_code == 200
        assert client.delete(f"/characters/{char_id}").status_code == 200
        assert client.get("/characters/active").json() is None
        assert not (paths.characters_dir / "Aya Shameimaru").exists()


async def test_legacy_soul_md_load_and_migration(tmp_dir):
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()

    # Legacy folder with only soul.md (no card.json)
    legacy_dir = paths.characters_dir / "Momiji Inubashiri"
    legacy_dir.mkdir(parents=True)
    soul_file = legacy_dir / "soul.md"
    soul_file.write_text("Legacy soul description.", encoding="utf-8")

    w, _, calls = _make_waifu(tmp_dir, character="Momiji Inubashiri")
    try:
        assert w.active_character.card is not None
        assert w.active_character.card.description == "Legacy soul description."

        req = IncomingRequest(
            conversation_id="conv:legacy",
            mode=ConversationMode.session,
            sender=Sender(user_id="u1", display_name="User"),
            source="test",
            content="hi",
            metadata={RequestMeta.SKIP_AUTO_TITLE: True},
            reply_fn=lambda *_, **__: None,
        )
        await w.dispatch(req)
        assert "Legacy soul description." in calls[0].system_prompt

        # Create existing DB row like legacy installs had, plus matching card in cards_dir
        w.character_service.activate("Momiji Inubashiri")
        (paths.cards_dir / "momiji.json").write_text(
            json.dumps(_sample_v2_card("Momiji Inubashiri"), ensure_ascii=False),
            encoding="utf-8",
        )

        # Startup migration writes card.json without deleting soul.md
        w._import_cards_on_startup()
        assert (legacy_dir / "card.json").exists()
        assert soul_file.exists()
        assert w.active_character.card is not None
        assert w.active_character.card.description == "{{char}} guards the mountain."
    finally:
        await w.stop()


async def test_switch_character_reuses_memory_store(tmp_dir):
    w, paths, _ = _make_waifu(tmp_dir, memory=FileMemoryConfig())
    try:
        a = w.character_service.create_from_card(_sample_v2_card("CharA")["data"])
        b = w.character_service.create_from_card(_sample_v2_card("CharB")["data"])

        w.character_service.activate(a["id"])
        store_a = w._memory_hook.store
        assert isinstance(store_a, FileMemoryStore)
        await w.dispatch(
            IncomingRequest(
                conversation_id="conv:a",
                mode=ConversationMode.direct,
                sender=Sender(user_id="u1", display_name="Alice"),
                source="test",
                content="hello A",
                metadata={RequestMeta.SKIP_AUTO_TITLE: True},
                reply_fn=lambda *_, **__: None,
            )
        )
        user_file = paths.memory_dir / "_users" / "owner.md"
        assert user_file.is_file()

        w.character_service.activate(b["id"])
        store_b = w._memory_hook.store
        assert isinstance(store_b, FileMemoryStore)
        assert store_b is store_a
        await w.dispatch(
            IncomingRequest(
                conversation_id="conv:b",
                mode=ConversationMode.direct,
                sender=Sender(user_id="u1", display_name="Alice"),
                source="test",
                content="hello B",
                metadata={RequestMeta.SKIP_AUTO_TITLE: True},
                reply_fn=lambda *_, **__: None,
            )
        )
        assert list(paths.memory_dir.rglob("*.md")) == [user_file]
    finally:
        await w.stop()


@pytest.mark.parametrize(("host", "expected"), [("127.0.0.1", "owner"), ("::1", "owner"), ("192.0.2.1", None)])
def test_http_and_websocket_session_memory_key(tmp_dir, host, expected):
    keys = []

    class CaptureIdentity(BaseHook):
        name = "capture_identity"

        async def pre(self, ctx):
            keys.append((ctx.request.source, ctx.user_key))
            ctx.request.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
            return ctx

    @asynccontextmanager
    async def lifespan(app):
        w, paths, calls = _make_waifu(tmp_dir, memory=FileMemoryConfig(), app=app)
        app.state.calls = calls
        service = w.character_service
        character = service.create_from_card(_sample_v2_card()["data"])
        service.activate(character["id"])
        service.get_relationship(character["id"], "owner", "User")
        service.update_relationship(character["id"], "owner", notes="owner relationship")
        users = paths.memory_dir / "_users"
        users.mkdir()
        (users / "owner.md").write_text("## 記住的事\nowner fact", encoding="utf-8")
        w.use(CaptureIdentity()).mount(HTTPAdapter()).mount(WebSocketAdapter())
        for adapter in w.gateway.adapters:
            for router in adapter.routers():
                app.include_router(router)
        await w.gateway.start()
        yield
        await w.stop()

    with TestClient(FastAPI(lifespan=lifespan), client=(host, 50000)) as client:
        assert "Roger that." in client.post("/chat/", json={"content": "hello"}).text
        with client.websocket_connect("/ws") as ws:
            assert ws.receive_json()["type"] == "connected"
            ws.send_json({"type": "chat", "content": "hello"})
            assert ws.receive_json()["type"] == "done"

        assert keys == [("http", expected), ("websocket", expected)]
        assert len(client.app.state.calls) == 2
        for call in client.app.state.calls:
            assert ("owner fact" in call.messages[-1].background) == (expected == "owner")
            assert ("owner relationship" in call.messages[-1].background) == (expected == "owner")


def test_websocket_heartbeat_character_name_and_chat_greeting(tmp_dir):
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        w, paths, _ = _make_waifu(tmp_dir, app=app)
        ws_adapter = WebSocketAdapter()
        w.mount(ws_adapter)
        await w.gateway.start()
        app.state.waifu = w
        include_routers(app, character_service=w.character_service, cards_dir=paths.cards_dir)
        for router in ws_adapter.routers():
            app.include_router(router)
        yield
        await w.stop()

    with TestClient(FastAPI(lifespan=lifespan)) as client:
        w: Waifu = client.app.state.waifu
        with client.websocket_connect("/ws") as ws:
            connected = ws.receive_json()
            assert connected["type"] == "connected"

            def recv_dialogue() -> dict:
                while True:
                    frame = ws.receive_json()
                    if frame.get("type") == "event" and frame.get("event") == "dialogue":
                        return frame

            # Without active character -> heartbeat dialogue uses default "Assistant"
            ws.send_json({"type": "event", "name": "pet", "data": {}})
            msg = recv_dialogue()
            assert msg["data"]["name"] == "Assistant"

            # Activate Momiji -> heartbeat dialogue immediately uses "Momiji"
            created = client.post("/characters/", json={"card": _sample_v2_card("Momiji")["data"]}).json()
            assert client.post(f"/characters/{created['id']}/activate").status_code == 200

            ws.send_json({"type": "event", "name": "pet", "data": {}})
            msg2 = recv_dialogue()
            assert msg2["data"]["name"] == "Momiji"

            # WS chat with greeting: 1 selects alternate_greetings[0] as first history message
            ws.send_json({"type": "chat", "conversation_id": "ws:greet", "content": "hi", "greeting": 1})
            while True:
                frame = ws.receive_json()
                if frame["type"] == "done":
                    break

            session = w.gateway.session_manager.get("ws:greet")
            assert session is not None
            assert session.history[0].role == "assistant"
            assert session.history[0].content == "Welcome back, User!"

            stored = client.portal.call(w.conversation_store.get_llm_messages, "ws:greet", 0)
            assert stored[0]["role"] == "assistant"
            assert stored[0]["content"] == "Welcome back, User!"

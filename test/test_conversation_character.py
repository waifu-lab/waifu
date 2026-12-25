import json
import sqlite3
from unittest.mock import Mock

import httpx
import pytest
from conftest import make_request

from waifu.card import CharacterManager
from waifu.config import PermissionsConfig
from waifu.gateway.session import Session
from waifu.service.character import CharacterService
from waifu.service.permission import PermissionService
from waifu.store import ConversationStore, Database, FileMemoryStore, HistoryTreeStore
from waifu.store.models import Character, Conversation
from waifu.store.repositories.character import CharacterRepository, RelationshipRepository
from waifu_types import Attachment, CharacterInfo, ConversationMode, HookContext, RequestMeta

pytestmark = pytest.mark.unit


@pytest.fixture
def database(tmp_dir):
    db = Database(tmp_dir / "test.db")
    db.init()
    yield db
    db.close()


def test_migrate_old_character_and_bind_existing_conversation(tmp_dir):
    path = tmp_dir / "existing.db"
    connection = sqlite3.connect(path)
    connection.executescript("""
        CREATE TABLE conversations (
            id TEXT PRIMARY KEY, title TEXT, title_status TEXT, created_at DATETIME, updated_at DATETIME
        );
        INSERT INTO conversations VALUES ('old', 'chat', 'set', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP);
        CREATE TABLE characters (
            id TEXT PRIMARY KEY, name TEXT, soul_path TEXT, avatar_path TEXT,
            live2d_dir TEXT, active INTEGER, created_at DATETIME
        );
        INSERT INTO characters VALUES ('1', '花火', 'card.json', NULL, NULL, 1, CURRENT_TIMESTAMP);
        CREATE TABLE relationships (
            id TEXT PRIMARY KEY, character_id TEXT REFERENCES characters(id) ON DELETE CASCADE,
            user_id TEXT, display_name TEXT, notes TEXT, memory_path TEXT, updated_at DATETIME
        );
        INSERT INTO relationships VALUES ('r', '1', 'discord:123', 'Alice', 'tea', NULL, CURRENT_TIMESTAMP);
    """)
    connection.close()
    db = Database(path)
    db.init()
    try:
        assert Character.get_by_id("1").memory_mode == "companion"
        assert RelationshipRepository().get("1", "discord:123").notes == "tea"
        store = ConversationStore(default_character=lambda: "花火")
        old = store.get("old")
        assert old.character is None
        assert store.bind_character(old) == "花火"
        assert store.get("old").character == "花火"
    finally:
        db.close()


@pytest.mark.usefixtures("database")
def test_character_binding_changes_only_on_reset():
    active = None
    store = ConversationStore(default_character=lambda: active)
    assert store.create("empty").character is None
    active = "花火"
    assert store.create("first").character == active
    chat = store.create_with_id("fixed", "second")
    assert chat.character == active
    active = "Sky"
    assert store.bind_character(chat) == "花火"
    store.reset_context("fixed")
    assert store.get("fixed").character == "Sky"
    active = None
    store.reset_context("fixed")
    assert store.get("fixed").character is None


@pytest.mark.usefixtures("database")
def test_character_override_and_colon_conversation_attachments(tmp_dir):
    att_dir = tmp_dir / "attachments"
    store = ConversationStore(attachments_dir=att_dir, default_character=lambda: "Global")
    room = store.create_with_id("vrchat:wrld_a:7", "room", character="VRGirl")
    assert room.character == "VRGirl"
    assert store.bind_character(room, default="Other") == "VRGirl"

    unbound = Conversation.create(id="vrchat:wrld_b:1", title="legacy", character=None)
    assert store.bind_character(unbound, default="VRGirl") == "VRGirl"
    assert store.get("vrchat:wrld_b:1").character == "VRGirl"

    store.add_llm_message(
        "vrchat:wrld_a:7",
        {"role": "user", "content": "look"},
        attachments=[Attachment(filename="snap.jpg", content_type="image/jpeg", data=b"\xff\xd8\xff")],
    )
    (reloaded,) = store.get_llm_messages("vrchat:wrld_a:7")
    assert any(part.get("type") == "image_url" for part in reloaded["content"])
    assert store.delete("vrchat:wrld_a:7") is True
    assert not (att_dir / "vrchat-wrld_a-7").exists()


@pytest.mark.usefixtures("database")
def test_cached_card_updates_overwrite_and_deletion(tmp_dir):
    from waifu.card import CardImporter, CardParser

    manager = CharacterManager(tmp_dir / "characters")
    service = CharacterService(
        CharacterRepository(), RelationshipRepository(), manager, CardImporter(tmp_dir, CardParser()), Mock()
    )
    created = service.create_from_card({"name": "Sky", "description": "first"})
    card, info = service.load_for_conversation("Sky")
    assert info == CharacterInfo(name="Sky")
    assert service.load_for_conversation("Sky")[0] is card
    service.update_from_card(created["id"], {"name": "Sky", "description": "second"}, memory_mode="story")
    updated, info = service.load_for_conversation("Sky")
    assert updated.description == "second"
    assert info.memory_mode == "story"
    path = tmp_dir / "new.json"
    replacement = updated.to_v2_dict()
    replacement["data"]["description"] = "third"
    path.write_text(json.dumps(replacement), encoding="utf-8")
    service.import_card(path, overwrite=True)
    assert service.load_for_conversation("Sky")[0].description == "third"
    chat = Conversation.create(title="old", character="Sky")
    service.delete(created["id"])
    store = ConversationStore(default_character=lambda: "Other")
    assert service.load_for_conversation(store.bind_character(chat)) == (None, None)
    assert store.get(chat.id).character == "Sky"


def _context(mode, character):
    req = make_request("hello", conversation_id="room:42", source="discord", user_id="123")
    req.mode = mode
    return HookContext(
        request=req,
        session=Session(conversation_id=req.conversation_id),
        messages=[],
        character=character,
        user_key=PermissionService(PermissionsConfig()).user_key(req),
        response="ok",
    )


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        (ConversationMode.direct, "discord:123"),
        (ConversationMode.world, "discord:123"),
        (ConversationMode.group, None),
        (ConversationMode.session, None),
    ],
)
def test_user_key_uses_sender(mode, expected):
    assert _context(mode, None).user_key == expected


@pytest.mark.parametrize("source", ["discord", "telegram"])
def test_configured_owner_and_local_owner_share_memory(source):
    req = make_request("hi", source=source, user_id="42")
    req.mode = ConversationMode.direct
    permissions = PermissionService(PermissionsConfig(owners=[f"{source}:42"]))
    assert permissions.user_key(req) == "owner"
    req.source = "other"
    assert permissions.user_key(req) == "other:42"
    req.metadata[RequestMeta.OWNER] = True
    assert permissions.user_key(req) == "owner"


@pytest.mark.parametrize(
    ("mode", "character"),
    [
        (ConversationMode.direct, CharacterInfo(name="World", memory_mode="story")),
        (ConversationMode.group, CharacterInfo(name="Sky")),
        (ConversationMode.session, CharacterInfo(name="Sky")),
    ],
)
async def test_story_and_session_only_access_conversation(tmp_dir, mode, character):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"traits": [{"object": "private"}]})

    store = HistoryTreeStore(base_url="http://ht.local", transport=httpx.MockTransport(handler))
    ctx = _context(mode, character)
    cid = ctx.request.conversation_id
    assert await store.load_for_context(ctx, cid) == []
    await store.save_for_context(ctx, cid, [])
    profiles = [r for r in requests if r.url.path == "/profile"]
    if mode in (ConversationMode.session, ConversationMode.group):
        # 群組或無穩定身分（user_key 為 None），不查個人/關係 profile
        assert profiles == []
    else:
        # story 模式只在對話 scope 查關係，不查 user_*/rel_*
        assert [r.url.params["scope"] for r in profiles] == ["room_42"]
    (document,) = [json.loads(r.content) for r in requests if r.url.path == "/documents"]
    assert document["scope"] == "room_42"
    assert "profile" not in document

    files = FileMemoryStore(tmp_dir)
    await files.save_for_context(ctx, cid, [])
    assert not (tmp_dir / "_users").exists()
    await files.save("discord:123", [])
    (tmp_dir / "_users" / "discord_123.md").write_text("## 記住的事\nprivate", encoding="utf-8")
    assert await files.load_for_context(ctx, cid) == []


async def test_owner_session_uses_shared_history_tree_scopes():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={})

    store = HistoryTreeStore(base_url="http://ht.local", transport=httpx.MockTransport(handler))
    ctx = _context(ConversationMode.session, CharacterInfo(name="Sky"))
    ctx.user_key = "owner"
    cid = ctx.request.conversation_id
    await store.load_for_context(ctx, cid)
    await store.save_for_context(ctx, cid, [])
    assert {r.url.params["scope"] for r in requests if r.url.path == "/profile"} == {"user_owner", "rel_Sky_owner"}
    profile = json.loads(requests[-1].content)["profile"]
    assert profile["trait_scope"] == "user_owner"
    assert profile["relationship_scope"] == "rel_Sky_owner"

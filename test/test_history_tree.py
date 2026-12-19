import json
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from conftest import make_request

from waifu.config import HistoryTreeMemoryConfig, PermissionsConfig
from waifu.gateway.session import Session
from waifu.hook.memory import ContextualMemoryStore, FactMemoryStore, RelationshipMemoryStore
from waifu.plugin import PluginRegistry
from waifu.service.approval import ApprovalService
from waifu.service.permission import PermissionService, ToolCallService
from waifu.store.history_tree import HistoryTreeStore, _safe_document_name, _safe_scope
from waifu.tool.memory import make_memory_tools
from waifu_types import AssistantMessage, CharacterInfo, ConversationMode, HookContext, RequestMeta

pytestmark = pytest.mark.unit


def _make_ctx(
    content: str,
    *,
    conversation_id: str,
    mode: ConversationMode,
    source: str = "discord",
    user_id: str = "123",
    display_name: str = "Alice",
) -> HookContext:
    req = make_request(
        content,
        conversation_id=conversation_id,
        source=source,
        user_id=user_id,
        display_name=display_name,
    )
    req.mode = mode
    return HookContext(
        request=req,
        session=Session(conversation_id=conversation_id),
        messages=[],
        character=CharacterInfo(name="Shuvi"),
        user_key=PermissionService(PermissionsConfig()).user_key(req),
    )


def test_safe_scope_and_document_name():
    assert _safe_scope("discord:dm:123") == "discord_dm_123"
    assert _safe_scope("discord:dm:discord:user:42") == "discord_dm_discord_user_42"
    assert _safe_scope("..ws/abc-1.2..") == "ws_abc-1.2"
    assert _safe_scope("中文:room:1") == "room_1"
    assert _safe_scope("...") == "document"
    assert _safe_document_name("discord:dm:123") == "discord_dm_123.md"
    assert _safe_document_name("notes.md") == "notes.md"


def test_history_tree_store_protocols():
    store = HistoryTreeStore(base_url="http://ht.local")
    assert isinstance(store, ContextualMemoryStore)
    assert isinstance(store, FactMemoryStore)
    assert not isinstance(store, RelationshipMemoryStore)


async def test_load_for_context_direct_includes_relationship_and_traits():
    seen: list[tuple[str, str, dict, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        seen.append((request.method, request.url.path, dict(request.url.params), body))
        if request.url.path == "/query":
            return httpx.Response(
                200,
                json={
                    "facts": [
                        {
                            "id": "f-1",
                            "subject": "Alice",
                            "predicate": "likes",
                            "object": "pour-over coffee",
                            "status": "ACTIVE",
                        }
                    ]
                },
            )
        if request.url.path == "/profile":
            return httpx.Response(
                200,
                json={
                    "relationship": [
                        {
                            "id": "r-1",
                            "subject": "Alice",
                            "predicate": "trusts",
                            "object": "Shuvi",
                            "description": "close friend",
                            "confidence": 0.9,
                        }
                    ],
                    "traits": [
                        {
                            "id": "t-1",
                            "subject": "Alice",
                            "predicate": "is",
                            "object": "night owl",
                            "description": "stays up late",
                            "confidence": 0.85,
                        }
                    ],
                },
            )
        raise AssertionError(f"unexpected path: {request.url.path}")

    store = HistoryTreeStore(
        base_url="http://ht.local",
        transport=httpx.MockTransport(handler),
    )
    ctx = _make_ctx("What should I drink?", conversation_id="discord:dm:123", mode=ConversationMode.direct)

    messages = await store.load_for_context(ctx, "discord:dm:123")

    assert len(messages) == 1
    content = str(messages[0].content)
    assert "## Relationship" in content
    assert "close friend" in content
    assert "## User Traits" in content
    assert "night owl" in content
    assert "## Relevant Facts" in content
    assert "[f-1] Alice likes pour-over coffee (ACTIVE)" in content

    by_path = {path: (method, params, body) for method, path, params, body in seen}
    assert by_path["/query"] == (
        "POST",
        {},
        {
            "query": "What should I drink?",
            "top_k": 5,
            "rerank": False,
            "graph": "world",
            "scope": "discord_dm_123",
            "analyze": True,
        },
    )
    assert ("GET", "/profile", {"scope": "rel_Shuvi_discord_123", "user": "Alice", "agent": "Shuvi"}, {}) in seen
    assert ("GET", "/profile", {"scope": "user_discord_123", "user": "Alice"}, {}) in seen


async def test_load_for_context_group_uses_speaker_for_relationship_and_traits():
    seen: list[tuple[str, str, dict, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        seen.append((request.method, request.url.path, dict(request.url.params), body))
        if request.url.path == "/query":
            return httpx.Response(
                200,
                json={"facts": [{"id": "g-1", "subject": "Team", "predicate": "uses", "object": "Python"}]},
            )
        if request.url.path == "/profile":
            return httpx.Response(
                200,
                json={
                    "relationship": [
                        {
                            "id": "r-1",
                            "subject": "Alice",
                            "predicate": "knows",
                            "object": "Shuvi",
                            "description": "group buddy",
                            "confidence": 0.9,
                        }
                    ],
                    "traits": [
                        {
                            "id": "t-1",
                            "subject": "Alice",
                            "predicate": "has",
                            "object": "secret trait",
                            "description": "private info",
                            "confidence": 0.9,
                        }
                    ],
                },
            )
        raise AssertionError(f"unexpected path: {request.url.path}")

    store = HistoryTreeStore(
        base_url="http://ht.local",
        transport=httpx.MockTransport(handler),
    )
    ctx = _make_ctx(
        "Hello everyone",
        conversation_id="discord:channel:999",
        mode=ConversationMode.group,
        source="discord",
        user_id="123",
        display_name="Alice",
    )

    messages = await store.load_for_context(ctx, "discord:channel:999")

    assert len(messages) == 1
    content = str(messages[0].content)
    assert "## Relationship" in content
    assert "group buddy" in content
    assert "## Relevant Facts" in content
    assert "Team uses Python" in content
    assert "## User Traits" in content
    assert content.count("secret trait") == 1
    assert content.count("private info") == 1

    by_path = {path: (method, params, body) for method, path, params, body in seen}
    assert by_path["/query"][2]["scope"] == "discord_channel_999"
    assert ("GET", "/profile", {"scope": "rel_Shuvi_discord_123", "user": "Alice", "agent": "Shuvi"}, {}) in seen
    assert ("GET", "/profile", {"scope": "user_discord_123", "user": "Alice"}, {}) in seen


async def test_analyze_query_false_is_sent_to_query():
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/query":
            captured.append(json.loads(request.content))
            return httpx.Response(200, json={"facts": []})
        if request.url.path == "/profile":
            return httpx.Response(200, json={"relationship": [], "traits": []})
        raise AssertionError(f"unexpected path: {request.url.path}")

    cfg = HistoryTreeMemoryConfig(base_url="http://ht.local", analyze_query=False)
    store = cfg.build(memory_dir=Path("."), plugins=PluginRegistry())
    assert isinstance(store, HistoryTreeStore)
    store._transport = httpx.MockTransport(handler)

    ctx = _make_ctx("ping", conversation_id="ws:session-1", mode=ConversationMode.session)
    await store.load_for_context(ctx, "ws:session-1")

    assert captured == [
        {
            "query": "ping",
            "top_k": 5,
            "rerank": False,
            "graph": "world",
            "scope": "ws_session-1",
            "analyze": False,
        }
    ]


async def test_save_for_context_sends_scope_and_conversation_kind():
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/documents"
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={"status": "ok"})

    store = HistoryTreeStore(base_url="http://ht.local", transport=httpx.MockTransport(handler))
    ctx = _make_ctx("Remember this", conversation_id="discord:dm:123", mode=ConversationMode.direct)
    ctx.new_messages = [AssistantMessage(content="Got it!")]
    ctx.response = "Got it!"

    await store.save_for_context(ctx, "discord:dm:123", [])

    assert len(captured) == 1
    payload = captured[0]
    assert payload["name"] == "discord_dm_123.md"
    assert payload["graph"] == "world"
    assert payload["scope"] == "discord_dm_123"
    assert payload["kind"] == "conversation"
    assert payload["profile"] == {
        "user": "Alice",
        "agent": "Shuvi",
        "trait_scope": "user_discord_123",
        "relationship_scope": "rel_Shuvi_discord_123",
    }
    assert "Remember this" in payload["text"]
    assert "Got it!" in payload["text"]


async def test_save_for_context_without_character_sends_trait_profile_only():
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/documents"
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={"status": "ok"})

    store = HistoryTreeStore(base_url="http://ht.local", transport=httpx.MockTransport(handler))
    ctx = _make_ctx(
        "I live in Taipei and have a cat named Mochi",
        conversation_id="ws:conv-a",
        mode=ConversationMode.session,
    )
    ctx.character = None
    ctx.user_key = "owner"
    ctx.new_messages = [AssistantMessage(content="Noted!")]
    ctx.response = "Noted!"

    await store.save_for_context(ctx, "ws:conv-a", [])

    assert len(captured) == 1
    payload = captured[0]
    assert payload["scope"] == "ws_conv-a"
    assert payload["profile"] == {
        "user": "Alice",
        "trait_scope": "user_owner",
    }


@pytest.mark.parametrize(
    ("character", "user_key"),
    [
        (None, None),
        (CharacterInfo(name="Shuvi", memory_mode="story"), "owner"),
    ],
)
async def test_save_for_context_omits_profile_without_trait_scope(character, user_key):
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={"status": "ok"})

    store = HistoryTreeStore(base_url="http://ht.local", transport=httpx.MockTransport(handler))
    ctx = _make_ctx("Hello", conversation_id="ws:conv-1", mode=ConversationMode.session)
    ctx.character = character
    ctx.user_key = user_key
    ctx.new_messages = [AssistantMessage(content="Hi")]
    ctx.response = "Hi"

    await store.save_for_context(ctx, "ws:conv-1", [])

    assert len(captured) == 1
    assert "profile" not in captured[0]


async def test_load_for_context_without_character_reads_trait_profile():
    seen: list[tuple[str, str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, dict(request.url.params)))
        if request.url.path == "/query":
            return httpx.Response(200, json={"facts": []})
        if request.url.path == "/profile":
            if request.url.params.get("scope") == "user_owner":
                return httpx.Response(
                    200,
                    json={
                        "traits": [
                            {
                                "id": "t-1",
                                "subject": "Alice",
                                "predicate": "lives_in",
                                "object": "Taipei",
                            }
                        ]
                    },
                )
            return httpx.Response(200, json={"relationship": []})
        raise AssertionError(f"unexpected path: {request.url.path}")

    store = HistoryTreeStore(base_url="http://ht.local", transport=httpx.MockTransport(handler))
    ctx = _make_ctx("Where do I live?", conversation_id="ws:conv-b", mode=ConversationMode.session)
    ctx.character = None
    ctx.user_key = "owner"

    messages = await store.load_for_context(ctx, "ws:conv-b")

    assert len(messages) == 1
    content = str(messages[0].content)
    assert "## User Traits" in content
    assert "[t-1] Alice lives_in Taipei" in content
    assert ("GET", "/profile", {"scope": "user_owner", "user": "Alice"}) in seen
    assert ("GET", "/profile", {"scope": "ws_conv-b", "user": "Alice"}) in seen


async def test_memory_tools_requests_and_permissions():
    seen: list[tuple[str, str, dict, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        seen.append((request.method, request.url.path, dict(request.url.params), body))
        if request.method == "POST" and request.url.path == "/query":
            return httpx.Response(
                200,
                json={"facts": [{"id": "fact-7", "subject": "Alice", "predicate": "likes", "object": "tea"}]},
            )
        if request.method == "DELETE" and request.url.path == "/facts/fact-7":
            return httpx.Response(200, json={"id": "fact-7", "status": "ARCHIVED"})
        if request.method == "POST" and request.url.path == "/documents":
            return httpx.Response(200, json={"status": "ok"})
        raise AssertionError(f"unexpected request: {request.method} {request.url.path}")

    store = HistoryTreeStore(base_url="http://ht.local", transport=httpx.MockTransport(handler))
    calls = ToolCallService(
        PermissionService(PermissionsConfig()),
        ApprovalService(10),
        Mock(),
        tool_providers=[lambda req, _visible: make_memory_tools(store, req.conversation_id)],
    )

    guest_req = make_request("hi", conversation_id="discord:dm:123")
    assert calls.tools_for(guest_req, []) == []

    owner_req = make_request("hi", conversation_id="discord:dm:123")
    owner_req.metadata[RequestMeta.OWNER] = True
    tools = {t.name: t for t in calls.tools_for(owner_req, [])}
    assert set(tools) == {"memory_search", "memory_forget", "memory_remember"}

    search_out = await tools["memory_search"].invoke('{"query": "tea"}')
    assert "fact-7" in search_out
    assert "Alice likes tea" in search_out

    forget_out = await tools["memory_forget"].invoke('{"fact_id": "fact-7"}')
    assert "fact-7" in forget_out

    remember_out = await tools["memory_remember"].invoke('{"text": "Alice prefers oolong tea."}')
    assert "ok" in remember_out

    assert seen == [
        (
            "POST",
            "/query",
            {},
            {
                "query": "tea",
                "top_k": 5,
                "rerank": False,
                "graph": "world",
                "scope": "discord_dm_123",
                "analyze": True,
            },
        ),
        ("DELETE", "/facts/fact-7", {"scope": "discord_dm_123"}, {}),
        (
            "POST",
            "/documents",
            {},
            {
                "text": "Alice prefers oolong tea.",
                "name": "discord_dm_123.md",
                "graph": "world",
                "scope": "discord_dm_123",
                "kind": "conversation",
            },
        ),
    ]

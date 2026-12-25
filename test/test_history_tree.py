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
from waifu.store.history_tree import (
    HistoryTreeStore,
    _character_scope,
    _safe_document_name,
    _safe_scope,
    render_query_summary,
)
from waifu.tool.memory import make_memory_tools
from waifu_types import (
    AssistantMessage,
    CharacterInfo,
    ConversationMode,
    HookContext,
    RequestMeta,
    ToolCall,
    ToolCallFunction,
)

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
    assert _safe_scope("...") == "document"
    assert _safe_document_name("discord:dm:123") == "discord_dm_123.md"
    assert _safe_document_name("notes.md") == "notes.md"

    # 含非 ASCII（中文名）時加短 hash，避免「小雲」與其他中文角色互撞
    assert _safe_scope("中文:room:1") != _safe_scope("日文:room:1")
    assert _safe_scope("中文:room:1").startswith("room_1_")
    assert _safe_scope("小雲") != _safe_scope("大白")
    assert _safe_scope("小雲") == _safe_scope("小雲")  # 同輸入應穩定
    # 全中文名不可回傳空 scope 或撞到 document
    assert _safe_scope("小雲") not in ("", "document")
    # ASCII 部分保留，短 hash 為 8 位 hex
    assert len(_safe_scope("中文:room:1").rsplit("_", 1)[1]) == 8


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
    assert ("GET", "/profile", {"scope": "rel_Shuvi_discord_123", "user": "discord:123", "agent": "Shuvi"}, {}) in seen
    assert ("GET", "/profile", {"scope": "user_discord_123", "user": "discord:123"}, {}) in seen


async def test_load_for_context_group_skips_personal_profiles_but_keeps_group_facts():
    seen: list[tuple[str, str, dict, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        seen.append((request.method, request.url.path, dict(request.url.params), body))
        if request.url.path == "/query":
            return httpx.Response(
                200,
                json={"facts": [{"id": "g-1", "subject": "Team", "predicate": "uses", "object": "Python"}]},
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
    assert "## Relevant Facts" in content
    assert "Team uses Python" in content
    assert "## Relationship" not in content
    assert "## User Traits" not in content
    assert len(seen) == 1
    assert seen[0][1] == "/query"
    assert seen[0][3]["scope"] == "discord_channel_999"


async def test_load_for_context_world_uses_speaker_for_relationship_and_traits():
    seen: list[tuple[str, str, dict, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        seen.append((request.method, request.url.path, dict(request.url.params), body))
        if request.url.path == "/query":
            return httpx.Response(
                200,
                json={"facts": [{"id": "w-1", "subject": "World", "predicate": "has", "object": "Tea Bar"}]},
            )
        if request.url.path == "/profile":
            return httpx.Response(
                200,
                json={
                    "relationship": [
                        {
                            "id": "r-1",
                            "subject": "小雲",
                            "predicate": "knows",
                            "object": "Shuvi",
                            "description": "vrchat buddy",
                            "confidence": 0.9,
                        }
                    ],
                    "traits": [
                        {
                            "id": "t-1",
                            "subject": "小雲",
                            "predicate": "likes",
                            "object": "matcha",
                            "description": "favorite drink",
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
        conversation_id="vrchat:wrld_a:7",
        mode=ConversationMode.world,
        source="vrchat",
        user_id="usr_yun",
        display_name="小雲",
    )

    messages = await store.load_for_context(ctx, "vrchat:wrld_a:7")

    assert len(messages) == 1
    content = str(messages[0].content)
    assert "## Relationship" in content
    assert "vrchat buddy" in content
    assert "## Relevant Facts" in content
    assert "World has Tea Bar" in content
    assert "## User Traits" in content
    assert "matcha" in content

    by_path = {path: (method, params, body) for method, path, params, body in seen}
    assert by_path["/query"][2]["scope"] == "vrchat_wrld_a_7"
    assert (
        "GET",
        "/profile",
        {"scope": "rel_Shuvi_vrchat_usr_yun", "user": "vrchat:usr_yun", "agent": "Shuvi"},
        {},
    ) in seen
    assert ("GET", "/profile", {"scope": "user_vrchat_usr_yun", "user": "vrchat:usr_yun"}, {}) in seen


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
        "user": "discord:123",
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
        "user": "owner",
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
    assert ("GET", "/profile", {"scope": "user_owner", "user": "owner"}) in seen
    assert ("GET", "/profile", {"scope": "ws_conv-b", "user": "owner"}) in seen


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


def test_render_query_summary_reads_history_tree_chunk_content():
    summary = render_query_summary(
        {
            "chunks": [
                {"id": "c-1", "content": "Alice visited Kyoto in spring.", "score": 0.9},
                {"text": "Legacy chunk format", "source": "notes.md"},
            ]
        }
    )
    assert "## Supporting Excerpts" in summary
    assert "- Alice visited Kyoto in spring." in summary
    assert "- Legacy chunk format [source: notes.md]" in summary


async def test_blank_display_name_profile_keyed_by_user_key():
    seen: list[tuple[str, str, dict, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        seen.append((request.method, request.url.path, dict(request.url.params), body))
        if request.url.path == "/query":
            return httpx.Response(200, json={"chunks": [{"id": "c-1", "content": "remembered excerpt", "score": 0.8}]})
        if request.url.path == "/profile":
            return httpx.Response(200, json={"relationship": [], "traits": []})
        if request.url.path == "/documents":
            return httpx.Response(200, json={"status": "success"})
        raise AssertionError(f"unexpected request: {request.method} {request.url.path}")

    store = HistoryTreeStore(base_url="http://ht.local", transport=httpx.MockTransport(handler))
    ctx = _make_ctx("hello", conversation_id="discord:dm:123", mode=ConversationMode.direct, display_name="   ")
    ctx.new_messages = [AssistantMessage(content="hi")]
    ctx.response = "hi"

    messages = await store.load_for_context(ctx, "discord:dm:123")
    await store.save_for_context(ctx, "discord:dm:123", [])

    assert len(messages) == 1
    assert "remembered excerpt" in str(messages[0].content)
    # profile 以 user_key 為鍵，不因 display_name 空白而略過
    assert ("GET", "/profile", {"scope": "user_discord_123", "user": "discord:123"}) in [
        (m, p, params) for m, p, params, _ in seen
    ]
    documents = [body for m, p, _, body in seen if p == "/documents"]
    assert documents[0]["profile"]["user"] == "discord:123"


async def test_fact_endpoints_forward_non_default_graph():
    seen: list[tuple[str, str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, dict(request.url.params)))
        if request.url.path == "/facts":
            return httpx.Response(200, json={"facts": [], "count": 0})
        return httpx.Response(200, json={"status": "ok"})

    store = HistoryTreeStore(
        base_url="http://ht.local",
        query_graph="all",
        ingest_graph="self",
        transport=httpx.MockTransport(handler),
    )

    await store.list_facts("room:1")
    await store.list_conflicts("room:1")
    await store.fact_history("room:1", "f-1")
    await store.archive_fact("room:1", "f-1")

    assert seen == [
        ("GET", "/facts", {"scope": "room_1", "status": "ACTIVE", "limit": "50", "graph": "all"}),
        ("GET", "/facts/conflicts", {"scope": "room_1", "graph": "self"}),
        ("GET", "/facts/f-1/history", {"scope": "room_1", "graph": "self"}),
        ("DELETE", "/facts/f-1", {"scope": "room_1", "graph": "self"}),
    ]


async def test_save_for_context_writes_character_experience_on_autonomous_turn():
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={"status": "ok"})

    store = HistoryTreeStore(base_url="http://ht.local", transport=httpx.MockTransport(handler))
    ctx = _make_ctx("", conversation_id="vrchat:wrld_a:7", mode=ConversationMode.session)
    ctx.character = CharacterInfo(name="小雲")
    ctx.request.metadata[RequestMeta.AUTONOMOUS] = True
    ctx.request.metadata[RequestMeta.WORLD] = {
        "world_id": "wrld_a",
        "instance_id": "7",
        "name": "測試房",
        "players": ["usr_guest"],
    }
    ctx.new_messages = [
        AssistantMessage(
            tool_calls=[ToolCall(id="c1", function=ToolCallFunction(name="vrchat_emote", arguments="{}"))]
        ),
        AssistantMessage(content="這裡真漂亮"),
    ]
    ctx.response = "這裡真漂亮"

    await store.save_for_context(ctx, "vrchat:wrld_a:7", [])

    # 第一個是對話 document，第二個是角色經歷 document
    assert len(captured) == 2
    experience = captured[1]
    assert experience["scope"] == _character_scope("小雲")
    assert experience["kind"] == "document"
    assert "測試房" in experience["text"]
    assert "小雲 做了: vrchat_emote" in experience["text"]
    assert "小雲 說: 這裡真漂亮" in experience["text"]
    # 自主回合是 session 模式，不寫使用者 profile
    assert "profile" not in captured[0]


async def test_save_for_context_story_mode_skips_character_experience():
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={"status": "ok"})

    store = HistoryTreeStore(base_url="http://ht.local", transport=httpx.MockTransport(handler))
    ctx = _make_ctx("", conversation_id="vrchat:wrld_a:7", mode=ConversationMode.session)
    ctx.character = CharacterInfo(name="小雲", memory_mode="story")
    ctx.request.metadata[RequestMeta.AUTONOMOUS] = True
    ctx.request.metadata[RequestMeta.WORLD] = {"world_id": "wrld_a", "name": "測試房"}
    ctx.new_messages = [AssistantMessage(content="hi")]
    ctx.response = "hi"

    await store.save_for_context(ctx, "vrchat:wrld_a:7", [])

    assert len(captured) == 1  # 只有對話 document，無角色經歷


async def test_query_only_autonomous_turn_skips_character_experience():
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={"status": "ok"})

    store = HistoryTreeStore(base_url="http://ht.local", transport=httpx.MockTransport(handler))
    ctx = _make_ctx("", conversation_id="vrchat:wrld_a:7", mode=ConversationMode.session)
    ctx.character = CharacterInfo(name="小雲")
    ctx.request.metadata[RequestMeta.AUTONOMOUS] = True
    ctx.request.metadata[RequestMeta.WORLD] = {"world_id": "wrld_a", "name": "測試房"}
    ctx.new_messages = [
        AssistantMessage(
            tool_calls=[ToolCall(id="c1", function=ToolCallFunction(name="vrchat_snapshot", arguments="{}"))]
        ),
        AssistantMessage(
            tool_calls=[ToolCall(id="c2", function=ToolCallFunction(name="vrchat_detect_people", arguments="{}"))]
        ),
    ]
    ctx.response = ""

    await store.save_for_context(ctx, "vrchat:wrld_a:7", [])

    # 只有對話 document，查詢類工具的自主回合不寫角色經歷
    assert len(captured) == 1
    assert captured[0]["kind"] == "conversation"


async def test_non_query_tool_without_speech_still_writes_character_experience():
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={"status": "ok"})

    store = HistoryTreeStore(base_url="http://ht.local", transport=httpx.MockTransport(handler))
    ctx = _make_ctx("", conversation_id="vrchat:wrld_a:7", mode=ConversationMode.session)
    ctx.character = CharacterInfo(name="小雲")
    ctx.request.metadata[RequestMeta.AUTONOMOUS] = True
    ctx.request.metadata[RequestMeta.WORLD] = {"world_id": "wrld_a", "name": "測試房"}
    ctx.new_messages = [
        AssistantMessage(
            tool_calls=[ToolCall(id="c1", function=ToolCallFunction(name="vrchat_move", arguments="{}"))]
        ),
    ]
    ctx.response = ""

    await store.save_for_context(ctx, "vrchat:wrld_a:7", [])

    assert len(captured) == 2
    assert captured[1]["kind"] == "document"
    assert captured[1]["scope"] == _character_scope("小雲")
    assert "小雲 做了: vrchat_move" in captured[1]["text"]


async def test_load_for_context_injects_character_memory_on_autonomous_turn():
    seen: list[tuple[str, str, dict, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        seen.append((request.method, request.url.path, dict(request.url.params), body))
        if request.url.path == "/query":
            scope = body.get("scope")
            if scope == _character_scope("小雲"):
                query = body.get("query", "")
                if "喜歡" in query:
                    return httpx.Response(
                        200,
                        json={"facts": [{"id": "i-1", "subject": "小雲", "predicate": "likes", "object": "茶"}]},
                    )
                return httpx.Response(
                    200,
                    json={"facts": [{"id": "e-1", "subject": "小雲", "predicate": "visited", "object": "測試房"}]},
                )
            return httpx.Response(200, json={"facts": []})
        if request.url.path == "/profile":
            return httpx.Response(200, json={"relationship": [], "traits": []})
        raise AssertionError(f"unexpected request: {request.method} {request.url.path}")

    store = HistoryTreeStore(base_url="http://ht.local", transport=httpx.MockTransport(handler))
    ctx = _make_ctx("", conversation_id="vrchat:wrld_a:7", mode=ConversationMode.session)
    ctx.character = CharacterInfo(name="小雲")
    ctx.request.metadata[RequestMeta.AUTONOMOUS] = True
    ctx.request.metadata[RequestMeta.WORLD] = {"world_id": "wrld_a", "name": "測試房"}

    messages = await store.load_for_context(ctx, "vrchat:wrld_a:7")

    assert len(messages) == 1
    content = str(messages[0].content)
    assert "## 小雲 的經歷" in content.replace("小雲 的", "小雲 的")
    assert "小雲 visited 測試房" in content
    assert "小雲 likes 茶" in content


async def test_memory_forget_tries_injected_scopes():
    seen: list[tuple[str, str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, dict(request.url.params)))
        if request.method == "DELETE":
            scope = request.url.params.get("scope")
            if scope == "rel_Shuvi_discord_123":
                return httpx.Response(200, json={"id": "f-1", "status": "ARCHIVED"})
            return httpx.Response(404, json={"detail": "not found"})
        raise AssertionError(f"unexpected request: {request.method} {request.url.path}")

    store = HistoryTreeStore(base_url="http://ht.local", transport=httpx.MockTransport(handler))
    tools = {
        t.name: t
        for t in make_memory_tools(
            store,
            "discord:dm:123",
            character_name="Shuvi",
            user_key="discord:123",
        )
    }

    out = await tools["memory_forget"].invoke('{"fact_id": "f-1"}')
    assert "f-1" in out
    # 依序嘗試 conversation → user → rel scope，找到 rel 後停止
    assert [params.get("scope") for _, _, params in seen] == [
        "discord_dm_123",
        "user_discord_123",
        "rel_Shuvi_discord_123",
    ]


async def test_memory_remember_autonomous_writes_to_character_scope():
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={"status": "ok"})

    store = HistoryTreeStore(base_url="http://ht.local", transport=httpx.MockTransport(handler))
    tools = {
        t.name: t
        for t in make_memory_tools(
            store,
            "vrchat:wrld_a:7",
            character_name="小雲",
            autonomous=True,
        )
    }

    out = await tools["memory_remember"].invoke('{"text": "我喜歡喝茶"}')
    assert "ok" in out
    assert captured[0]["scope"] == _character_scope("小雲")
    assert captured[0]["kind"] == "document"

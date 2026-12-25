import hashlib
from unittest.mock import AsyncMock, Mock

import pytest
from conftest import make_request
from hai.tool import Tool

from waifu.config import PermissionsConfig
from waifu.gateway.adapters.discord import _make_discord_reply_fn
from waifu.gateway.adapters.telegram import _make_telegram_reply_fn
from waifu.hook import HookRegistry
from waifu.plugin import PluginManager, PluginRegistry, ToolPlugin
from waifu.service.approval import ApprovalService
from waifu.service.permission import PermissionService, ToolCallService
from waifu_types import ConversationMode, Event, EventName, RequestMeta

pytestmark = pytest.mark.unit


def test_owner_requires_true_or_matching_source_and_user():
    permissions = PermissionService(PermissionsConfig(owners=["discord:discord:user:42"]))
    request = make_request("hi", source="discord", user_id="discord:user:42")
    assert permissions.is_owner(request)
    request.source = "telegram"
    assert not permissions.is_owner(request)
    request.metadata[RequestMeta.OWNER] = 1
    assert not permissions.is_owner(request)
    request.metadata[RequestMeta.OWNER] = True
    assert permissions.is_owner(request)


def test_user_key_skips_unstable_sender():
    from waifu_types import Sender

    permissions = PermissionService(PermissionsConfig())
    request = make_request("hi", source="vrchat", user_id="usr_yun")
    request.mode = ConversationMode.world
    assert permissions.user_key(request) == "vrchat:usr_yun"

    # 無穩定 VRChat id 的臨時身分（如語音 fallback）不寫長期個人記憶
    request.sender = Sender(user_id="vrchat:voice", display_name="VRChat", stable=False)
    assert permissions.user_key(request) is None


def test_tools_are_filtered_per_request():
    names = ["shell", "webfetch", "skill", "mcp_demo", "plugin_demo", "websearch"]
    tools = [Tool(name, "", {}, str) for name in names]
    permissions = PermissionService(PermissionsConfig())
    request = make_request("hi")
    assert [t.name for t in permissions.visible_tools(request, tools)] == ["webfetch", "websearch"]
    request.metadata[RequestMeta.OWNER] = True
    assert permissions.visible_tools(request, tools) == tools


async def test_expired_tool_does_not_execute():
    request = make_request("hi", conversation_id="room")
    request.metadata[RequestMeta.OWNER] = True
    events = []
    request.reply_fn = lambda *, event: events.append(event)
    audit = Mock()
    calls = ToolCallService(PermissionService(PermissionsConfig()), ApprovalService(0), audit)
    func = Mock()
    (tool,) = calls.tools_for(request, [Tool("write", "", {}, func)])
    result = await tool.invoke('{"z":1,"a":"嗨"}')
    assert result.startswith("[expired]")
    func.assert_not_called()
    requested, resolved = events
    expected = '{"arguments":{"a":"嗨","z":1},"conversation_id":"room","tool":"write"}'
    assert requested.data["action_hash"] == hashlib.sha256(expected.encode()).hexdigest()
    assert resolved.data == {"id": requested.data["id"], "status": "expired"}
    assert audit.record.call_args.kwargs["decision"] == "expired"


async def test_tool_exception_is_audited_and_propagated():
    audit = Mock()
    calls = ToolCallService(PermissionService(PermissionsConfig()), ApprovalService(10), audit)
    original = Tool("websearch", "", {}, AsyncMock(side_effect=ValueError("failed")))
    (tool,) = calls.tools_for(make_request("hi"), [original])
    with pytest.raises(ValueError, match="failed"):
        await tool.invoke("{}")
    audit.record.assert_called_once()
    fields = audit.record.call_args.kwargs
    assert fields["error"] is True
    assert fields["decision"] == "allowed"
    assert fields["approval_id"] is None


async def test_approval_prompt_in_discord_and_telegram():
    event = Event(
        event=EventName.APPROVAL_REQUESTED, data={"id": "abc", "tool": "write", "arguments": {"path": "file.txt"}}
    )
    message = AsyncMock()
    await _make_discord_reply_fn(message)(event=event)
    await _make_telegram_reply_fn(message)(event=event)
    for send in (message.channel.send, message.reply_text):
        send.assert_awaited_once()
        text = send.await_args.args[0]
        assert "write" in text and "file.txt" in text
        assert "回覆 /approve abc 或 /deny abc" in text


async def test_source_tools_allows_plugin_and_named_tools_per_source():
    registry = PluginRegistry()
    manager = PluginManager(HookRegistry(), registry, Mock(), Mock(), Mock(), Mock())
    vrchat_tools = [Tool("vrchat_move", "", {}, str), Tool("vrchat_look", "", {}, str)]
    await manager.load(ToolPlugin("vrchat", vrchat_tools))

    all_tools = [*vrchat_tools, Tool("read", "", {}, str), Tool("shell", "", {}, str), Tool("websearch", "", {}, str)]
    permissions = PermissionService(
        PermissionsConfig(source_tools={"vrchat": ["plugin:vrchat", "read"]}),
        plugin_tools=manager.plugin_tools,
    )

    vrchat_req = make_request("hi", source="vrchat", user_id="guest")
    assert [t.name for t in permissions.visible_tools(vrchat_req, all_tools)] == [
        "vrchat_move",
        "vrchat_look",
        "read",
        "websearch",
    ]
    discord_req = make_request("hi", source="discord", user_id="guest")
    assert [t.name for t in permissions.visible_tools(discord_req, all_tools)] == ["websearch"]

    await manager.disable("vrchat")
    assert [t.name for t in permissions.visible_tools(vrchat_req, all_tools)] == ["read", "websearch"]


async def test_source_tools_direct_invoke_and_confirm_rules():
    audit = Mock()
    permissions = PermissionService(
        PermissionsConfig(source_tools={"waifu_node": ["demo", "write", "assign_worker"]}),
    )
    calls = ToolCallService(permissions, ApprovalService(0), audit)

    node_req = make_request("", source="waifu_node", user_id="guest")
    node_req.reply_fn = lambda **_kw: None

    ok_tool = Tool("demo", "", {}, AsyncMock(return_value="ok"))
    assert await calls.invoke(node_req, ok_tool, {}) == "ok"

    denied_tool = Tool("shell", "", {}, AsyncMock())
    with pytest.raises(PermissionError, match="shell"):
        await calls.invoke(node_req, denied_tool, {})

    for guarded in ("write", "assign_worker"):
        fn = Mock()
        result = await calls.invoke(node_req, Tool(guarded, "", {}, fn), {})
        assert result == f"[expired] {guarded}"
        fn.assert_not_called()


async def test_source_tools_exclusions_block_non_owner_but_allow_owner():
    registry = PluginRegistry()
    manager = PluginManager(HookRegistry(), registry, Mock(), Mock(), Mock(), Mock())
    vrchat_tools = [
        Tool("vrchat_move", "", {}, str),
        Tool("vrchat_social_query", "", {}, str),
        Tool("vrchat_social_join", "", {}, str),
    ]
    await manager.load(ToolPlugin("vrchat", vrchat_tools))

    all_tools = [*vrchat_tools, Tool("shell", "", {}, str)]
    permissions = PermissionService(
        PermissionsConfig(
            owners=["vrchat:usr_owner"],
            public_tools=[],
            source_tools={"vrchat": ["-vrchat_social_join", "plugin:vrchat", "-vrchat_social_query"]},
        ),
        plugin_tools=manager.plugin_tools,
    )

    guest_req = make_request("hi", source="vrchat", user_id="usr_guest")
    assert [t.name for t in permissions.visible_tools(guest_req, all_tools)] == ["vrchat_move"]
    assert not permissions.can_use(guest_req, "vrchat_social_join")
    assert not permissions.can_use(guest_req, "vrchat_social_query")

    owner_req = make_request("hi", source="vrchat", user_id="usr_owner")
    assert [t.name for t in permissions.visible_tools(owner_req, all_tools)] == [t.name for t in all_tools]

    calls = ToolCallService(permissions, ApprovalService(0), Mock())
    with pytest.raises(PermissionError, match="vrchat_social_join"):
        await calls.invoke(guest_req, vrchat_tools[2], {})

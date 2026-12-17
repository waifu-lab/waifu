import hashlib
from unittest.mock import AsyncMock, Mock

import pytest
from conftest import make_request
from hai.tool import Tool

from waifu.config import PermissionsConfig
from waifu.gateway.adapters.discord import _make_discord_reply_fn
from waifu.gateway.adapters.telegram import _make_telegram_reply_fn
from waifu.service.approval import ApprovalService
from waifu.service.permission import PermissionService, ToolCallService
from waifu_types import Event, EventName, RequestMeta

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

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


def test_always_confirm_protects_node_control_tools_even_with_empty_confirm_tools():
    permissions = PermissionService(PermissionsConfig(confirm_tools=[]))

    for dangerous in (
        "assign_worker",
        "node_exec",
        "node_exec__Home_PC",
        "node_type_text",
        "node_type_text__Home_PC",
        "node_key_press__Home_PC",
        "node_key_down__Home_PC",
        "node_key_up__Home_PC",
        "node_mouse_move__Home_PC",
        "node_mouse_click__Home_PC",
        "node_mouse_scroll__Home_PC",
    ):
        assert permissions.requires_confirmation(dangerous), f"{dangerous} should require confirmation"

    for readonly in (
        "node_screenshot__Home_PC",
        "node_active_window__Home_PC",
        "node_window_list__Home_PC",
        "node_sysinfo__Home_PC",
        "node_audio_devices__Home_PC",
        "read",
    ):
        assert not permissions.requires_confirmation(readonly), f"{readonly} should not require confirmation"


def test_confirm_tools_supports_wildcards():
    permissions = PermissionService(PermissionsConfig(confirm_tools=["mcp_danger_*", "custom_?_op"]))

    assert permissions.requires_confirmation("mcp_danger_delete")
    assert permissions.requires_confirmation("custom_a_op")
    assert not permissions.requires_confirmation("mcp_safe_list")
    assert not permissions.requires_confirmation("custom_ab_op")


def test_cron_requires_confirmation_only_for_shell_create_or_update(tmp_dir):
    from contextlib import closing

    from waifu.store.cron import CronStore
    from waifu.store.models import Database

    with closing(Database(tmp_dir / "cron_perm.db")) as db:
        db.init()
        store = CronStore()
        store.create(name="rem_job", type="every", schedule="1h", command="drink water", kind="reminder")
        store.create(name="sh_job", type="cron", schedule="0 9 * * *", command="echo hi", kind="shell")

        permissions = PermissionService(PermissionsConfig(confirm_tools=[]), cron_store=store)

        # Reminder creation / listing / deletion / disable do not require confirmation
        assert not permissions.requires_confirmation(
            "cron",
            {
                "action": "create",
                "name": "med",
                "schedule_type": "at",
                "schedule": "2026-05-01T20:00:00",
                "command": "吃藥",
            },
        )
        assert not permissions.requires_confirmation(
            "cron",
            {
                "action": "create",
                "name": "med2",
                "schedule_type": "at",
                "schedule": "2026-05-01T20:00:00",
                "command": "吃藥",
                "kind": "reminder",
            },
        )
        assert not permissions.requires_confirmation("cron", {"action": "list"})
        assert not permissions.requires_confirmation("cron", {"action": "delete", "name": "sh_job"})
        assert not permissions.requires_confirmation("cron", {"action": "disable", "name": "sh_job"})

        # Creating a shell cron job requires confirmation
        assert permissions.requires_confirmation(
            "cron",
            {
                "action": "create",
                "name": "backup",
                "schedule_type": "cron",
                "schedule": "0 3 * * *",
                "command": "tar -czf /tmp/a.tgz /data",
                "kind": "shell",
            },
        )

        # Updating a reminder into a shell job requires confirmation
        assert permissions.requires_confirmation(
            "cron",
            {"action": "update", "name": "rem_job", "kind": "shell"},
        )

        # Updating an existing shell job (even without repeating kind) requires confirmation
        assert permissions.requires_confirmation(
            "cron",
            {"action": "update", "name": "sh_job", "command": "echo modified"},
        )

        # Updating an existing reminder job without changing to shell does not require confirmation
        assert not permissions.requires_confirmation(
            "cron",
            {"action": "update", "name": "rem_job", "command": "drink tea"},
        )

        # Changing an existing shell job into a reminder does not require confirmation
        assert not permissions.requires_confirmation(
            "cron",
            {"action": "update", "name": "sh_job", "kind": "reminder"},
        )


async def test_cron_shell_approval_includes_command_schedule_and_binds_action_hash(tmp_dir):
    from contextlib import closing

    from waifu.service.approval import ApprovalConflict
    from waifu.store.cron import CronStore
    from waifu.store.models import Database

    with closing(Database(tmp_dir / "cron_approval.db")) as db:
        db.init()
        store = CronStore()
        store.create(name="existing_sh", type="cron", schedule="0 9 * * *", command="echo old", kind="shell")

        permissions = PermissionService(PermissionsConfig(confirm_tools=[]), cron_store=store)
        approvals = ApprovalService(30)
        audit = Mock()
        calls = ToolCallService(permissions, approvals, audit)

        executed: list[dict] = []
        cron_tool = Tool("cron", "", {}, lambda **kw: executed.append(kw) or "[ok]")

        request = make_request("schedule it", conversation_id="conv-cron")
        request.metadata[RequestMeta.OWNER] = True

        # 1) Reminder creation executes immediately without any approval event
        events_rem: list[Event] = []
        request.reply_fn = lambda *_a, event=None, **_kw: events_rem.append(event) if event else None
        res_rem = await calls.invoke(
            request,
            cron_tool,
            {
                "action": "create",
                "name": "take_med",
                "schedule_type": "at",
                "schedule": "2026-05-01T20:00:00",
                "command": "提醒吃藥",
            },
        )
        assert res_rem == "[ok]"
        assert events_rem == []

        # 2) Shell creation triggers approval containing full command & schedule, bound to action_hash
        events_sh: list[Event] = []

        def on_sh_event(*_a, event=None, **_kw):
            if event is None:
                return
            events_sh.append(event)
            if event.event == EventName.APPROVAL_REQUESTED:
                approvals.decide(event.data["id"], True, event.data["action_hash"])

        request.reply_fn = on_sh_event
        res_sh = await calls.invoke(
            request,
            cron_tool,
            {
                "action": "create",
                "name": "backup",
                "schedule_type": "cron",
                "schedule": "0 3 * * *",
                "command": "echo backup_a",
                "kind": "shell",
            },
        )
        assert res_sh == "[ok]"
        req_event = next(e for e in events_sh if e.event == EventName.APPROVAL_REQUESTED)
        assert req_event.data["arguments"]["command"] == "echo backup_a"
        assert req_event.data["arguments"]["schedule"] == "0 3 * * *"
        first_hash = req_event.data["action_hash"]

        # 3) Modifying a single character of the command changes action_hash; old hash is rejected
        mismatch_raised = False

        def on_modified_event(*_a, event=None, **_kw):
            nonlocal mismatch_raised
            if event is None or event.event != EventName.APPROVAL_REQUESTED:
                return
            assert event.data["action_hash"] != first_hash
            try:
                approvals.decide(event.data["id"], True, first_hash)
            except ApprovalConflict:
                mismatch_raised = True
            approvals.decide(event.data["id"], False, event.data["action_hash"])

        request.reply_fn = on_modified_event
        res_mod = await calls.invoke(
            request,
            cron_tool,
            {
                "action": "create",
                "name": "backup",
                "schedule_type": "cron",
                "schedule": "0 3 * * *",
                "command": "echo backup_b",
                "kind": "shell",
            },
        )
        assert mismatch_raised
        assert res_mod == "[denied] cron"

        # 4) Updating existing shell job's command includes both new command and existing schedule in approval
        update_events: list[Event] = []

        def on_update_event(*_a, event=None, **_kw):
            if event is None:
                return
            update_events.append(event)
            if event.event == EventName.APPROVAL_REQUESTED:
                approvals.decide(event.data["id"], True, event.data["action_hash"])

        request.reply_fn = on_update_event
        res_upd = await calls.invoke(
            request,
            cron_tool,
            {"action": "update", "name": "existing_sh", "command": "echo new_cmd"},
        )
        assert res_upd == "[ok]"
        upd_event = next(e for e in update_events if e.event == EventName.APPROVAL_REQUESTED)
        assert upd_event.data["arguments"]["command"] == "echo new_cmd"
        assert upd_event.data["arguments"]["schedule"] == "0 9 * * *"

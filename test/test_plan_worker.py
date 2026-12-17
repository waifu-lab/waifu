import json

import pytest

from waifu.config import PermissionsConfig, WorkerConfig
from waifu.service.permission import PermissionService
from waifu.store.plan import format_plan_prompt, validate_plan_items
from waifu.worker.parsers import ParsedEvent, parse_claude_line, parse_codex_line
from waifu.worker.service import _build_argv_and_stdin, _resolve_cwd

pytestmark = pytest.mark.unit


def test_validate_plan_items_valid():
    assert validate_plan_items([]) == []
    items = validate_plan_items(
        [
            {"content": "  Inspect codebase  ", "status": "completed"},
            {"content": "Implement plan tool", "status": "in_progress"},
            {"content": "Write tests", "status": "pending"},
        ]
    )
    assert items == [
        {"content": "Inspect codebase", "status": "completed"},
        {"content": "Implement plan tool", "status": "in_progress"},
        {"content": "Write tests", "status": "pending"},
    ]


def test_validate_plan_items_rejects_multiple_in_progress():
    with pytest.raises(ValueError, match="At most one"):
        validate_plan_items(
            [
                {"content": "Task A", "status": "in_progress"},
                {"content": "Task B", "status": "in_progress"},
            ]
        )


@pytest.mark.parametrize(
    "bad_items",
    [
        "not-a-list",
        ["not-a-dict"],
        [{"content": "   ", "status": "pending"}],
        [{"content": "Task", "status": "done"}],
    ],
)
def test_validate_plan_items_rejects_invalid_inputs(bad_items):
    with pytest.raises(ValueError):
        validate_plan_items(bad_items)


def test_format_plan_prompt():
    assert format_plan_prompt([]) == ""
    assert format_plan_prompt([{"content": "Done", "status": "completed"}]) == ""

    prompt = format_plan_prompt(
        [
            {"content": "Step 1", "status": "completed"},
            {"content": "Step 2", "status": "in_progress"},
            {"content": "Step 3", "status": "pending"},
        ]
    )
    assert prompt == "## Current plan\n- [completed] Step 1\n- [in_progress] Step 2\n- [pending] Step 3"


def test_parse_claude_line_real_samples():
    # Real captured events from `claude -p --output-format stream-json --verbose`
    init_line = json.dumps({"type": "system", "subtype": "init", "cwd": "C:\\repo", "session_id": "abc"})
    assert parse_claude_line(init_line) == []

    thinking_line = json.dumps(
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "", "signature": "sig123"}],
            },
        }
    )
    assert parse_claude_line(thinking_line) == []

    tool_use_line = json.dumps(
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_01",
                        "name": "PowerShell",
                        "input": {
                            "command": "Get-ChildItem",
                            "description": "List files in current directory",
                        },
                    }
                ],
            },
        }
    )
    assert parse_claude_line(tool_use_line) == [ParsedEvent(progress="[PowerShell] List files in current directory")]

    text_line = json.dumps(
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "The current directory contains README.md and waifu/."}],
            },
        }
    )
    assert parse_claude_line(text_line) == [
        ParsedEvent(progress="The current directory contains README.md and waifu/.")
    ]

    result_ok = json.dumps(
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "result": "The current directory contains README.md and waifu/.",
        }
    )
    assert parse_claude_line(result_ok) == [
        ParsedEvent(final_result="The current directory contains README.md and waifu/.", is_error=False)
    ]

    result_err = json.dumps(
        {
            "type": "result",
            "subtype": "error_during_execution",
            "is_error": True,
            "result": "API error",
        }
    )
    assert parse_claude_line(result_err) == [ParsedEvent(final_result="API error", is_error=True)]
    assert parse_claude_line("plain stderr or noise") == []


def test_parse_codex_line_real_samples():
    # Real captured output from `codex exec --json -C . -`
    assert parse_codex_line("WARNING: proceeding, even though we could not update PATH") == []
    assert parse_codex_line("2026-04-17T00:00:00Z WARN codex_mcp_startup: failed to start") == []

    warning_item = json.dumps(
        {
            "type": "item.completed",
            "item": {
                "id": "item_0",
                "type": "error",
                "message": "MCP client failed to start",
                "severity": "warning",
            },
        }
    )
    assert parse_codex_line(warning_item) == []

    exec_tool_started = json.dumps(
        {"type": "item.started", "item": {"id": "item_3", "type": "tool_call", "tool": "exec"}}
    )
    assert parse_codex_line(exec_tool_started) == []

    other_tool_started = json.dumps(
        {"type": "item.started", "item": {"id": "item_3b", "type": "tool_call", "tool": "web_search"}}
    )
    assert parse_codex_line(other_tool_started) == [ParsedEvent(progress="[tool] web_search")]

    cmd_started = json.dumps(
        {
            "type": "item.started",
            "item": {
                "id": "item_4",
                "type": "command_execution",
                "command": "powershell.exe -Command Get-ChildItem",
                "aggregated_output": "",
                "exit_code": None,
                "status": "in_progress",
            },
        }
    )
    assert parse_codex_line(cmd_started) == [ParsedEvent(progress="[command] powershell.exe -Command Get-ChildItem")]

    commentary = json.dumps(
        {
            "type": "item.completed",
            "item": {
                "id": "item_2",
                "type": "agent_message",
                "text": "I'll check the directory without changing anything.",
                "phase": "commentary",
            },
        }
    )
    assert parse_codex_line(commentary) == [
        ParsedEvent(
            progress="I'll check the directory without changing anything.",
            final_result="I'll check the directory without changing anything.",
        )
    ]

    final_msg = json.dumps(
        {
            "type": "item.completed",
            "item": {
                "id": "item_5",
                "type": "agent_message",
                "text": "The current directory contains waifu/ and pyproject.toml.",
                "phase": "final_answer",
            },
        }
    )
    assert parse_codex_line(final_msg) == [
        ParsedEvent(
            progress="The current directory contains waifu/ and pyproject.toml.",
            final_result="The current directory contains waifu/ and pyproject.toml.",
        )
    ]

    failed = json.dumps({"type": "turn.failed", "error": {"message": "You have exceeded your usage limit"}})
    assert parse_codex_line(failed) == [ParsedEvent(final_result="You have exceeded your usage limit", is_error=True)]


def test_permissions_defaults_for_plan_and_workers():
    perms = PermissionsConfig()
    # 即使使用者的 confirm_tools 沒列出 assign_worker，也必須確認
    assert PermissionService(PermissionsConfig(confirm_tools=[])).requires_confirmation("assign_worker")
    assert "plan" not in perms.public_tools
    assert "assign_worker" not in perms.public_tools


def test_command_worker_sends_task_via_stdin_without_placeholder():
    cfg = WorkerConfig(name="w", kind="command", args=["--quiet"])
    argv, stdin = _build_argv_and_stdin(cfg, "/bin/tool", "do & rm", "/repo")
    assert argv[-2:] == ["/bin/tool", "--quiet"]
    assert stdin == "do & rm".encode("utf-8")


def test_command_worker_substitutes_placeholder():
    cfg = WorkerConfig(name="w", kind="command", args=["-m", "{prompt}"])
    argv, stdin = _build_argv_and_stdin(cfg, "/bin/tool", "hello", "/repo")
    assert argv[-3:] == ["/bin/tool", "-m", "hello"]
    assert stdin is None


def test_batch_wrapper_refuses_prompt_placeholder(monkeypatch):
    monkeypatch.setattr("waifu.worker.service.sys.platform", "win32")
    cfg = WorkerConfig(name="w", kind="command", args=["{prompt}"])
    with pytest.raises(ValueError):
        _build_argv_and_stdin(cfg, "C:/tools/agent.cmd", "x & del *", "C:/repo")


def test_relative_cwd_resolves_against_worker_cwd(tmp_dir):
    cfg = WorkerConfig(name="w", kind="command", cwd=str(tmp_dir))
    assert _resolve_cwd(cfg, None) == str(tmp_dir)
    assert _resolve_cwd(cfg, ".") == str(tmp_dir.resolve())
    assert _resolve_cwd(cfg, "sub") == str((tmp_dir / "sub").resolve())

"""Tests for the waifu CLI.

Tier breakdown:
  unit    — CLI argument routing / help text (no subprocess, calls cmd_* directly)
  offline — subprocess invocations that don't need a running server or LLM
  online  — CLI commands that talk to a running waifu server (skipped if offline)

Subprocess tests invoke the waifu entry point next to the test interpreter.
"""
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def cli_paths(tmp_dir, monkeypatch):
    from waifu.store import AppPaths

    monkeypatch.setenv("WAIFU_CONFIG_DIR", str(tmp_dir / "config"))
    monkeypatch.setenv("WAIFU_DATA_DIR", str(tmp_dir / "data"))
    monkeypatch.setenv("WAIFU_CONFIG", str(tmp_dir / "config" / "config.toml"))
    monkeypatch.setenv("WAIFU_GATEWAY_CONFIG", str(tmp_dir / "config" / "gateway.config.yaml"))
    return AppPaths.resolve()


@pytest.fixture
def offline_config(cli_paths, unused_tcp_port):
    cli_paths.config_file.write_text(
        '[provider]\nprovider = "openai"\napi_key = "test"\nmodel = "cli-test-model"\n'
        f'[gateway]\nhost = "127.0.0.1"\nport = {unused_tcp_port}\n',
        encoding="utf-8",
    )


def run_cli(*args: str, check: bool = False) -> subprocess.CompletedProcess:
    exe = Path(sys.executable).with_name("waifu.exe" if sys.platform == "win32" else "waifu")
    return subprocess.run(
        [exe, *args],
        capture_output=True,
        text=True,
        check=check,
    )


# ---------------------------------------------------------------------------
# Unit — argument routing (calls Python functions directly, no subprocess)
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_cli_main_no_args_prints_help(capsys):
    """waifu (no args) prints help text without error."""
    with patch.object(sys, "argv", ["waifu"]):
        from waifu.cli import main
        main()

    captured = capsys.readouterr()
    assert "waifu" in captured.out.lower() or "command" in captured.out.lower()


@pytest.mark.unit
def test_cli_config_routes_to_list(monkeypatch):
    """'waifu config list' calls _cmd_list without raising."""
    calls: list = []
    import waifu.cli.config as cfg_mod

    monkeypatch.setattr(cfg_mod, "_cmd_list", lambda: calls.append("list"))
    cfg_mod.cmd_config(["list"])
    assert calls == ["list"]


@pytest.mark.unit
def test_cli_config_get_requires_path():
    with pytest.raises(SystemExit):
        from waifu.cli.config import cmd_config
        cmd_config(["get"])


@pytest.mark.unit
def test_cli_config_set_requires_two_args():
    with pytest.raises(SystemExit):
        from waifu.cli.config import cmd_config
        cmd_config(["set", "only_one_arg"])


@pytest.mark.unit
def test_cli_unknown_command_exits():
    with patch.object(sys, "argv", ["waifu", "nonexistent_cmd_xyz"]):
        from waifu.cli import main
        with pytest.raises(SystemExit):
            main()


# ---------------------------------------------------------------------------
# Offline — subprocess CLI with an isolated configuration
# ---------------------------------------------------------------------------

@pytest.mark.offline
def test_cli_subprocess_help():
    result = run_cli()
    assert result.returncode == 0
    assert "waifu" in result.stdout.lower()


@pytest.mark.offline
def test_cli_version():
    result = run_cli("version")
    assert result.returncode == 0
    output = result.stdout + result.stderr
    assert output.strip() != ""


@pytest.mark.offline
@pytest.mark.usefixtures("offline_config")
def test_cli_config_list_offline():
    """config list in offline mode reads config.toml and prints it."""
    result = run_cli("config", "list")
    assert result.returncode == 0
    assert "cli-test-model" in result.stdout


@pytest.mark.offline
@pytest.mark.usefixtures("offline_config")
def test_cli_config_get_provider_model():
    result = run_cli("config", "get", "provider.model")
    assert result.returncode == 0
    assert result.stdout.strip() == "cli-test-model"


@pytest.mark.offline
@pytest.mark.usefixtures("offline_config")
def test_cli_skill_list():
    result = run_cli("skill", "list")
    assert result.returncode == 0


@pytest.mark.offline
@pytest.mark.usefixtures("offline_config")
def test_cli_mcp_list():
    result = run_cli("mcp", "list")
    assert result.returncode == 0


@pytest.fixture
def cli_database(cli_paths):
    """CLI list commands initialize and migrate SQLite, so use a seeded test database."""
    from waifu.store import ConversationStore, Database
    from waifu.store.repositories.character import CharacterRepository

    db = Database(cli_paths.db_file)
    db.init()
    CharacterRepository().create("Sky", "card.json")
    ConversationStore(default_character=lambda: "Sky").create_with_id("chat", "Sky chat")
    db.close()


@pytest.mark.offline
@pytest.mark.usefixtures("cli_database")
def test_cli_cron_list():
    result = run_cli("cron", "list")
    assert result.returncode == 0


@pytest.mark.offline
@pytest.mark.usefixtures("cli_database")
def test_cli_conversations_list():
    result = run_cli("conversations")
    assert result.returncode == 0
    assert "Sky chat" in result.stdout


@pytest.mark.offline
@pytest.mark.usefixtures("cli_database")
def test_cli_character_list():
    result = run_cli("character", "list")
    assert result.returncode == 0
    assert "Sky" in result.stdout


# ---------------------------------------------------------------------------
# Online — CLI interacts with a running waifu server
# ---------------------------------------------------------------------------

@pytest.mark.online
def test_cli_config_set_online():
    """config set goes through the server API when the server is running."""
    result = run_cli("config", "set", "provider.temperature", "0.7")
    assert result.returncode == 0
    assert "0.7" in result.stdout


@pytest.mark.online
def test_cli_cron_add_and_remove():
    """cron add / remove round-trip via the running server."""
    import uuid

    job_name = f"cli_test_{uuid.uuid4().hex[:6]}"
    add_result = run_cli(
        "cron", "add",
        "--name", job_name,
        "--type", "every",
        "--schedule", "1h",
        "--command", "echo cli_cron_test",
    )
    assert add_result.returncode == 0, add_result.stderr

    rm_result = run_cli("cron", "remove", job_name)
    assert rm_result.returncode == 0, rm_result.stderr

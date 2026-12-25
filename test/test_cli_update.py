"""CLI 的更新檢查：何時詢問、何時安靜略過，以及實際執行的安裝指令。"""

import sys
from types import SimpleNamespace

import httpx
import pytest

from waifu.cli import update

pytestmark = pytest.mark.unit


@pytest.fixture
def env(monkeypatch):
    """假的安裝環境：從 PyPI 以 pip 安裝、互動終端、有新版 9.9.9。"""
    state = SimpleNamespace(files={"INSTALLER": "pip"}, latest="9.9.9", answer="y", commands=[], returncode=0)

    def get(url, **_kwargs):
        return httpx.Response(200, json={"info": {"version": state.latest}}, request=httpx.Request("GET", url))

    def run(command):
        state.commands.append(command)
        return SimpleNamespace(returncode=state.returncode)

    monkeypatch.setattr(update.httpx, "get", get)
    monkeypatch.setattr(update.subprocess, "run", run)
    monkeypatch.setattr(update, "distribution", lambda _name: SimpleNamespace(read_text=state.files.get))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(update.console, "input", lambda _prompt: state.answer)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    return state


def test_accepting_installs_and_exits(env):
    with pytest.raises(SystemExit) as exc:
        update.offer_update()
    assert exc.value.code == 0
    assert env.commands == [[sys.executable, "-m", "pip", "install", "waifucore==9.9.9"]]


def test_uv_environment_uses_uv(env, monkeypatch):
    env.files["INSTALLER"] = "uv"
    monkeypatch.setattr(update.shutil, "which", lambda _name: "uv")
    with pytest.raises(SystemExit):
        update.cmd_update(["--yes"])
    assert env.commands == [["uv", "pip", "install", "--python", sys.executable, "waifucore==9.9.9"]]


@pytest.mark.parametrize("change", [{"answer": ""}, {"latest": update.__version__}, {"latest": "0.0.1"}])
def test_start_continues_without_update(env, change):
    vars(env).update(change)
    update.offer_update()
    assert env.commands == []


def test_start_never_asks_for_source_install_or_without_terminal(env, monkeypatch):
    def unexpected(*_args, **_kwargs):
        raise AssertionError("must not check PyPI")

    monkeypatch.setattr(update.httpx, "get", unexpected)
    env.files["direct_url.json"] = "{}"
    update.offer_update()
    del env.files["direct_url.json"]
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))
    update.offer_update()


@pytest.mark.usefixtures("env")
def test_offline_start_continues(monkeypatch):
    def offline(*_args, **_kwargs):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(update.httpx, "get", offline)
    update.offer_update()
    with pytest.raises(SystemExit):
        update.cmd_update([])


def test_windows_hands_off_to_a_new_window(env, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(update.subprocess, "CREATE_NEW_CONSOLE", 16, raising=False)
    monkeypatch.setattr(update.subprocess, "Popen", lambda command, **_kwargs: env.commands.append(command))
    with pytest.raises(SystemExit) as exc:
        update.offer_update()
    assert exc.value.code == 0
    assert env.commands[0][:3] == [sys.executable, "-m", "waifu.cli._update_worker"]
    assert env.commands[0][3:] == [sys.executable, "-m", "pip", "install", "waifucore==9.9.9"]


def test_failed_install_reports_error(env):
    env.returncode = 2
    with pytest.raises(SystemExit) as exc:
        update.cmd_update(["--yes"])
    assert exc.value.code == 2

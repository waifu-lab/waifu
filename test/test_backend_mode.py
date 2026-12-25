import json
import os
import subprocess
import sys
import time
import urllib.request

import pytest
import tomlkit

pytestmark = pytest.mark.offline

_CLI = [sys.executable, "-c", "from waifu.cli import main; main()"]


@pytest.fixture
def env(tmp_dir):
    e = dict(os.environ)
    e["WAIFU_CONFIG_DIR"] = str(tmp_dir / "cfg")
    e["WAIFU_DATA_DIR"] = str(tmp_dir / "data")
    e["PYTHONIOENCODING"] = "utf-8"
    e.pop("WAIFU_PARENT_PID", None)
    e.pop("WAIFU_API_KEY", None)
    return e


def _run(env, *args, **kwargs):
    return subprocess.run(
        [*_CLI, *args], env=env, capture_output=True, text=True, encoding="utf-8", timeout=60, **kwargs
    )


def _init_ok(env):
    e = {**env, "WAIFU_API_KEY": "sk-test"}
    proc = _run(e, "init", "--non-interactive", "--provider", "openai", "--model", "gpt-4o-mini")
    assert proc.returncode == 0, proc.stderr
    return proc


def test_version_json(env):
    proc = _run(env, "version", "--json")
    assert proc.returncode == 0, proc.stderr
    info = json.loads(proc.stdout)
    from waifu import __version__

    assert info["version"] == __version__


def test_init_non_interactive_writes_config(env, tmp_dir):
    _init_ok(env)
    text = (tmp_dir / "cfg" / "config.toml").read_text(encoding="utf-8")
    assert 'model = "gpt-4o-mini"' in text
    assert 'api_key = "sk-test"' in text


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("openai", "gpt-4o"),
        ("anthropic", "claude-sonnet-5-6"),
        ("google", "gemini-3.5-flash-lite"),
        ("ollama", "llama3.2"),
    ],
)
def test_init_writes_only_provider_key_and_model(env, tmp_dir, provider, model):
    proc = _run({**env, "WAIFU_API_KEY": "sk-test"}, "init", "-y", "--provider", provider)
    assert proc.returncode == 0, proc.stderr
    section = tomlkit.parse((tmp_dir / "cfg" / "config.toml").read_text(encoding="utf-8"))["provider"]
    assert section == {"provider": provider, "api_key": "sk-test", "model": model}


def test_init_writes_explicit_temperature(env, tmp_dir):
    proc = _run({**env, "WAIFU_API_KEY": "sk-test"}, "init", "-y", "--temperature", "0.7")
    assert proc.returncode == 0, proc.stderr
    assert "temperature = 0.7" in (tmp_dir / "cfg" / "config.toml").read_text(encoding="utf-8")


@pytest.mark.parametrize(("answer", "expected"), [("", None), ("0.7", 0.7)])
def test_init_prompt_temperature_can_be_blank(monkeypatch, answer, expected):
    from waifu.cli import init

    monkeypatch.setattr(init, "selected_input", lambda *_, **__: "anthropic")
    monkeypatch.setattr(init, "_masked_input", lambda _: "sk-test")
    answers = [answer]  # 重問就會 IndexError
    monkeypatch.setattr(
        init.Prompt, "ask", lambda prompt, default=None: answers.pop() if "Temperature" in prompt else default
    )
    config = init._prompt_provider_config("Provider")
    assert config.temperature == expected
    assert config.base_url is None


def test_init_non_interactive_requires_api_key(env):
    proc = _run(env, "init", "--non-interactive", "--provider", "openai")
    assert proc.returncode == 2
    assert "API key" in proc.stderr


def test_init_openai_compatible_without_api_key(env, tmp_dir):
    url = "http://localhost:8080/v1/chat/completions"
    proc = _run(
        env, "init", "--non-interactive", "--provider", "openai_compatible", "--base-url", url, "--model", "local"
    )
    assert proc.returncode == 0, proc.stderr
    text = (tmp_dir / "cfg" / "config.toml").read_text(encoding="utf-8")
    assert 'provider = "openai_compatible"' in text
    assert f'base_url = "{url}"' in text
    assert 'api_key = ""' in text


def test_init_openai_compatible_requires_base_url(env):
    proc = _run(env, "init", "--non-interactive", "--provider", "openai_compatible", "--model", "local")
    assert proc.returncode == 2
    assert "--base-url" in proc.stderr


def test_init_non_interactive_keeps_existing_without_force(env, tmp_dir):
    _init_ok(env)
    proc = _run({**env, "WAIFU_API_KEY": "sk-other"}, "init", "-y")
    assert proc.returncode == 0
    assert 'api_key = "sk-test"' in (tmp_dir / "cfg" / "config.toml").read_text(encoding="utf-8")

    proc = _run({**env, "WAIFU_API_KEY": "sk-other"}, "init", "-y", "--force")
    assert proc.returncode == 0
    assert 'api_key = "sk-other"' in (tmp_dir / "cfg" / "config.toml").read_text(encoding="utf-8")


def test_init_without_tty_refuses_to_prompt(env):
    proc = _run(env, "init", stdin=subprocess.DEVNULL)
    assert proc.returncode == 2
    assert "--non-interactive" in proc.stderr


def _start(env, *args):
    return subprocess.Popen(
        [*_CLI, "start", "--host", "127.0.0.1", "--port", "0", *args],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
    )


def _wait_ready(proc, timeout=60.0) -> dict:
    deadline = time.monotonic() + timeout
    assert proc.stdout is not None
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            break
        if line.startswith("WAIFU_READY "):
            return json.loads(line[len("WAIFU_READY ") :])
    pytest.fail("server did not print WAIFU_READY")


def test_start_port_zero_prints_ready_line(env):
    _init_ok(env)
    proc = _start(env)
    try:
        ready = _wait_ready(proc)
        assert ready["port"] > 0
        # 不一定等於 proc.pid：Windows venv 的 python.exe 會再啟一個子程序
        assert isinstance(ready["pid"], int)
        with urllib.request.urlopen(f"{ready['url']}/health", timeout=5) as resp:
            body = json.loads(resp.read())
        assert body == {"status": "ok", "version": ready["version"]}
    finally:
        proc.kill()
        proc.wait(timeout=10)


def test_start_exits_when_parent_dies(env):
    _init_ok(env)
    parent = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    proc = _start(env, "--parent-pid", str(parent.pid))
    try:
        _wait_ready(proc)
        assert proc.poll() is None
        parent.kill()
        parent.wait(timeout=10)
        proc.wait(timeout=20)
        assert proc.returncode is not None
    finally:
        parent.kill()
        proc.kill()

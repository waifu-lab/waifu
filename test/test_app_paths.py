import sys
from pathlib import Path

import pytest

from waifu.store.paths import AppPaths

pytestmark = pytest.mark.unit


@pytest.fixture
def home(tmp_dir, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda _: tmp_dir))
    monkeypatch.setattr(sys, "platform", "linux")
    for name in ("WAIFU_CONFIG_DIR", "WAIFU_DATA_DIR", "XDG_CONFIG_HOME", "XDG_DATA_HOME"):
        monkeypatch.delenv(name, raising=False)
    return tmp_dir


def test_linux_defaults(home):
    paths = AppPaths.resolve()
    assert paths.config_dir == home / ".config/waifu"
    assert paths.data_dir == home / ".local/share/waifu"


def test_linux_swaps_legacy_xdg_directories_once(home, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / "cfg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(home / "data"))
    config = home / "cfg/waifu"
    data = home / "data/waifu"
    (config / "skills/demo").mkdir(parents=True)
    (config / "skills/demo/SKILL.md").write_bytes(b"demo")
    data.mkdir(parents=True)
    (data / "config.toml").write_bytes(b"config")
    (data / "waifu.db").write_bytes(b"database")

    paths = AppPaths.resolve()
    assert paths.config_dir == config
    assert paths.data_dir == data
    assert paths.db_file.read_bytes() == b"database"
    assert (paths.skills_dir / "demo/SKILL.md").read_bytes() == b"demo"
    assert not (data / "config.toml").exists()
    (data / "config.toml").write_bytes(b"other")
    assert (AppPaths.resolve().config_dir / "config.toml").read_bytes() == b"config"


@pytest.mark.parametrize("override", ["WAIFU_CONFIG_DIR", "WAIFU_DATA_DIR"])
def test_directory_override_disables_migration(home, monkeypatch, override):
    config = home / ".config/waifu"
    data = home / ".local/share/waifu"
    data.mkdir(parents=True)
    (data / "config.toml").write_bytes(b"legacy")
    monkeypatch.setenv(override, str(config if override == "WAIFU_CONFIG_DIR" else data))
    AppPaths.resolve()
    assert (data / "config.toml").read_bytes() == b"legacy"
    assert not (config / "config.toml").exists()


def test_macos_moves_legacy_data(home, monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    old = home / ".config/waifu"
    old.mkdir(parents=True)
    (old / "mcp.json").write_bytes(b"{}")
    paths = AppPaths.resolve()
    assert paths.config_dir == home / "Library/Application Support/waifu"
    assert paths.data_dir == paths.config_dir / "data"
    assert paths.mcp_config_file.read_bytes() == b"{}"
    assert not old.exists()
    old.mkdir()
    AppPaths.resolve()
    assert old.is_dir()

import os
import sys
from pathlib import Path
from uuid import uuid4

from waifu.logger import logger

_APP = "waifu"


def _migrate_legacy_dirs(config_dir: Path, data_dir: Path) -> None:
    if sys.platform == "linux":
        if (data_dir / "config.toml").is_file() and not (config_dir / "config.toml").exists():
            config_dir.mkdir(parents=True, exist_ok=True)
            temp = data_dir.with_name(f".waifu-{uuid4().hex}")
            config_dir.rename(temp)
            data_dir.rename(config_dir)
            temp.rename(data_dir)
            logger.info("Swapped legacy waifu config and data directories: {} and {}", config_dir, data_dir)
    elif sys.platform == "darwin":
        old_data = Path.home() / ".config" / _APP
        if old_data.is_dir() and not data_dir.exists():
            config_dir.mkdir(parents=True, exist_ok=True)
            old_data.rename(data_dir)
            logger.info("Moved legacy waifu data directory from {} to {}", old_data, data_dir)


class AppPaths:
    """
    Config dir (config.toml, waifu.db):
    Windows     : %APPDATA%\\waifu\\
    macOS       : ~/Library/Application Support/waifu/
    Linux       : $XDG_CONFIG_HOME/waifu/  (fallback: ~/.config/waifu/)

    Data dir (conversations/, cards/, mcp/, skills/, agents/):
    Windows     : %USERPROFILE%\\Documents\\waifu\\
    macOS       : ~/Library/Application Support/waifu/data/
    Linux       : $XDG_DATA_HOME/waifu/  (fallback: ~/.local/share/waifu/)

    Env overrides:
    WAIFU_DATA_DIR    override data directory
    WAIFU_CONFIG_DIR  override config directory
    WAIFU_CONFIG      override full path to config.toml
    WAIFU_GATEWAY_CONFIG override full path to gateway.config.yaml
    """

    def __init__(self, data_dir: Path, config_dir: Path) -> None:
        self.data_dir = data_dir
        self.config_dir = config_dir

    @property
    def config_file(self) -> Path:
        if env := os.environ.get("WAIFU_CONFIG"):
            return Path(env)
        return self.config_dir / "config.toml"

    @property
    def gateway_config_file(self) -> Path:
        if env := os.environ.get("WAIFU_GATEWAY_CONFIG"):
            return Path(env)
        return self.config_dir / "gateway.config.yaml"

    @property
    def db_file(self) -> Path:
        return self.config_dir / "waifu.db"

    @property
    def mcp_config_file(self) -> Path:
        return self.data_dir / "mcp.json"

    @property
    def conversations_dir(self) -> Path:
        return self.data_dir / "conversations"

    @property
    def skills_dir(self) -> Path:
        return self.data_dir / "skills"

    @property
    def agents_dir(self) -> Path:
        return self.data_dir / "agents"

    @property
    def mcp_dir(self) -> Path:
        return self.data_dir / "mcp"

    @property
    def cards_dir(self) -> Path:
        return self.data_dir / "cards"

    @property
    def characters_dir(self) -> Path:
        return self.data_dir / "characters"

    @property
    def memory_dir(self) -> Path:
        return self.data_dir / "memory"

    @property
    def plugins_dir(self) -> Path:
        return self.data_dir / "plugins"

    @property
    def attachments_dir(self) -> Path:
        return self.data_dir / "attachments"

    @property
    def workers_dir(self) -> Path:
        return self.data_dir / "workers"

    def ensure_dirs(self) -> None:
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.conversations_dir.mkdir(parents=True, exist_ok=True)
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        self.agents_dir.mkdir(parents=True, exist_ok=True)
        self.mcp_dir.mkdir(parents=True, exist_ok=True)
        self.cards_dir.mkdir(parents=True, exist_ok=True)
        self.characters_dir.mkdir(parents=True, exist_ok=True)
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.plugins_dir.mkdir(parents=True, exist_ok=True)
        self.attachments_dir.mkdir(parents=True, exist_ok=True)
        self.workers_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def resolve(cls) -> "AppPaths":
        """Build AppPaths from environment + platform defaults."""
        config_override = os.environ.get("WAIFU_CONFIG_DIR")
        data_override = os.environ.get("WAIFU_DATA_DIR")
        if config_override:
            config_dir = Path(config_override)
        elif sys.platform == "win32":
            config_dir = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / _APP
        elif sys.platform == "darwin":
            config_dir = Path.home() / "Library" / "Application Support" / _APP
        else:
            config_dir = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / _APP

        if data_override:
            data_dir = Path(data_override)
        elif sys.platform == "win32":
            data_dir = Path(os.environ.get("USERPROFILE", Path.home())) / "Documents" / _APP
        elif sys.platform == "darwin":
            data_dir = Path.home() / "Library" / "Application Support" / _APP / "data"
        else:
            data_dir = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / _APP

        if not config_override and not data_override:
            _migrate_legacy_dirs(config_dir, data_dir)
        paths = cls(data_dir=data_dir, config_dir=config_dir)
        paths.ensure_dirs()
        return paths

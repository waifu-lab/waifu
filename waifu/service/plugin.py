import asyncio
import json
from typing import Any, Dict, List, cast

from waifu.plugin import PluginManager, PluginState
from waifu.plugin.loader import PluginLoader, PluginMeta
from waifu.store.models import PluginConfig
from waifu.store.repositories.plugin import PluginRepository


class PluginNotFoundError(KeyError):
    pass


class PluginService:
    def __init__(self, repo: PluginRepository, plugin_manager: PluginManager, loader: PluginLoader) -> None:
        self._repo = repo
        self._pm = plugin_manager
        self._loader = loader

    def _installed(self, name: str) -> PluginConfig:
        row = self._repo.get(name)
        if row is None:
            raise PluginNotFoundError(name)
        return row

    async def _load(self, plugin_name: str, config: dict) -> str:
        self._loader.check_version(plugin_name)
        await asyncio.to_thread(self._loader.ensure_dependencies, plugin_name)
        plugin = self._loader.resolve(plugin_name)
        await self._pm.load(plugin, config)
        return plugin.name

    async def install(self, plugin_name: str, config: dict) -> PluginConfig:
        name = await self._load(plugin_name, config)
        return self._repo.create(name, plugin_name, config)

    async def uninstall(self, name: str) -> None:
        if self._pm.is_loaded(name):
            await self._pm.unload(name)
        else:
            self._installed(name)
        self._repo.delete(name)

    async def enable(self, name: str) -> None:
        if self._pm.is_loaded(name):
            await self._pm.enable(name)
        else:
            row = self._installed(name)
            await self._load(cast(str, row.plugin_name), json.loads(cast(str, row.config_json)))
        self._repo.set_enabled(name, True)

    async def disable(self, name: str) -> None:
        await self._pm.disable(name)
        self._repo.set_enabled(name, False)

    async def update_config(self, name: str, config: dict) -> None:
        row = self._installed(name)
        self._repo.update_config(name, config)
        if self._pm.is_loaded(name):
            await self._pm.unload(name)
        plugin = self._loader.resolve(cast(str, row.plugin_name))
        await self._pm.load(plugin, config)
        if not row.enabled:
            await self._pm.disable(name)

    def list_installed(self) -> List[Dict[str, Any]]:
        loaded = {p["name"]: p for p in self._pm.list()}
        result = []
        for row in self._repo.list_all():
            name = cast(str, row.name)
            plugin_name = cast(str, row.plugin_name)
            plugin = loaded.get(name)
            error = None
            if self._loader.has_directory(plugin_name):
                meta = self._loader.read_meta(plugin_name)
                description = meta.description
                if plugin:
                    state = plugin["state"]
                    version = plugin["version"]
                else:
                    error = self._loader.check_compatibility(meta)
                    state = PluginState.error.value if (row.enabled or error) else PluginState.disabled.value
                    version = meta.version
            else:
                state = "missing"
                version = plugin["version"] if plugin else None
                description = ""
            item: Dict[str, Any] = {
                "name": name,
                "plugin_name": plugin_name,
                "state": state,
                "version": version,
                "description": description,
                "config": json.loads(cast(str, row.config_json)),
                "registered": self._pm.registered(name) if plugin else {},
            }
            if error is not None:
                item["error"] = error
            result.append(item)
        return result

    def list_available(self) -> List[PluginMeta]:
        return self._loader.list_available()

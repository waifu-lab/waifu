from typing import TYPE_CHECKING, Any, Dict, List, Optional

from waifu.store.memory import clear_memory
from waifu_types import BaseMessage, MemoryBackendFactory, MemoryStore

if TYPE_CHECKING:
    from waifu_types.memory import MemoryBackendRegistry


class PluginMemoryStore:
    """Proxy MemoryStore resolving a plugin-registered backend from PluginRegistry."""

    def __init__(
        self,
        name: str,
        options: Dict[str, Any],
        registry: "MemoryBackendRegistry",
    ) -> None:
        self._name = name
        self._options = options
        self._registry = registry
        self._factory: Optional[MemoryBackendFactory] = None
        self._store: Optional[MemoryStore] = None

    @property
    def name(self) -> str:
        return self._name

    def _resolve(self) -> MemoryStore:
        factory = self._registry.get_memory_backend(self._name)
        if factory is None:
            self._factory = None
            self._store = None
            raise LookupError(f"Plugin memory backend '{self._name}' is not registered")
        if factory is not self._factory or self._store is None:
            self._factory = factory
            self._store = factory(dict(self._options))
        return self._store

    async def load(self, key: str) -> List[BaseMessage]:
        return await self._resolve().load(key)

    async def save(self, key: str, messages: List[BaseMessage]) -> None:
        await self._resolve().save(key, messages)

    async def clear(self, key: str) -> None:
        if not await clear_memory(self._resolve(), key):
            raise NotImplementedError(f"Plugin memory backend '{self._name}' does not support clearing memory")


__all__ = ["PluginMemoryStore"]

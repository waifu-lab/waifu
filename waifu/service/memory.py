from typing import Any, Dict

from waifu.hook.memory import ContextualMemoryStore, InMemoryStore, MemoryStore, RelationshipMemoryStore, clear_memory


class MemoryService:
    def __init__(self, store: MemoryStore, backend: str) -> None:
        self._store = store
        self._backend = backend

    def info(self) -> Dict[str, Any]:
        return {
            "backend": self._backend,
            "store": type(self._store).__name__,
            "persistent": not isinstance(self._store, InMemoryStore),
        }

    async def load(self, key: str) -> Dict[str, Any]:
        if isinstance(self._store, ContextualMemoryStore):
            raise NotImplementedError(f"{self._backend} requires a HookContext to query memory by key")
        messages = await self._store.load(key)
        result: Dict[str, Any] = {"messages": [{"role": m.role, "content": m.content} for m in messages]}
        if isinstance(self._store, RelationshipMemoryStore):
            result["relationship"] = await self._store.get_relationship(key)
        return result

    async def clear(self, key: str) -> None:
        if not await clear_memory(self._store, key):
            raise NotImplementedError(f"{self._backend} does not support clearing memory")

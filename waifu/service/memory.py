from typing import Any, Callable, Dict

from waifu.hook.memory import NullMemoryStore
from waifu.store.memory import clear_memory
from waifu_types import FactMemoryStore, MemoryStore, RelationshipMemoryStore


class MemoryService:
    def __init__(self, store: MemoryStore, backend: str, on_forget: Callable[[], None]) -> None:
        self._store = store
        self._backend = backend
        self._on_forget = on_forget

    def info(self) -> Dict[str, Any]:
        return {
            "backend": self._backend,
            "store": type(self._store).__name__,
            "persistent": not isinstance(self._store, NullMemoryStore),
        }

    async def load(self, key: str, *, status: str = "ACTIVE", limit: int = 50) -> Dict[str, Any]:
        if isinstance(self._store, FactMemoryStore):
            return {"facts": await self._store.list_facts(key, status, limit)}
        messages = await self._store.load(key)
        result: Dict[str, Any] = {"messages": [{"role": m.role, "content": m.content} for m in messages]}
        if isinstance(self._store, RelationshipMemoryStore):
            result["relationship"] = await self._store.get_relationship(key)
        return result

    async def list_conflicts(self, key: str) -> Any:
        if not isinstance(self._store, FactMemoryStore):
            raise NotImplementedError(f"{self._backend} does not support fact conflicts")
        return await self._store.list_conflicts(key)

    async def fact_history(self, key: str, fact_id: str) -> Any:
        if not isinstance(self._store, FactMemoryStore):
            raise NotImplementedError(f"{self._backend} does not support fact history")
        return await self._store.fact_history(key, fact_id)

    async def archive_fact(self, key: str, fact_id: str) -> Any:
        if not isinstance(self._store, FactMemoryStore):
            raise NotImplementedError(f"{self._backend} does not support archiving facts")
        result = await self._store.archive_fact(key, fact_id)
        self._on_forget()
        return result

    async def clear(self, key: str) -> None:
        if not await clear_memory(self._store, key):
            raise NotImplementedError(f"{self._backend} does not support clearing memory")
        self._on_forget()

from typing import Any, Callable, Dict, List, Protocol, runtime_checkable

from waifu_types.hook import HookContext
from waifu_types.types import BaseMessage


@runtime_checkable
class MemoryStore(Protocol):
    """外部記憶 store 介面。

    - ``load`` 回傳「附加的記憶脈絡訊息」，會被前置到對話歷史前，不是對話歷史本身。
    - ``save`` 收到的是本輪後的完整 session 歷史，供萃取記憶用。
    """

    async def load(self, key: str) -> List[BaseMessage]: ...
    async def save(self, key: str, messages: List[BaseMessage]) -> None: ...


@runtime_checkable
class ContextualMemoryStore(MemoryStore, Protocol):
    async def load_for_context(self, ctx: HookContext, key: str) -> List[BaseMessage]: ...
    async def save_for_context(self, ctx: HookContext, key: str, messages: List[BaseMessage]) -> None: ...


@runtime_checkable
class RelationshipMemoryStore(MemoryStore, Protocol):
    async def get_relationship(self, key: str) -> str: ...


@runtime_checkable
class FactMemoryStore(MemoryStore, Protocol):
    async def list_facts(self, key: str, status: str = "ACTIVE", limit: int = 50) -> List[Dict[str, Any]]: ...
    async def list_conflicts(self, key: str) -> Any: ...
    async def fact_history(self, key: str, fact_id: str) -> Any: ...
    async def archive_fact(self, key: str, fact_id: str) -> Any: ...
    async def clear(self, key: str) -> None: ...


MemoryBackendFactory = Callable[[Dict[str, Any]], MemoryStore]


class MemoryBackendRegistry(Protocol):
    def get_memory_backend(self, name: str) -> MemoryBackendFactory | None: ...

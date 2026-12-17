import inspect
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

from waifu_types import BaseHook, BaseMessage, ConversationMode, HookContext, SystemPromptLayers

_RELATIONSHIP_KEY = "memory.relationship"


@runtime_checkable
class MemoryStore(Protocol):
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


async def clear_memory(store: MemoryStore, key: str) -> bool:
    clear = getattr(store, "clear", None)
    if clear is None:
        return False
    result = clear(key)
    if inspect.isawaitable(result):
        await result
    return True


class MemoryHook(BaseHook):
    """
    對話歷史持久化 Hook

    pre ：從外部 store 載入歷史，注入 ctx.messages；若 store 支援關係層，於 system prompt 加入關係描述
    post：將本輪新訊息寫回 store

    store 介面見 MemoryStore / ContextualMemoryStore / RelationshipMemoryStore Protocol

    預設使用內建的 InMemoryStore（無持久化，重啟清空）
    傳入 FileMemoryStore / Redis / SQLite store 即可替換
    """

    name = "memory"
    priority = 10

    def __init__(self, store: Optional[MemoryStore] = None, max_history: int = 50) -> None:
        self._store = store or InMemoryStore()
        self._max_history = max_history

    @property
    def store(self) -> MemoryStore:
        return self._store

    async def pre(self, ctx: HookContext) -> HookContext:
        cid = ctx.request.conversation_id
        memory_messages = await self._load_history(ctx, cid)
        if memory_messages:
            if isinstance(self._store, ContextualMemoryStore):
                ctx.messages = [*memory_messages, *ctx.messages]
            else:
                ctx.messages = list(memory_messages)

        if isinstance(self._store, RelationshipMemoryStore):
            await self._inject_relationship(ctx, self._store)

        return ctx

    async def post(self, ctx: HookContext) -> HookContext:
        if ctx.response is None:
            return ctx

        cid = ctx.request.conversation_id
        full_history = list(ctx.session.history)

        if len(full_history) > self._max_history:
            full_history = full_history[-self._max_history :]

        await self._save_history(ctx, cid, full_history)
        return ctx

    async def clear(self, conversation_id: str) -> None:
        await clear_memory(self._store, conversation_id)

    # TODO: not so useful
    def contribute_prompt(self, ctx: HookContext, layers: SystemPromptLayers) -> None:
        relationship = ctx.metadata.get(_RELATIONSHIP_KEY)
        if relationship:
            layers.identity.append(f"## 與當前對話者的關係\n{relationship}")

    async def _inject_relationship(self, ctx: HookContext, store: RelationshipMemoryStore) -> None:
        """從 store 取得關係層，暫存到 ctx.metadata，由 contribute_prompt 放進 system prompt"""
        if ctx.request.mode == ConversationMode.session:
            return

        direct_key = f"{ctx.request.source}:dm:{ctx.request.sender.user_id}"
        relationship = await store.get_relationship(direct_key)
        if relationship:
            ctx.metadata[_RELATIONSHIP_KEY] = relationship

    async def _load_history(self, ctx: HookContext, key: str) -> List[BaseMessage]:
        if isinstance(self._store, ContextualMemoryStore):
            return await self._store.load_for_context(ctx, key)
        return await self._store.load(key)

    async def _save_history(self, ctx: HookContext, key: str, messages: List[BaseMessage]) -> None:
        if isinstance(self._store, ContextualMemoryStore):
            await self._store.save_for_context(ctx, key, messages)
            return
        await self._store.save(key, messages)


class InMemoryStore:
    """簡易 in-memory 歷史 store（預設，重啟清空）"""

    def __init__(self) -> None:
        self._data: Dict[str, List[BaseMessage]] = {}

    async def load(self, key: str) -> List[BaseMessage]:
        return list(self._data.get(key, []))

    async def save(self, key: str, messages: List[BaseMessage]) -> None:
        self._data[key] = list(messages)

    async def clear(self, key: str) -> None:
        self._data.pop(key, None)


__all__ = [
    "ContextualMemoryStore",
    "FactMemoryStore",
    "InMemoryStore",
    "MemoryHook",
    "MemoryStore",
    "RelationshipMemoryStore",
    "clear_memory",
]

import inspect
from typing import List, Optional

from waifu_types import (
    BaseHook,
    BaseMessage,
    ContextualMemoryStore,
    FactMemoryStore,
    HookContext,
    MemoryStore,
    RelationshipMemoryStore,
    SystemMessage,
    SystemPromptLayers,
)

_RELATIONSHIP_KEY = "memory.relationship"
_SYSTEM_KEY = "memory.system"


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
    記憶脈絡 Hook

    pre ：將記憶中的系統提示與關係放進 runtime 層，其餘訊息加在對話歷史前。
    post：將本輪後的完整 session 歷史傳給 store，供萃取記憶用

    store 介面見 MemoryStore / ContextualMemoryStore / RelationshipMemoryStore Protocol

    預設使用內建的 NullMemoryStore（不載入額外記憶、save 不動作）
    """

    name = "memory"
    priority = 10

    def __init__(self, store: Optional[MemoryStore] = None, max_history: int = 50) -> None:
        self._store: MemoryStore = store or NullMemoryStore()
        self._max_history = max_history

    @property
    def store(self) -> MemoryStore:
        return self._store

    async def pre(self, ctx: HookContext) -> HookContext:
        cid = ctx.request.conversation_id
        memory_messages = await self._load_history(ctx, cid)
        if memory_messages:
            ctx.metadata[_SYSTEM_KEY] = [m.content for m in memory_messages if isinstance(m, SystemMessage)]
            ctx.messages[:0] = [m for m in memory_messages if not isinstance(m, SystemMessage)]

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

    def contribute_prompt(self, ctx: HookContext, layers: SystemPromptLayers) -> None:
        layers.runtime.extend(ctx.metadata.get(_SYSTEM_KEY, ()))
        relationship = ctx.metadata.get(_RELATIONSHIP_KEY)
        if relationship:
            layers.runtime.append(f"## 與當前對話者的關係\n{relationship}")

    async def _inject_relationship(self, ctx: HookContext, store: RelationshipMemoryStore) -> None:
        """從 store 取得關係層，暫存到 ctx.metadata，由 contribute_prompt 放進 system prompt"""
        if (user_key := ctx.user_key) is None:
            return

        relationship = await store.get_relationship(user_key)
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


class NullMemoryStore:
    """停用外部記憶時的空實作（load 回傳 []、save 不動作）"""

    async def load(self, key: str) -> List[BaseMessage]:
        del key
        return []

    async def save(self, key: str, messages: List[BaseMessage]) -> None:
        del key, messages


__all__ = [
    "ContextualMemoryStore",
    "FactMemoryStore",
    "MemoryHook",
    "MemoryStore",
    "NullMemoryStore",
    "RelationshipMemoryStore",
    "clear_memory",
]

from typing import TYPE_CHECKING, Callable

from hai.tool import Tool

from waifu.store.history_tree import render_query_summary

if TYPE_CHECKING:
    from waifu.store.history_tree import HistoryTreeStore


def make_memory_tools(
    store: "HistoryTreeStore",
    key: str,
    *,
    character_name: str | None = None,
    user_key: str | None = None,
    autonomous: bool = False,
    on_forget: Callable[[], None] = lambda: None,
) -> list[Tool]:
    """Build per-request HistoryTree memory tools bound to a conversation key.

    - autonomous=True 時記憶工具綁到角色 scope（AI 記自己的事），而非對話 scope。
    - memory_forget 會在對話、user_*、rel_*、char_* 候選 scope 中依序嘗試封存。
    """
    forget_keys = [key]
    if user_key:
        forget_keys.append(f"user_{user_key}")
        if character_name:
            forget_keys.append(f"rel_{character_name}_{user_key}")
    if character_name:
        forget_keys.append(f"char_{character_name}")

    scope_key = f"char_{character_name}" if (autonomous and character_name) else key
    remember_kind = "document" if (autonomous and character_name) else "conversation"

    async def _search(query: str) -> str:
        payload = await store.query(scope_key, query)
        return render_query_summary(payload) or "[no matching memories]"

    async def _forget(fact_id: str) -> str:
        ok = await store.archive_fact_in_scopes(forget_keys, fact_id)
        if not ok:
            return f"[error] fact {fact_id} not found"
        on_forget()
        return f"[ok] archived fact {fact_id}"

    async def _remember(text: str) -> str:
        await store.remember(scope_key, text, kind=remember_kind)
        return "[ok] saved to memory"

    return [
        Tool(
            name="memory_search",
            description="Search long-term memory for this conversation. Returns concise matching facts with fact IDs.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query for relevant memories."},
                },
                "required": ["query"],
            },
            func=_search,
        ),
        Tool(
            name="memory_forget",
            description="Archive (forget) a specific fact from long-term memory by its fact ID.",
            parameters={
                "type": "object",
                "properties": {
                    "fact_id": {"type": "string", "description": "ID of the fact to archive."},
                },
                "required": ["fact_id"],
            },
            func=_forget,
        ),
        Tool(
            name="memory_remember",
            description="Save an explicit statement or fact into this conversation's long-term memory.",
            parameters={
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Explicit statement to remember."},
                },
                "required": ["text"],
            },
            func=_remember,
        ),
    ]

from typing import TYPE_CHECKING

from hai.tool import Tool

from waifu.store.history_tree import render_query_summary

if TYPE_CHECKING:
    from waifu.store.history_tree import HistoryTreeStore


def make_memory_tools(store: "HistoryTreeStore", key: str) -> list[Tool]:
    """Build per-request HistoryTree memory tools bound to a conversation key."""

    async def _search(query: str) -> str:
        payload = await store.query(key, query)
        return render_query_summary(payload) or "[no matching memories]"

    async def _forget(fact_id: str) -> str:
        await store.archive_fact(key, fact_id)
        return f"[ok] archived fact {fact_id}"

    async def _remember(text: str) -> str:
        await store.remember(key, text)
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

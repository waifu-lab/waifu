import inspect
from datetime import datetime, timezone
from pathlib import Path

from waifu_types import BaseMessage, HookContext, MemoryStore, RequestMeta, SystemMessage


async def clear_memory(store: MemoryStore, key: str) -> bool:
    clear = getattr(store, "clear", None)
    if clear is None:
        return False
    result = clear(key)
    if inspect.isawaitable(result):
        await result
    return True


def _sanitize_filename(key: str) -> str:
    return key.replace(":", "_").replace("/", "_").replace("\\", "_")


def _read_facts(text: str) -> str:
    facts = []
    collecting = False
    for line in text.splitlines():
        if line.startswith("## "):
            collecting = line.strip() == "## 記住的事"
        elif collecting and line.strip() != "---":
            facts.append(line)
    return "\n".join(facts).strip()


def _file_key(ctx: HookContext) -> str | None:
    if ctx.character is not None and ctx.character.memory_mode == "story":
        return None
    return ctx.user_key


class FileMemoryStore:
    """每位使用者共用一份記住的事，保留手動編輯的內容。"""

    def __init__(self, memory_dir: Path) -> None:
        self._users_dir = memory_dir / "_users"

    def _resolve_path(self, key: str) -> Path:
        return self._users_dir / f"{_sanitize_filename(key)}.md"

    def changed_at(self, ctx: HookContext) -> datetime | None:
        """這位使用者的記憶檔最後修改時間（UTC）；沒有檔案視為剛被刪除，並立刻補建讓其他對話也看得出來。"""
        user_key = _file_key(ctx)
        if user_key is None:
            return None
        path = self._resolve_path(user_key)
        if not path.exists():
            if not ctx.request.metadata.get(RequestMeta.SYSTEM_TRIGGER):
                self._ensure_file(user_key)
            return datetime.now(timezone.utc).replace(tzinfo=None)
        modified = path.stat().st_mtime
        return datetime.fromtimestamp(modified, timezone.utc).replace(tzinfo=None)

    def _ensure_file(self, key: str) -> None:
        path = self._resolve_path(key)
        if not path.exists():
            self._users_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(f"# Memory: {key}\n\n## 記住的事\n", encoding="utf-8")

    async def load(self, key: str) -> list[BaseMessage]:
        path = self._resolve_path(key)
        if not path.exists():
            return []
        facts = _read_facts(path.read_text(encoding="utf-8"))
        return [SystemMessage(content=f"## 記住的事\n{facts}")] if facts else []

    async def save(self, key: str, messages: list[BaseMessage]) -> None:
        del messages
        self._ensure_file(key)

    async def load_for_context(self, ctx: HookContext, key: str) -> list[BaseMessage]:
        del key
        user_key = _file_key(ctx)
        return await self.load(user_key) if user_key is not None else []

    async def save_for_context(self, ctx: HookContext, key: str, messages: list[BaseMessage]) -> None:
        del key
        if ctx.request.metadata.get(RequestMeta.SYSTEM_TRIGGER):
            return
        if (user_key := _file_key(ctx)) is not None:
            await self.save(user_key, messages)

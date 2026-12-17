import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from waifu_types import BaseMessage

_SECTION_RE = re.compile(r"^## (.+)$", re.MULTILINE)


@dataclass
class MemoryFile:
    """記憶檔案的結構化表示（只包含關係與記住的事）"""

    header: str = ""
    relationship: str = ""
    facts: str = ""


def _sanitize_filename(key: str) -> str:
    """將 conversation_id 轉換為安全的檔案名稱"""
    return key.replace(":", "_").replace("/", "_").replace("\\", "_")


def _split_sections(lines: List[str]) -> Dict[str, str]:
    """依 ## 標題切分 markdown 區塊"""
    sections: Dict[str, str] = {}
    current_section: Optional[str] = None
    current_lines: List[str] = []

    for line in lines:
        match = _SECTION_RE.match(line)
        if match:
            if current_section is not None:
                sections[current_section] = "\n".join(current_lines).strip()
            current_section = match.group(1).strip()
            current_lines = []
        elif current_section is not None:
            if line.strip() != "---":
                current_lines.append(line)

    if current_section is not None:
        sections[current_section] = "\n".join(current_lines).strip()
    return sections


def _parse_memory_file(text: str) -> MemoryFile:
    """將 markdown 文字解析為 MemoryFile 結構（忽略舊檔的近期對話與舊對話摘要區塊）"""
    mem = MemoryFile()

    lines = text.split("\n")
    if lines and lines[0].startswith("# "):
        mem.header = lines[0]

    sections = _split_sections(lines)
    mem.relationship = sections.get("關係", "")
    mem.facts = sections.get("記住的事", "")
    return mem


def _render_memory_file(mem: MemoryFile) -> str:
    """將 MemoryFile 結構序列化為 markdown 文字"""
    parts: List[str] = [
        mem.header or "# Memory",
        "",
        "## 關係",
    ]
    if mem.relationship:
        parts.append(mem.relationship)
    parts.extend(["", "## 記住的事"])
    if mem.facts:
        parts.append(mem.facts)
    parts.append("")
    return "\n".join(parts)


class FileMemoryStore:
    """
    以 markdown 檔保存關係與記住的事（不負責對話歷史）。

    ```
    memory/
        ├── {character_name}/
        │   ├── direct/
        │   │   └── {source}_dm_{user_id}.md
        │   └── groups/
        │       └── {source}_{room_id}.md
        └── _sessions/
            └── ws_{token}.md
    ```
    """

    def __init__(
        self,
        memory_dir: Path,
        character_name: Optional[str] = None,
        share_direct_memories: bool = True,
    ) -> None:
        self._memory_dir = memory_dir
        self._character = character_name
        self._share_direct_memories = share_direct_memories

    async def load(self, key: str) -> List[BaseMessage]:
        del key
        return []

    async def save(self, key: str, messages: List[BaseMessage]) -> None:
        """只在檔案不存在時建立（header + 初始關係），已存在就不寫。"""
        del messages
        path = self._resolve_path(key)
        if path.exists():
            return

        mem = MemoryFile(
            header=f"# Memory: {key}",
            relationship=f"- 親密度: 0\n- 初次見面: {datetime.now().strftime('%Y-%m-%d')}",
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_render_memory_file(mem), encoding="utf-8")

    async def get_relationship(self, key: str) -> str:
        """
        取得指定對話的關係層文字

        用於 GROUP 模式時，傳入使用者的 direct key 以取得個人關係
        """
        path = self._resolve_path(key)
        if not path.exists():
            return ""
        mem = _parse_memory_file(path.read_text(encoding="utf-8"))
        parts: List[str] = []
        if mem.relationship:
            parts.append(mem.relationship)
        if mem.facts:
            parts.append(f"\n記住的事：\n{mem.facts}")
        return "\n".join(parts)

    def _resolve_path(self, key: str) -> Path:
        """
        將 conversation_id 映射到檔案路徑

        SESSION  ws:{token}             → memory/_sessions/ws_{token}.md
        DIRECT   {source}:dm:{user_id}  → memory/{character}/direct/{source}_dm_{user_id}.md
        GROUP    {source}:{room}:{id}   → memory/{character}/groups/{source}_{room}_{id}.md
        """
        safe = _sanitize_filename(key)

        if key.startswith("ws:"):
            return self._memory_dir / "_sessions" / f"{safe}.md"

        if ":dm:" in key and self._share_direct_memories:
            return self._memory_dir / "_shared" / "direct" / f"{safe}.md"

        if self._character:
            if ":dm:" in key:
                return self._memory_dir / self._character / "direct" / f"{safe}.md"
            return self._memory_dir / self._character / "groups" / f"{safe}.md"

        return self._memory_dir / f"{safe}.md"

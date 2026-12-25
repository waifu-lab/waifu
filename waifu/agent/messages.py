from typing import Any

from pydantic import Field

from waifu_types import AssistantMessage, BaseMessage, GenericMessage, SystemMessage, ToolMessage, UserMessage

_BACKGROUND = """<background>
（系統提供的背景資料與指示，不是使用者說的話；若有多份，以最新一份為準。）

{text}
</background>"""


class HistoryUserMessage(UserMessage):
    """content 只有使用者原話；background 是當時附上的背景資料，只在送給模型時合併。"""

    background: str = Field(default="", exclude=True, repr=False)

    def for_model(self) -> UserMessage:
        if not self.background:
            return UserMessage(content=self.content)
        block = {"type": "text", "text": _BACKGROUND.format(text=self.background)}
        return UserMessage(content=[block, *self.content])


def to_waifu_message(m: Any) -> BaseMessage:
    if isinstance(m, HistoryUserMessage):
        return m
    d = m if isinstance(m, dict) else m.model_dump(exclude_none=True)
    role = d.get("role", "")
    if role == "user":
        raw = d.get("content", "")
        parts = raw if isinstance(raw, list) else [{"type": "text", "text": raw}]
        return HistoryUserMessage(content=parts, background=d.get("background") or "")
    if role == "assistant":
        return AssistantMessage(content=d.get("content"), tool_calls=d.get("tool_calls"))
    if role == "tool":
        return ToolMessage(tool_call_id=d.get("tool_call_id", ""), content=d.get("content", ""))
    if role == "system":
        return SystemMessage(content=d.get("content", ""))
    return GenericMessage(**d)

from typing import Any

from waifu_types import AssistantMessage, BaseMessage, GenericMessage, SystemMessage, ToolMessage, UserMessage


def to_waifu_message(m: Any) -> BaseMessage:
    d = m if isinstance(m, dict) else m.model_dump(exclude_none=True)
    role = d.get("role", "")
    if role == "user":
        raw = d.get("content", "")
        parts = raw if isinstance(raw, list) else [{"type": "text", "text": raw}]
        return UserMessage(content=parts)
    if role == "assistant":
        return AssistantMessage(content=d.get("content"), tool_calls=d.get("tool_calls"))
    if role == "tool":
        return ToolMessage(tool_call_id=d.get("tool_call_id", ""), content=d.get("content", ""))
    if role == "system":
        return SystemMessage(content=d.get("content", ""))
    return GenericMessage(**d)

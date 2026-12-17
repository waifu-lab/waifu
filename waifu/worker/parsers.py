import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class ParsedEvent:
    progress: Optional[str] = None
    final_result: Optional[str] = None
    is_error: bool = False


def _summarize_tool_input(tool_input: Any) -> str:
    if not isinstance(tool_input, dict):
        return ""
    for key in ("description", "command", "file_path", "path", "pattern", "query", "url"):
        val = tool_input.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()[:200]
    return ""


def _load_json_object(line: str) -> Optional[Dict[str, Any]]:
    stripped = line.strip()
    if not stripped.startswith("{"):
        return None
    try:
        ev = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    return ev if isinstance(ev, dict) else None


def _parse_claude_assistant_blocks(content: list[Any]) -> List[ParsedEvent]:
    events: List[ParsedEvent] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            text = str(block.get("text", "")).strip()
            if text:
                events.append(ParsedEvent(progress=text))
        elif btype == "tool_use":
            name = str(block.get("name", "tool"))
            summary = _summarize_tool_input(block.get("input"))
            label = f"[{name}] {summary}" if summary else f"[{name}]"
            events.append(ParsedEvent(progress=label))
    return events


def parse_claude_line(line: str) -> List[ParsedEvent]:
    """Parse one JSONL line from ``claude -p --output-format stream-json --verbose``."""
    ev = _load_json_object(line)
    if ev is None:
        return []

    ev_type = ev.get("type")
    if ev_type == "assistant":
        message = ev.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        return _parse_claude_assistant_blocks(content) if isinstance(content, list) else []

    if ev_type == "result":
        result_text = str(ev.get("result", "")).strip()
        return [ParsedEvent(final_result=result_text, is_error=bool(ev.get("is_error")))]

    return []


def _parse_codex_started(item: Dict[str, Any]) -> List[ParsedEvent]:
    item_type = item.get("type")
    if item_type == "command_execution":
        command = str(item.get("command", "")).strip()
        return [ParsedEvent(progress=f"[command] {command[:200]}")] if command else []
    if item_type == "tool_call":
        tool_name = str(item.get("tool", "")).strip()
        if tool_name and tool_name != "exec":
            return [ParsedEvent(progress=f"[tool] {tool_name}")]
    return []


def _parse_codex_completed(item: Dict[str, Any]) -> List[ParsedEvent]:
    item_type = item.get("type")
    if item_type == "agent_message":
        text = str(item.get("text", "")).strip()
        return [ParsedEvent(progress=text, final_result=text)] if text else []
    if item_type == "error" and item.get("severity") != "warning":
        return [ParsedEvent(final_result=str(item.get("message", "")).strip(), is_error=True)]
    return []


def parse_codex_line(line: str) -> List[ParsedEvent]:
    """Parse one JSONL line from ``codex exec --json -C <cwd> -``."""
    ev = _load_json_object(line)
    if ev is None:
        return []

    ev_type = ev.get("type")
    item = ev.get("item")
    if ev_type == "item.started" and isinstance(item, dict):
        return _parse_codex_started(item)
    if ev_type == "item.completed" and isinstance(item, dict):
        return _parse_codex_completed(item)
    if ev_type in ("error", "turn.failed"):
        err_obj = ev.get("error")
        msg = (
            str(err_obj["message"]).strip()
            if isinstance(err_obj, dict) and err_obj.get("message")
            else str(ev.get("message", line.strip())).strip()
        )
        return [ParsedEvent(final_result=msg, is_error=True)]
    return []

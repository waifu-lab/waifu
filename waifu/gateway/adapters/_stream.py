import json
from typing import List

from waifu_types import Event, EventName


def approval_message(event: Event) -> str:
    data = event.data
    args = json.dumps(data["arguments"], ensure_ascii=False, separators=(",", ":"))
    summary = args if len(args) <= 500 else args[:500] + "…"
    return f"工具 {data['tool']} {summary}\n回覆 /approve {data['id']} 或 /deny {data['id']}"


def apply_stream_reset(buffer: List[str], event: Event) -> None:
    """stream_reset 事件：從已累積的 chunk 尾端丟棄中斷那一輪已送出的文字"""
    if event.event != EventName.STREAM_RESET:
        return
    text = "".join(buffer)
    buffer[:] = [text[: max(0, len(text) - int(event.data.get("discard", 0)))]]

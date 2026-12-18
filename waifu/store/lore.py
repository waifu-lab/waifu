from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class LoreState:
    message_count: int = 0
    assistant_count: int = 0
    greeting: int = 0
    # 每個條目記錄最後一則持續啟用、冷卻中的訊息序號（含）。
    effects: dict[str, tuple[int, int]] = field(default_factory=dict)

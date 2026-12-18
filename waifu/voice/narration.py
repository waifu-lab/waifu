from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from waifu.config import NarrationMode


class NarrationFilter:
    """每次回覆各自追蹤尚未閉合的星號與引號。"""

    def __init__(self, mode: "NarrationMode") -> None:
        self._mode = mode
        self._in_action = False
        self._closers = ""

    def spoken(self, text: str) -> str:
        if self._mode == "skip_asterisks":
            # 去掉粗體標記後，單星號左右交替為台詞與旁白。奇數個單星號會切換下一句的起始狀態。
            parts = text.replace("**", "").split("*")
            start = 1 if self._in_action else 0
            text = "".join(parts[start::2])
            if len(parts) % 2 == 0:
                self._in_action = not self._in_action
        else:
            text = text.replace("*", "")
            if self._mode == "quotes_only":
                text = self._quoted(text)
        return text.strip() if any(char.isalnum() for char in text) else ""

    def _quoted(self, text: str) -> str:
        pairs = {'"': '"', "“": "”", "「": "」", "『": "』"}
        result = []
        for char in text:
            if self._closers.endswith(char):
                self._closers = self._closers[:-1]
            elif char in pairs:
                self._closers += pairs[char]
            elif self._closers:
                result.append(char)
        return "".join(result)

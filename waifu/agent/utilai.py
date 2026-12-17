import json
from typing import TYPE_CHECKING, Optional, Sequence

if TYPE_CHECKING:
    from hai.providers.providers import ProviderText

from waifu.logger import logger


class UtilityAI:
    def __init__(self, provider: "ProviderText") -> None:
        self._provider = provider

    async def complete_strict(
        self,
        user_message: str,
        *,
        system: Optional[str] = None,
        max_chars: int = 0,
    ) -> str:
        if max_chars > 0:
            user_message = user_message[:max_chars]
        result = await self._provider.call_once(
            [{"role": "user", "content": user_message}],
            system_prompt=system,
        )
        content = (result.content or "").strip()
        if not content:
            raise RuntimeError("UtilityAI returned empty response")
        return content

    async def complete(
        self,
        user_message: str,
        *,
        system: Optional[str] = None,
        max_chars: int = 0,
    ) -> str:
        if max_chars > 0:
            user_message = user_message[:max_chars]
        messages = [{"role": "user", "content": user_message}]
        try:
            result = await self._provider.call_once(messages, system_prompt=system)
            return (result.content or "").strip()
        except Exception as exc:
            logger.warning("UtilityAI.complete failed: {}", exc)
            return ""

    async def generate_title(self, user_message: str, assistant_reply: str) -> str:
        system = (
            "You are a conversation title generator. "
            "Given the first user message and the assistant's reply, "
            "produce a concise, descriptive title (≤10 words, no surrounding quotes, "
            "no trailing punctuation). "
            "Reply with ONLY the title text and nothing else."
        )
        prompt = f"User: {user_message[:400]}\nAssistant: {assistant_reply[:400]}"
        title = await self.complete(prompt, system=system)
        return title[:80] if title else ""

    async def summarise(self, text: str, *, max_sentences: int = 3) -> str:
        system = (
            f"Summarise the following text in at most {max_sentences} sentences. "
            "Be concise and factual. Reply with ONLY the summary."
        )
        return await self.complete(text, system=system, max_chars=4000)

    async def select_group_messages(self, messages: Sequence[str], *, max_reply: int) -> list[int]:
        if not messages or max_reply <= 0:
            return []
        numbered = "\n".join(f"{i}: {line}" for i, line in enumerate(messages))
        system = (
            "You decide which group chat messages are worth replying to. "
            f"Select at most {max_reply} message indices (0-based). "
            "Reply with ONLY a JSON array of integers (e.g. [0, 2] or [])."
        )
        result = await self._provider.call_once(
            [{"role": "user", "content": numbered}],
            system_prompt=system,
        )
        raw = (result.content or "").strip()
        if raw.startswith("```"):
            lines = raw.splitlines()
            if len(lines) >= 3 and lines[-1].strip() == "```":
                raw = "\n".join(lines[1:-1]).strip()
        indices = json.loads(raw)
        seen: set[int] = set()
        selected: list[int] = []
        for idx in indices:
            if isinstance(idx, int) and not isinstance(idx, bool) and 0 <= idx < len(messages) and idx not in seen:
                seen.add(idx)
                selected.append(idx)
                if len(selected) >= max_reply:
                    break
        return selected

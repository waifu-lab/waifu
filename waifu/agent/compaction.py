from dataclasses import dataclass
from typing import List, Optional, Sequence, cast

from waifu.agent.messages import to_waifu_message
from waifu.agent.utilai import UtilityAI
from waifu.config import ContextConfig
from waifu.store.conversation import ConversationStore, load_parts, parts_to_text
from waifu.store.models import Message
from waifu_types import SessionService

_COMPACT_SYSTEM_PROMPT = """\
你正在為一段持續進行的對話建立結構化摘要，讓後續對話能無縫延續。
請使用對話本身的語言撰寫，精簡但保留關鍵資訊。

請涵蓋以下項目（沒有內容的項目可省略）：
1. 使用者的目的與需求
2. 已做的決定與結論
3. 重要事實與細節（檔名、路徑、數字、名字、設定值等）
4. 進行中與待辦的事項
5. 使用者的情緒與雙方關係狀態（請保留陪伴語境與互動氛圍）

如果提供了「先前摘要」，請將先前摘要與新增對話整合成一份新的單一摘要，去除過時或重複的細節，不要單純堆疊。
只輸出摘要內容本身，不要加額外開場白。"""


class CompactTooFewMessagesError(ValueError):
    """Raised when a conversation does not have enough messages to compact."""


@dataclass(frozen=True)
class CompactResult:
    before_tokens: int
    after_tokens: int
    summarized_messages: int
    summary_text: str


def _msg_text(msg: Message) -> str:
    return parts_to_text(load_parts(cast(str, msg.content)))


def find_cut_index(messages: Sequence[Message], keep: int) -> int:
    """Return index ``cut`` so ``messages[:cut]`` are summarized and ``messages[cut:]`` are kept.

    Never splits an assistant's ``tool_calls`` from its following ``tool`` messages;
    walks backward to include the assistant tool-call message in the kept tail.
    Returns 0 when there are not enough messages to summarize.
    """
    cut = len(messages) - keep
    if cut <= 0:
        return 0
    while cut > 0 and messages[cut].role == "tool":
        cut -= 1
    return cut


class ContextBudget:
    """Estimate current conversation context size in tokens.

    Uses the latest assistant message's recorded ``context_tokens`` (real ``last_input``)
    plus ``chars // 4`` for subsequent messages, falling back to ``chars // 4`` over the
    entire active window when no fresh ``context_tokens`` exists yet.
    """

    @staticmethod
    def estimate_text(text: str) -> int:
        return len(text) // 4

    def estimate_message(self, msg: Message) -> int:
        return self.estimate_text(_msg_text(msg))

    def estimate(
        self,
        messages: Sequence[Message],
        *,
        latest_summary: Optional[Message] = None,
        fresh_from: int = 0,
        pending_text: str = "",
    ) -> int:
        pending_tokens = self.estimate_text(pending_text) if pending_text else 0

        for i in range(len(messages) - 1, fresh_from - 1, -1):
            msg = messages[i]
            if msg.role == "assistant" and msg.context_tokens is not None:
                tail = sum(self.estimate_message(m) for m in messages[i + 1 :])
                return cast(int, msg.context_tokens) + tail + pending_tokens

        total = self.estimate_message(latest_summary) if latest_summary is not None else 0
        total += sum(self.estimate_message(m) for m in messages)
        return total + pending_tokens

    def exceeds(
        self,
        messages: Sequence[Message],
        config: ContextConfig,
        *,
        latest_summary: Optional[Message] = None,
        fresh_from: int = 0,
        pending_text: str = "",
    ) -> bool:
        if config.context_token_budget is not None:
            threshold = int(config.context_token_budget * config.compact_threshold)
            tokens = self.estimate(
                messages,
                latest_summary=latest_summary,
                fresh_from=fresh_from,
                pending_text=pending_text,
            )
            return tokens > threshold
        count = len(messages) + (1 if pending_text else 0)
        return count > config.max_history_messages


def _format_transcript(messages: Sequence[Message]) -> str:
    lines: List[str] = []
    for m in messages:
        role = cast(str, m.role)
        body = parts_to_text(load_parts(cast(str, m.content))).strip()
        if body:
            lines.append(f"[{role}] {body}")
    return "\n\n".join(lines)


class ContextCompactor:
    def __init__(
        self,
        store: ConversationStore,
        utility_ai: UtilityAI,
        config: ContextConfig,
        budget: ContextBudget,
        session_manager: Optional[SessionService] = None,
    ) -> None:
        self._store = store
        self._utility_ai = utility_ai
        self._config = config
        self._budget = budget
        self._session_manager = session_manager

    def estimate_tokens(self, conversation_id: str) -> int:
        latest_summary, active_msgs, fresh_from = self._store.get_active_window(conversation_id)
        return self._budget.estimate(active_msgs, latest_summary=latest_summary, fresh_from=fresh_from)

    def should_compact(self, conversation_id: str, *, pending_text: str = "") -> bool:
        if self._config.history_strategy != "summary":
            return False
        latest_summary, active_msgs, fresh_from = self._store.get_active_window(conversation_id)
        if find_cut_index(active_msgs, self._config.compact_keep_messages) <= 0:
            return False
        return self._budget.exceeds(
            active_msgs,
            self._config,
            latest_summary=latest_summary,
            fresh_from=fresh_from,
            pending_text=pending_text,
        )

    async def maybe_compact(self, conversation_id: str, *, pending_text: str = "") -> Optional[CompactResult]:
        if not self.should_compact(conversation_id, pending_text=pending_text):
            return None
        return await self.compact(conversation_id)

    async def compact(self, conversation_id: str, *, keep: Optional[int] = None) -> CompactResult:
        latest_summary, active_msgs, fresh_from = self._store.get_active_window(conversation_id)
        keep_count = self._config.compact_keep_messages if keep is None else keep
        cut = find_cut_index(active_msgs, keep_count)
        if cut <= 0:
            raise CompactTooFewMessagesError(
                f"Not enough messages to compact (keep={keep_count}, active={len(active_msgs)})"
            )

        before_tokens = self._budget.estimate(active_msgs, latest_summary=latest_summary, fresh_from=fresh_from)
        to_summarize = active_msgs[:cut]
        kept = active_msgs[cut:]

        sections: List[str] = []
        if latest_summary is not None:
            prev_text = parts_to_text(load_parts(cast(str, latest_summary.content))).strip()
            if prev_text:
                sections.append(f"## 先前摘要\n{prev_text}")
        sections.append(f"## 新增對話\n{_format_transcript(to_summarize)}")

        summary_text = await self._utility_ai.complete_strict(
            "\n\n".join(sections),
            system=_COMPACT_SYSTEM_PROMPT,
        )
        summary_row = self._store.add_summary(
            conversation_id,
            summary_text,
            summarized_until_id=cast(str, to_summarize[-1].id),
        )
        after_tokens = self._budget.estimate(kept, latest_summary=summary_row, fresh_from=len(kept))

        if self._session_manager is not None:
            session = self._session_manager.get(conversation_id)
            if session is not None:
                session.history[:] = [
                    to_waifu_message(m) for m in self._store.get_llm_messages(conversation_id, limit=0)
                ]
                session.touch()

        return CompactResult(
            before_tokens=before_tokens,
            after_tokens=after_tokens,
            summarized_messages=len(to_summarize),
            summary_text=summary_text,
        )

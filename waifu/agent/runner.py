import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, List, Optional, Sequence

from hai.providers.anthropic import AnthropicText
from hai.providers.google import GoogleText
from hai.providers.ollama import OllamaText
from hai.providers.openai import OpenAICompatibleText
from shuvi.agent import Agent
from shuvi.context import ContextManager
from shuvi.types import AGENT_OUTCOME, AgentCallbacks, AgentConfig, AgentResult, AppMessage

from waifu_types import AssistantMessage, Event, EventName, HookContext, StreamObserver, StreamTransform

if TYPE_CHECKING:
    from hai.providers.providers import ProviderText
    from hai.tool import Tool

from waifu.logger import logger

_MERGE_CONSECUTIVE_ASSISTANT_PROVIDERS = (
    AnthropicText,
    GoogleText,
    OllamaText,
    OpenAICompatibleText,
)


def needs_assistant_merge(provider: "ProviderText") -> bool:
    """檢查 hai 供應商是否需要在送出前合併連續 assistant 訊息（OpenAI 原生接受，其餘合併）。"""
    return isinstance(provider, _MERGE_CONSECUTIVE_ASSISTANT_PROVIDERS)


def _join_content(first: Optional[str], second: Optional[str]) -> Optional[str]:
    parts = [p for p in (first, second) if p]
    return "\n\n".join(parts) if parts else None


def merge_consecutive_assistant_messages(messages: Sequence[AppMessage]) -> List[AppMessage]:
    """合併連續的 assistant 訊息，避免不接受相鄰 assistant 的供應商（如 Anthropic / Gemini / Ollama）報錯。"""
    merged: List[AppMessage] = []
    for msg in messages:
        if (
            merged
            and msg.role == "assistant"
            and merged[-1].role == "assistant"
            and not getattr(merged[-1], "tool_calls", None)
        ):
            prev = merged[-1]
            merged[-1] = AssistantMessage(
                content=_join_content(prev.content, msg.content),
                tool_calls=getattr(msg, "tool_calls", None),
            )
            continue
        merged.append(msg)
    return merged


class _MergedContextManager:
    """包裝 ContextManager：送給模型前合併連續 assistant，底層原始歷史不變。"""

    def __init__(self, inner: ContextManager) -> None:
        self._inner = inner

    @property
    def history(self) -> List[AppMessage]:
        return self._inner.history

    def append(self, message: AppMessage) -> None:
        self._inner.append(message)

    def extend(self, messages: List[AppMessage]) -> None:
        self._inner.extend(messages)

    def clear(self) -> None:
        self._inner.clear()

    async def prepare(self) -> List[AppMessage]:
        return merge_consecutive_assistant_messages(await self._inner.prepare())


class AgentExecutionError(RuntimeError):
    """AgentRunner 執行失敗，附帶本輪是否已呼叫工具與尚未重置的已串流字數。"""

    def __init__(self, message: str, *, tool_called: bool = False, streamed_chars: int = 0) -> None:
        super().__init__(message)
        self.tool_called = tool_called
        self.streamed_chars = streamed_chars


@dataclass
class _RunState:
    tool_called: bool = False
    streamed_chars: int = 0


class _SpokenTracker:
    """追蹤本輪實際已串流送出的乾淨文字，供中斷時保留已說出口的內容。"""

    def __init__(self) -> None:
        self._completed: List[str] = []
        self._current: List[str] = []

    def add(self, text: str) -> None:
        self._current.append(text)

    def reset_turn(self) -> None:
        self._current.clear()

    def end_turn(self) -> None:
        if self._current:
            self._completed.append("".join(self._current))
            self._current.clear()

    def text(self) -> str:
        turns = [*self._completed]
        if self._current:
            turns.append("".join(self._current))
        return "\n".join(t for t in turns if t).strip()


class AgentRunner:
    def __init__(self, provider: "ProviderText") -> None:
        self.provider = provider

    async def run(
        self,
        ctx: HookContext,
        system_prompt: str,
        tools: List["Tool"],
        context_manager: ContextManager,
        stream: StreamTransform,
        observer: StreamObserver,
    ) -> AgentResult:
        request = ctx.request
        cid = request.conversation_id
        spoken = _SpokenTracker()
        state = _RunState()
        captured_exc: Optional[BaseException] = None

        def _on_error(e: Exception) -> None:
            nonlocal captured_exc
            captured_exc = e

        agent = Agent(
            AgentConfig(
                provider=self.provider,
                system_prompt=system_prompt,
                tools=tools,
                callbacks=self._build_callbacks(request, stream, observer, spoken, state, _on_error),
                session_id=cid,
                context_manager=(
                    _MergedContextManager(context_manager) if needs_assistant_merge(self.provider) else context_manager
                ),
            )
        )

        try:
            result = await agent.run()
        except asyncio.CancelledError:
            if partial := spoken.text():
                ctx.response = partial
            raise

        if result.outcome == AGENT_OUTCOME.error:
            raise AgentExecutionError(
                f"Agent failed for conversation {cid}",
                tool_called=state.tool_called,
                streamed_chars=state.streamed_chars,
            ) from captured_exc

        remaining = stream.flush()
        if remaining:
            await request.reply_chunk(remaining)
        return result

    @staticmethod
    def _build_callbacks(
        request: Any,
        stream: StreamTransform,
        observer: StreamObserver,
        spoken: _SpokenTracker,
        state: _RunState,
        on_error: Any,
    ) -> AgentCallbacks:
        turn_sent = 0

        async def _on_chunk(chunk: str) -> None:
            nonlocal turn_sent
            observer.feed(chunk)
            clean = stream.feed(chunk)
            if clean:
                turn_sent += len(clean)
                state.streamed_chars += len(clean)
                await request.reply_chunk(clean)
                spoken.add(clean)

        async def _on_stream_reset(partial: str) -> None:
            nonlocal turn_sent
            stream.flush()
            observer.reset()
            discard, turn_sent = turn_sent, 0
            state.streamed_chars -= discard
            spoken.reset_turn()
            logger.warning("Stream interrupted after {} chars, re-running the turn", len(partial))
            await request.reply_event(Event(event=EventName.STREAM_RESET, data={"discard": discard}))

        def _on_turn_end(_state: Any) -> None:
            nonlocal turn_sent
            turn_sent = 0
            spoken.end_turn()
            observer.end_turn()

        async def _on_tool_error(tool_name: str, exc: Exception) -> None:
            logger.warning("Tool '{}' raised an error: {}", tool_name, exc)
            await request.reply_event(Event(event=EventName.TOOL_ERROR, data={"name": tool_name, "error": str(exc)}))

        async def _on_tool_call(tool_name: str, arguments: str) -> None:
            state.tool_called = True
            await request.reply_event(
                Event(event=EventName.TOOL_CALL, data={"name": tool_name, "arguments": arguments})
            )

        async def _on_tool_result(tool_name: str, result: str) -> None:
            await request.reply_event(Event(event=EventName.TOOL_RESULT, data={"name": tool_name, "result": result}))

        return AgentCallbacks(
            on_chunk=_on_chunk,
            on_stream_reset=_on_stream_reset,
            state_update=_on_turn_end,
            error=on_error,
            on_tool_error=_on_tool_error,
            tool_call=_on_tool_call,
            tool_result=_on_tool_result,
        )

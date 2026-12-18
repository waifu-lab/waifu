from pathlib import Path
from typing import List

import pytest
from hai.providers.providers import ProviderText, TurnResult

from waifu.agent.compaction import ContextBudget, ContextCompactor
from waifu.agent.utilai import UtilityAI
from waifu.config import ContextConfig
from waifu.gateway.session import Session
from waifu.hook.memory import MemoryHook
from waifu.store import Database, FileMemoryStore
from waifu.store.conversation import ConversationStore
from waifu.store.models import MessageKind
from waifu_types import (
    AssistantMessage,
    BaseMessage,
    ConversationMode,
    HookContext,
    IncomingRequest,
    Sender,
    SystemMessage,
    SystemPromptLayers,
    UserMessage,
)

pytestmark = pytest.mark.unit


class _StaticMemoryStore:
    def __init__(self, memory_messages: List[BaseMessage], relationship: str = "") -> None:
        self._memory_messages = list(memory_messages)
        self._relationship = relationship

    async def load(self, key: str) -> List[BaseMessage]:
        del key
        return list(self._memory_messages)

    async def save(self, key: str, messages: List[BaseMessage]) -> None:
        del key, messages

    async def get_relationship(self, key: str) -> str:
        del key
        return self._relationship


def _make_ctx(
    mode: ConversationMode = ConversationMode.direct, messages: List[BaseMessage] | None = None
) -> HookContext:
    req = IncomingRequest(
        conversation_id="discord:dm:42",
        mode=mode,
        sender=Sender(user_id="42", display_name="Alice"),
        source="discord",
        content="hi",
        reply_fn=lambda *_a, **_kw: None,
    )
    return HookContext(
        request=req,
        session=Session(conversation_id=req.conversation_id),
        messages=list(messages or []),
        user_key="discord:42",
    )


async def test_memory_hook_prepends_without_replacing_existing_history():
    existing: List[BaseMessage] = [
        UserMessage(content=[{"type": "text", "text": "turn 1"}]),
        AssistantMessage(content="reply 1"),
    ]
    memory_msg = SystemMessage(content="[memory] Alice likes green tea.")
    previous = AssistantMessage(content="prior context")
    hook = MemoryHook(store=_StaticMemoryStore([memory_msg, previous]))
    ctx = _make_ctx(messages=existing)

    await hook.pre(ctx)

    assert ctx.messages == [previous, *existing]
    layers = SystemPromptLayers()
    hook.contribute_prompt(ctx, layers)
    assert layers.runtime == [memory_msg.content]


async def test_memory_hook_puts_relationship_in_runtime_layer():
    hook = MemoryHook(store=_StaticMemoryStore([], relationship="- 親密度: 80"))
    ctx = _make_ctx(mode=ConversationMode.direct)

    await hook.pre(ctx)
    layers = SystemPromptLayers()
    hook.contribute_prompt(ctx, layers)

    assert layers.identity == []
    assert layers.runtime == ["## 與當前對話者的關係\n- 親密度: 80"]


async def test_file_memory_store_load_save_and_legacy_file(tmp_dir: Path):
    store = FileMemoryStore(memory_dir=tmp_dir)
    key = "discord:100"

    assert await store.load(key) == []
    await store.save(key, [AssistantMessage(content="should not be stored")])
    assert await store.load(key) == []

    path = store._resolve_path(key)
    assert path.is_file()
    assert "親密度" not in path.read_text(encoding="utf-8")

    # Existing file must NOT be overwritten by save()
    legacy_content = (
        "# Memory: discord:dm:100\n\n"
        "## 關係\n"
        "- 親密度: 95\n"
        "- 關係: 好朋友\n\n"
        "## 記住的事\n"
        "- 喜歡抹茶\n\n"
        "---\n\n"
        "## 近期對話（最近 20 則）\n\n"
        "**user** · 2026-01-01 00:00:00\n"
        '[{"type": "text", "text": "old message"}]\n\n'
        "## 舊對話摘要\n\n"
        "[user] very old summary\n"
    )
    path.write_text(legacy_content, encoding="utf-8")

    await store.save(key, [AssistantMessage(content="new turn")])
    assert path.read_text(encoding="utf-8") == legacy_content
    assert not hasattr(store, "clear")

    facts, = await store.load(key)
    assert "親密度" not in facts.content
    assert "喜歡抹茶" in facts.content
    assert "old message" not in facts.content
    assert "very old summary" not in facts.content


class _FakeUtilProvider(ProviderText):
    def __init__(self, reply: str) -> None:
        super().__init__(name="fake-util", api_key="k", base_url="http://fake", model="fake", temperature=0.0)
        self._reply = reply
        self.prompts: list[str] = []

    async def call_once(self, messages, tools=None, system_prompt=None, on_chunk=None) -> TurnResult:  # noqa: ARG002
        self.prompts.append(messages[0]["content"])
        return TurnResult(
            content=self._reply,
            tool_calls=[],
            finish_reason="stop",
            usage={"input": 5, "output": 5, "total": 10},
        )


async def test_get_llm_messages_skips_empty_summary_and_compaction_works(tmp_dir: Path):
    db = Database(tmp_dir / "test.db")
    db.init()
    try:
        store = ConversationStore()
        cid = "conv:reset"
        store.create_with_id(cid, "Reset Test")
        m1 = store.add_llm_message(cid, {"role": "user", "content": "old question"})
        m2 = store.add_llm_message(cid, {"role": "assistant", "content": "old answer"})
        assert m1.id != m2.id

        reset_row = store.reset_context(cid)
        assert reset_row is not None
        assert reset_row.kind == MessageKind.SUMMARY
        assert reset_row.summarized_until_id == str(m2.id)
        assert store.get_llm_messages(cid, limit=0) == []

        # New turns after reset omit "[先前對話摘要]"
        store.add_llm_message(cid, {"role": "user", "content": "fresh 1"})
        store.add_llm_message(cid, {"role": "assistant", "content": "reply 1"})
        store.add_llm_message(cid, {"role": "user", "content": "fresh 2"})
        store.add_llm_message(cid, {"role": "assistant", "content": "reply 2"})

        llm_msgs = store.get_llm_messages(cid, limit=0)
        assert len(llm_msgs) == 4
        assert all("[先前對話摘要]" not in str(m.get("content", "")) for m in llm_msgs)

        # Rolling compaction after an empty reset summary works without empty "## 先前摘要"
        util_provider = _FakeUtilProvider("Compacted new turns.")
        compactor = ContextCompactor(
            store,
            UtilityAI(util_provider),
            ContextConfig(compact_keep_messages=2),
            ContextBudget(),
        )
        result = await compactor.compact(cid)
        assert result.summarized_messages == 2
        assert "## 先前摘要" not in util_provider.prompts[0]
        assert "fresh 1" in util_provider.prompts[0]
        assert "old question" not in util_provider.prompts[0]
    finally:
        db.close()


def test_context_config_default_history_strategy():
    assert ContextConfig().history_strategy == "summary"

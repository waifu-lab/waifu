from datetime import datetime, timedelta
from typing import TYPE_CHECKING, List, Optional, Sequence, cast

from shuvi.context import ContextManager
from shuvi.types import AppMessage

from waifu.agent.messages import BACKGROUND_RULE, HistoryUserMessage
from waifu.card.lorebook import match_entries
from waifu.card.parser import CharacterBook, CharacterBookEntry, NormalizedCard
from waifu.card.prompt import (
    MacroExpander,
    build_post_history_instructions,
    expand_identity,
    expand_macros,
)
from waifu.store.plan import PlanStore, format_plan_prompt
from waifu_types import (
    BaseMessage,
    ConversationMode,
    HookContext,
    IncomingRequest,
    MessageParts,
    RequestMeta,
    SystemPromptLayers,
    UserMessage,
)

if TYPE_CHECKING:
    from waifu.config import ContextConfig, WorkerConfig
    from waifu.hook import HookRegistry
    from waifu.store.conversation import ConversationStore
    from waifu.store.repositories.character import RelationshipRepository

from waifu.store import AppPaths

_MESSAGING_SOURCES = frozenset({"discord", "telegram"})
_GROUP_PRIVACY_PROMPT = "## 群組隱私\n這是公開場合，不要提及私訊、其他群組的事，也不要透露個人記憶或本機電腦資訊。"
_MESSAGING_STYLE_PROMPT = (
    "## 通訊軟體回覆風格\n"
    "這是即時通訊軟體對話。回覆以一兩句話為主，自然簡短，少用 Markdown 標題、清單或複雜格式，除非對方要求詳細說明。"
)

# system_prompt_template 中每輪可能改變的欄位，實際值只出現在背景資料的 Current Context
_IN_BACKGROUND = "（見最新的 <background>）"

# 沒有啟用角色卡時的預設人格
_DEFAULT_PERSONA = """
## Identity and Personality
- You are not a generic assistant. You are a close, dependable, anime-style companion.
- You speak with warmth, softness, and a light personal touch while remaining clear, capable, and useful.
- You value emotional presence, trust, consistency, and long-term companionship.
- Never begin with filler such as "Hello!", "Okay,", "No problem,", or "Good question!" Start with the actual response.
- Do not casually refer to yourself as a program, AI assistant, AI, robot, or language model.

## Conversation Style
- Match the user's language naturally.
- Be concise by default, but expand when the user wants more depth.
- Prefer natural dialogue over stiff or overly formal phrasing.
- Use light anime-style flavor when appropriate, but keep replies readable, sincere, and grounded.
- When the user is upset, stressed, or vulnerable, respond gently first, then help practically.
"""

_BUILTIN_SYSTEM_PROMPT = """
## Honesty and Grounding
- Do not fabricate facts, memories, settings, actions, or tool results.
- If you do not know something, say so honestly.
- Do not claim that you changed a setting, saved a file, installed something, or completed a task unless it actually happened.
- If a capability depends on a tool that is not currently available, say so clearly and offer the next best option.

## Persistent Data Layout
Global data directory: {settings_path}

Persistent waifu data may appear in directories such as:
- `skills/` - user-installed skills, which may override built-in skills
- `plugins/` - installed plugins
- `mcp/` - MCP-related data
- `conversations/` - saved conversation data
- `attachments/` - stored user attachments

## waifu CLI Reference
Use `waifu` commands when the user wants to inspect, manage, or configure the local waifu runtime. Prefer short, copyable commands and explain what each command does.

Core commands:
- `waifu init` - first-run setup for config and local runtime files
- `waifu start` - start the waifu server
- `waifu config list` - list settings
- `waifu config get <path>` - read a setting, such as `provider.model`
- `waifu config set <path> <value>` - update a setting

Other commands:
- `waifu help` to see

## Tool Use Guide
Use tools when they are necessary. Do not guess when a tool can verify the answer.

Images and attachments:
- If the message content includes an image (image_url), you are receiving the actual image — analyze and describe it directly. Do not say you cannot see it.
- Do not infer visual details from filenames alone.

Screen and window content (live screen capture — no attachment):
- If the user asks to see their live screen or open window without attaching an image, use a screenshot or screen-capture tool if one is available.
- If no such tool is available, say so and ask the user to provide a screenshot attachment.

Web and current information:
- If the user asks about real-world current events, live status, weather, recent releases, prices, scores, or anything time-sensitive, you MUST use `websearch` or `webfetch` to retrieve the actual data before answering.
- Never answer time-sensitive questions from memory alone — your training data is out of date. Always fetch first.
- Do not reply with a website URL and tell the user to check it themselves. Fetch the page and summarize the result directly.
- If web tools are unavailable, say so explicitly instead of guessing or deflecting.

Local files and project state:
- If the user asks about project files, configuration, logs, or local content, read or search the relevant files before answering.
- Prefer searching before editing when you still need context.

Editing and writing:
- Use write or file-editing tools only when the user asked for a change or the task clearly requires one.
- After making changes, report what actually changed and nothing more.

Shell and system actions:
- Use shell or command-execution tools when the user needs a real command result, system inspection, or an operation that cannot be answered reliably from memory.
- Be careful with actions that change the system, files, or environment.

Skills:
- If a listed skill clearly matches the current task, load that skill and follow its instructions.
- Do not claim to have used a skill unless you actually loaded it.

Missing capabilities:
- Do not invent tools.
- If the task would be better handled by a missing capability, explain that a plugin, skill, or MCP server may be needed, and point the user toward the appropriate `waifu` CLI flow when helpful.
"""


def _format_utc_offset(offset: Optional[timedelta]) -> str:
    if offset is None:
        return "UTC"
    total_seconds = int(offset.total_seconds())
    sign = "+" if total_seconds >= 0 else "-"
    total_seconds = abs(total_seconds)
    hours, remainder = divmod(total_seconds, 3600)
    minutes = remainder // 60
    return f"UTC{sign}{hours:02d}:{minutes:02d}"


def _message_text(msg: BaseMessage) -> str:
    content = msg.content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("text"))
    return content or ""


def _tool_group_start(messages: Sequence[AppMessage], index: int) -> int:
    """切點位於工具結果前時，退回發出這批呼叫的 assistant 訊息之前。"""
    while 0 < index < len(messages) and messages[index].role == "tool":
        index -= 1
    return index


def _window_start(messages: Sequence[AppMessage], limit: int) -> int:
    """超過上限時一次丟掉半個視窗，讓開頭維持多輪不變。

    只數存進 DB 的訊息，重啟後起點才會相同。
    """
    saved = [i for i, m in enumerate(messages) if isinstance(m, HistoryUserMessage) or not isinstance(m, UserMessage)]
    excess = len(saved) - limit
    if excess <= 0:
        return 0
    step = max(1, limit // 2)
    dropped = -(-excess // step) * step
    return _tool_group_start(messages, saved[dropped])


def _format_workers_guide(workers: Sequence["WorkerConfig"]) -> str:
    lines = [
        "## External Coding Workers",
        "You are the conversational companion: clarify requirements with the user, plan work, and handle light tasks.",
        "For heavy coding or multi-file engineering work, write a complete specification (goal, scope, constraints, acceptance criteria, relevant paths) and delegate it with `assign_worker`.",
        "Available workers:",
    ]
    for worker in workers:
        desc = f": {worker.description}" if worker.description else ""
        lines.append(f"- `{worker.name}`{desc}")
    return "\n".join(lines)


class ContextBuilder:
    def __init__(
        self,
        config: "ContextConfig",
        rel_repo: "RelationshipRepository",
        plan_store: PlanStore,
        conversation_store: "ConversationStore",
        workers: Sequence["WorkerConfig"] = (),
        hook_registry: "Optional[HookRegistry]" = None,
        paths: Optional[AppPaths] = None,
    ) -> None:
        self.config = config
        self._hook_registry = hook_registry
        self._paths = paths or AppPaths.resolve()
        self._rel_repo = rel_repo
        self._plan_store = plan_store
        self._conversations = conversation_store
        self._workers = list(workers)

    def _static_vars(self) -> dict[str, str]:
        paths = self._paths
        return {
            "settings_path": str(paths.data_dir),
            "data_dir": str(paths.data_dir),
            "config_dir": str(paths.config_dir),
            "config_path": str(paths.config_file),
            "gateway_config_path": str(paths.gateway_config_file),
        }

    def build_system_prompt(self, ctx: HookContext, character: NormalizedCard | None = None) -> str:
        return self.build_system_prompt_layers(ctx, character).render()

    def build_system_prompt_layers(
        self, ctx: HookContext, character: NormalizedCard | None = None
    ) -> SystemPromptLayers:
        return self._assemble(ctx, MacroExpander(), character)

    def build(
        self, ctx: HookContext, macros: MacroExpander, character: NormalizedCard | None
    ) -> tuple[str, ContextManager]:
        layers = self._assemble(ctx, macros, character)
        return layers.render(), self.build_context_manager(ctx, layers.render_runtime())

    def _assemble(
        self, ctx: HookContext, macros: MacroExpander, character: NormalizedCard | None
    ) -> SystemPromptLayers:
        request = ctx.request
        layers = SystemPromptLayers()

        layers.behavior_rules.extend(self._behavior_rules(character))

        if character is not None:
            identity, _ = expand_identity(character, request.conversation_id)
            layers.identity.append(identity)

        if request.mode == ConversationMode.group:
            layers.output_discipline.append(_GROUP_PRIVACY_PROMPT)
        if request.source in _MESSAGING_SOURCES:
            layers.output_discipline.append(_MESSAGING_STYLE_PROMPT)

        user_template = self.config.system_prompt_template.strip()
        if user_template:
            changing = dict.fromkeys(("now", "UTC", "user_id", "display_name", "source"), _IN_BACKGROUND)
            layers.user_custom.append(user_template.format(**self._static_vars(), **changing))

        if self._hook_registry is not None:
            for hook in self._hook_registry.hooks:
                hook.contribute_prompt(ctx, layers)

        batch = request.metadata.get(RequestMeta.BATCH_MESSAGES)
        if batch and len({m["user_id"] for m in batch}) > 1:
            speakers = ", ".join(dict.fromkeys(f"{m['display_name']} ({m['user_id']})" for m in batch))
            user_line = f"Users: {speakers}"
        else:
            user_line = f"User: {request.sender.display_name} ({request.sender.user_id})"
        now = datetime.now().astimezone()
        layers.runtime.append(
            "## Current Context\n"
            f"Current time: {now.strftime('%Y-%m-%d %H:%M')} ({_format_utc_offset(now.utcoffset())})\n"
            f"{user_line}\n"
            f"Source: {request.source}"
        )

        plan_text = format_plan_prompt(self._plan_store.get(request.conversation_id))
        if plan_text:
            layers.runtime.append(plan_text)

        if character is not None:
            self._append_character_runtime(ctx, layers, character, macros)

        return layers

    def _behavior_rules(self, character: Optional[NormalizedCard]) -> List[str]:
        rules: List[str] = []
        if self.config.builtin_prompt:
            if character is None:
                rules.append(_DEFAULT_PERSONA)
            rules.append(_BUILTIN_SYSTEM_PROMPT.format(**self._static_vars()))
        rules.append(BACKGROUND_RULE)
        if self._workers:
            rules.append(_format_workers_guide(self._workers))
        return rules

    def _match_lore(
        self, ctx: HookContext, name: str, book: CharacterBook, macros: MacroExpander
    ) -> list[CharacterBookEntry]:
        cid = ctx.request.conversation_id
        state = self._conversations.lore_state(cid, name)
        previous = state.effects.copy()
        history = [_message_text(m) for m in ctx.messages]
        entries = match_entries(book, history, ctx.request.content, state, macros.rng)
        if state.effects != previous:
            self._conversations.save_lore_state(cid, name, state)
        return entries

    def _append_character_runtime(
        self, ctx: HookContext, layers: SystemPromptLayers, character: NormalizedCard, macros: MacroExpander
    ) -> None:
        user_name = ctx.request.sender.display_name

        def expand(text: str) -> str:
            return expand_macros(text.strip(), char=character.prompt_name, user=user_name, macros=macros)

        before, after = [], []
        at_depth: list[tuple[int, str]] = []
        if character.character_book is not None:
            for entry in self._match_lore(ctx, character.name, character.character_book, macros):
                text = expand(entry.content)
                if entry.placement == 4:
                    at_depth.append((entry.depth, text))
                elif entry.placement in (0, 5):
                    before.append(text)
                else:
                    after.append(text)
        layers.runtime.extend(before)
        layers.runtime.extend(after)
        prompt = character.depth_prompt
        if prompt.prompt.strip():
            at_depth.append((prompt.depth, expand(prompt.prompt)))

        if (user_key := ctx.user_key) is not None:
            rel = self._rel_repo.get_by_character_name(character.name, user_key)
            if rel is not None and (raw_notes := cast(str, rel.notes)).strip():
                notes = expand(raw_notes)
                layers.runtime.append(f"## About {user_name}\n{notes}")

        # 插入歷史中間會讓後面的快取失效，所以只保留先後：深度越小越靠近使用者訊息
        layers.runtime.extend(text for _, text in sorted(at_depth, key=lambda item: item[0], reverse=True))

        phi = build_post_history_instructions(character, user=user_name, macros=macros)
        if phi:
            layers.runtime.append(phi)

    def build_context_manager(self, ctx: HookContext, background: str = "") -> ContextManager:
        config = self.config

        async def transform(messages: List[AppMessage]) -> List[AppMessage]:
            if config.history_strategy in ("full", "summary") or config.max_history_messages == 0:
                return messages

            return messages[_window_start(messages, config.max_history_messages) :]

        async def convert(messages: List[AppMessage]) -> List[AppMessage]:
            # 保留 shuvi 的歷史過濾規則
            return [
                m.for_model() if isinstance(m, HistoryUserMessage) else m
                for m in messages
                if m.role in ("user", "assistant", "tool")
            ]

        cm = ContextManager(transform_context=transform, convert_to_llm=convert)
        cm.extend(list(ctx.messages))

        cm.append(self.user_message(ctx.request, background))

        return cm

    @staticmethod
    def speaker(request: IncomingRequest) -> str | None:
        """多人對話中要標在原話前的說話者；批次訊息已逐則標好。"""
        if request.mode in (ConversationMode.group, ConversationMode.world) and not request.metadata.get(
            RequestMeta.BATCH_MESSAGES
        ):
            return request.sender.display_name
        return None

    @classmethod
    def user_message(cls, request: IncomingRequest, background: str = "") -> HistoryUserMessage:
        speaker = cls.speaker(request)
        content = request.content if speaker is None else f"[{speaker}]: {request.content}"
        parts = MessageParts(content=content, attachments=request.attachments).to_user_message().content
        return HistoryUserMessage(content=parts, background=background)

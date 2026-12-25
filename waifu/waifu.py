import asyncio
import inspect
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from random import Random
from typing import TYPE_CHECKING, Any, Dict, List, Optional, cast

import httpx
from hai.providers import ProviderText, create_text_provider
from hai.providers.providers import StreamInterruptedError
from shuvi.context import ContextManager

if TYPE_CHECKING:
    from fastapi import FastAPI

from waifu.agent import (
    AgentExecutionError,
    AgentRegistry,
    AgentRunner,
    CompactTooFewMessagesError,
    ContextBudget,
    ContextBuilder,
    ContextCompactor,
    SubAgentRunner,
    UtilityAI,
    make_delegate_tools,
)
from waifu.agent.messages import HistoryUserMessage, to_waifu_message
from waifu.agent.output import OutputPipeline
from waifu.card import ActiveCharacter, CardImporter, CardParser, CharacterManager, NormalizedCard, select_greeting
from waifu.card.prompt import MacroExpander, expand_identity
from waifu.config import ProviderConfig, WaifuConfig
from waifu.config.gateway import GatewayRuntimeConfig
from waifu.config.sync import ConfigSync
from waifu.cron import CronExecutor, CronScheduler
from waifu.gateway import GatewayCore, GroupBatcher, build_builtin_gateway_adapter_registry
from waifu.gateway.node_tools import NodeToolExecutor
from waifu.gateway.session import SessionManager
from waifu.heartbeat import HeartbeatManager, MoodHeartbeatHandler
from waifu.hook import HookPipeline, HookRegistry
from waifu.hook.builtin import EmotionHook, LoggingHook, RateLimitHook, TTSHook
from waifu.hook.memory import MemoryHook
from waifu.logger import logger
from waifu.mcp.manager import MCPManager
from waifu.node import NodeManager
from waifu.node.skill_sync import NodeSkillSync
from waifu.plugin import PluginManager, PluginRegistry
from waifu.plugin.deps import PluginDependencyInstaller
from waifu.plugin.facade import ConversationServiceFacade
from waifu.plugin.loader import PluginLoader
from waifu.service.approval import ApprovalService
from waifu.service.background import BackgroundService
from waifu.service.character import CharacterService
from waifu.service.command import CommandService
from waifu.service.config import AppConfigService
from waifu.service.gateway import GatewayConfigService
from waifu.service.mcp import MCPService
from waifu.service.memory import MemoryService
from waifu.service.mood import MoodHook, MoodTracker
from waifu.service.permission import PermissionService, ToolCallService, ToolProvider
from waifu.service.plugin import PluginService
from waifu.service.registry import ServiceRegistry
from waifu.service.skill import SkillService
from waifu.service.status import StatusService
from waifu.service.title import AutoTitleService
from waifu.skill import SkillPromptHook, SkillRegistry, make_skill_tool, scan_skills
from waifu.store import AppPaths, CronStore, Database, HistoryTreeStore
from waifu.store.conversation import ConversationStore
from waifu.store.lore import LoreState
from waifu.store.memory import FileMemoryStore
from waifu.store.models import MessageKind
from waifu.store.plan import PlanStore
from waifu.store.repositories import (
    AppConfigRepository,
    CharacterRepository,
    PluginRepository,
    RelationshipRepository,
    TokenAnalyticsRepository,
    ToolAuditRepository,
)
from waifu.tool.cron import make_cron_tool
from waifu.tool.memory import make_memory_tools
from waifu.tool.plan import make_plan_tools
from waifu.voice import VoiceService
from waifu.worker import WorkerService, make_worker_tools
from waifu_types import (
    AssistantMessage,
    BaseGatewayAdapter,
    BaseHook,
    BaseMessage,
    BasePlugin,
    ConversationMode,
    ConversationService,
    Event,
    EventName,
    HookContext,
    IncomingRequest,
    MessageParts,
    OutgoingResponse,
    ReplyFn,
    RequestMeta,
    ResponseError,
    SessionMeta,
    SessionService,
    StreamObserver,
    VoiceServiceProtocol,
)

_ACTIVE_LAST_GREETED_KEY = "__heartbeat_active_last_greeted__"


@dataclass
class _Turn:
    """一輪請求的保存進度；被打斷時由 _dispatch 依此補上還沒寫入的部分。"""

    ctx: HookContext
    background_version: int
    observer: Optional[StreamObserver] = None
    user_message_id: Optional[str] = None  # 使用者訊息寫入 DB 後的 id
    user_message: Optional[HistoryUserMessage] = None  # 之後要原樣重播的使用者訊息
    recorded: bool = False  # 整輪已寫入記憶體與 DB


class _DeliveredTracker:
    """追蹤系統觸發實際送達給使用者的語音／字幕文字；reply_fn 回傳 False 表示已被打斷、沒有送出。"""

    def __init__(self, inner: ReplyFn) -> None:
        self._inner = inner
        self._segments: List[str] = []

    async def __call__(self, *args: Any, **kwargs: Any) -> None:
        result = self._inner(*args, **kwargs)
        if result is False:
            return
        if inspect.isawaitable(result):
            await result
        event = kwargs.get("event")
        if event is not None and event.event in (EventName.AUDIO, EventName.SUBTITLE):
            self._segments.append(event.data["text"])

    def text(self) -> str:
        return "".join(self._segments).strip()


_CONTEXT_OVERFLOW_PATTERNS = (
    "context_length_exceeded",
    "maximum context length",
    "prompt is too long",
    "too many tokens",
    "context window",
    "exceeds the maximum",
    "exceed context",
    "maximum model length",
    "token limit",
    "tokens exceed",
    "input is too long",
)

_QUOTA_PATTERNS = (
    "insufficient_quota",
    "credit balance",
    "quota",
    "billing",
)

_ERROR_MESSAGES = {
    ResponseError.QUOTA: "抱歉，我這邊的額度暫時用完了（或請求太頻繁），等一下再聊聊好嗎？",
    ResponseError.NETWORK: "抱歉，剛才連線好像斷掉了，我沒收到完整的回應，可以再說一次嗎？",
    ResponseError.CONTEXT_OVERFLOW: "抱歉，這段對話太長了我有點記不住，要不要先整理一下或開新對話？",
    ResponseError.UNKNOWN: "抱歉，剛才出了點狀況沒能回覆你，等一下再試試看？",
}


def _unwrap_error(exc: BaseException) -> BaseException:
    seen: set[int] = set()
    cur: BaseException = exc
    while id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, StreamInterruptedError):
            cur = cur.cause
            continue
        if isinstance(cur, RuntimeError) and cur.__cause__ is not None:
            cur = cur.__cause__
            continue
        break
    return cur


def _response_body_text(response: httpx.Response) -> str:
    try:
        return response.text
    except httpx.ResponseNotRead:
        return ""


def _classify_error(exc: BaseException) -> str:
    root = _unwrap_error(exc)
    if isinstance(root, httpx.HTTPStatusError):
        status = root.response.status_code
        if status == 413:
            return ResponseError.CONTEXT_OVERFLOW
        if status in (402, 429):
            return ResponseError.QUOTA
        if status >= 500:
            return ResponseError.NETWORK
        detail = f"{_response_body_text(root.response)} {root}".lower()
        if status in (400, 422) and any(p in detail for p in _CONTEXT_OVERFLOW_PATTERNS):
            return ResponseError.CONTEXT_OVERFLOW
        if status in (400, 403) and any(p in detail for p in _QUOTA_PATTERNS):
            return ResponseError.QUOTA
        return ResponseError.UNKNOWN
    if isinstance(root, httpx.TransportError):
        return ResponseError.NETWORK
    return ResponseError.UNKNOWN


def _build_provider(config: "ProviderConfig") -> ProviderText:
    return create_text_provider(
        provider=config.provider,  # type: ignore
        model=config.model,
        api_key=config.api_key,
        base_url=config.base_url,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        reasoning_effort=config.reasoning_effort,
        stream=True,
    )


def build_utility_provider(config: "ProviderConfig") -> ProviderText:
    return create_text_provider(
        provider=config.provider,  # type: ignore
        model=config.model,
        api_key=config.api_key,
        base_url=config.base_url,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        reasoning_effort=config.reasoning_effort,
        stream=False,
    )


class Waifu:
    """
    組裝根（Composition Root）：將所有元件以 DI 方式組合，並負責單一請求的處理流程（_dispatch）
    """

    def __init__(
        self,
        config: WaifuConfig,
        paths: Optional[AppPaths] = None,
        localmode: Optional[bool] = False,
        gateway_config_service: Optional[GatewayConfigService] = None,
        config_path: Optional[Path] = None,
        app: Optional["FastAPI"] = None,
        rng: Random | None = None,
        gateway_config: GatewayRuntimeConfig | None = None,
    ) -> None:
        """config_path：與 DB 同步的 config.toml，預設為 paths.config_file"""
        self._config = config
        self._rng = rng or Random()
        self._localmode: bool = bool(localmode)
        self._paths = paths or AppPaths.resolve()
        if gateway_config is not None:
            gateway_config_service = GatewayConfigService(
                self._paths.gateway_config_file, gateway_config, build_builtin_gateway_adapter_registry()
            )
        self._gateway_config_service = gateway_config_service
        self._started_at: float = 0.0
        self._db = Database(self._paths.db_file)
        self._db.init()
        self._active_character = ActiveCharacter()
        self._conversation_store = ConversationStore(
            conversations_dir=self._paths.conversations_dir,
            attachments_dir=self._paths.attachments_dir,
            default_character=lambda: self._active_character.name,
        )
        self._plan_store = PlanStore()

        self._character_manager = CharacterManager(self._paths.characters_dir)
        self._character_repo = CharacterRepository()
        self._relationship_repo = RelationshipRepository()

        self._provider = _build_provider(config.provider)

        _util_cfg = config.utility_provider or config.provider
        self._utility_provider = build_utility_provider(_util_cfg)
        self._utility_ai = UtilityAI(self._utility_provider)
        self._auto_title = AutoTitleService(self._conversation_store, self._utility_ai)
        self._voice_service: Optional[VoiceService] = VoiceService.from_config(config.voice) if config.voice else None

        # Hook & PluginRegistry（PluginMemoryStore 需先綁定 PluginRegistry）
        self._plugin_registry = PluginRegistry()
        self._mood_tracker = MoodTracker(config.mood)
        self._hook_registry = HookRegistry()
        self._hook_pipeline = HookPipeline(self._hook_registry)
        self._output = OutputPipeline(self._hook_registry)
        memory_store = config.memory.build(memory_dir=self._paths.memory_dir, plugins=self._plugin_registry)
        logger.info("Memory backend '{}' → {}", config.memory.backend, type(memory_store).__name__)
        self._memory_hook = MemoryHook(store=memory_store, max_history=config.context.max_history_messages)
        self._hook_registry.register(self._memory_hook)
        self._register_builtin_hooks(config)
        self._apply_character(config.character)

        # Agent
        self._context_builder = ContextBuilder(
            config.context,
            rel_repo=self._relationship_repo,
            hook_registry=self._hook_registry,
            paths=self._paths,
            plan_store=self._plan_store,
            conversation_store=self._conversation_store,
            workers=config.workers,
        )
        self._agent_runner = AgentRunner(self._provider)
        self._agent_registry = AgentRegistry(self._paths.agents_dir)
        self._agent_registry.load()
        logger.info("Loaded {} sub-agent(s) from {}", len(self._agent_registry), self._paths.agents_dir)
        self._sub_agent_runner = SubAgentRunner(
            self._agent_registry,
            main_provider=self._provider,
            utility_provider=self._utility_provider,
        )

        self._cron_store = CronStore()
        self._permissions = PermissionService(
            config.permissions,
            plugin_tools=lambda name: self._plugin_manager.plugin_tools(name),
            cron_store=self._cron_store,
        )
        self._approvals = ApprovalService(config.permissions.approval_timeout_s)
        self._tool_audit = ToolAuditRepository()

        sessions = SessionManager(ttl=config.gateway.session_ttl)
        self._backgrounds = BackgroundService(self._conversation_store, sessions)

        # Plugin & Skill
        self._skill_registry = SkillRegistry()
        for manifest in scan_skills(self._paths.skills_dir):
            self._skill_registry.add(manifest)
        logger.info("Loaded {} skill(s) from {}", len(self._skill_registry), self._paths.skills_dir)
        skill_sync = NodeSkillSync(self._skill_registry)
        self._node_manager = NodeManager(self._plugin_registry, skill_sync)
        self._plugin_registry.add_tool(make_skill_tool(self._skill_registry, self._node_manager.skill_locations))
        self._hook_registry.register(SkillPromptHook(self._skill_registry))

        self._mcp_manager = MCPManager(self._plugin_registry)

        self._services = ServiceRegistry()
        conversation_service = ConversationServiceFacade(self._conversation_store)

        # Plugin Loader
        self._plugin_loader = PluginLoader(self._paths.plugins_dir, PluginDependencyInstaller())

        # Repositories
        self._register_builtin_tools()
        self._plugin_repo = PluginRepository()
        self._config_repo = AppConfigRepository()

        self._config_sync = ConfigSync(self._config_repo, config_path or self._paths.config_file)
        self._config_sync.adopt(config)

        self._card_parser = CardParser()
        self._card_importer = CardImporter(cards_dir=self._paths.cards_dir, parser=self._card_parser)

        # Services
        self._mcp_service = MCPService(self._mcp_manager, self._paths.mcp_config_file)
        self._memory_service = MemoryService(memory_store, config.memory.backend, self._backgrounds.discard_all)
        self._skill_service = SkillService(self._skill_registry, self._paths.skills_dir, self._node_manager)
        self._config_service = AppConfigService(
            self._config_repo,
            self._context_builder,
            self._agent_runner,
            self._config_sync,
            on_character_change=self._apply_character,
        )
        voice_enabled = self._voice_service is not None
        self._status_service = StatusService(
            get_started_at=lambda: self._started_at,
            session_manager=sessions,
            conversation_store=self._conversation_store,
            list_plugins=lambda: self._plugin_manager.list(),
            mcp_service=self._mcp_service,
            config_service=self._config_service,
            gateway_config_service=gateway_config_service,
            voice_enabled=voice_enabled,
            stt_enabled=bool(self._voice_service and self._voice_service.has_stt),
            tts_enabled=bool(self._voice_service and self._voice_service.has_tts),
        )
        self._context_budget = ContextBudget()
        self._compactor = ContextCompactor(
            self._conversation_store,
            self._utility_ai,
            config.context,
            self._context_budget,
            session_manager=sessions,
        )
        self._command_service = CommandService(
            permissions=self._permissions,
            status_service=self._status_service,
            session_manager=sessions,
            plugin_registry=self._plugin_registry,
            mcp_service=self._mcp_service,
            skill_service=self._skill_service,
            config_service=self._config_service,
            compactor=self._compactor,
        )

        async def _reset_db_context(conversation_id: str) -> None:
            self._conversation_store.reset_context(conversation_id)

        self._command_service.on_reset(self._memory_hook.clear)
        self._command_service.on_reset(_reset_db_context)

        self._gateway = GatewayCore(
            permissions=self._permissions,
            approvals=self._approvals,
            session_manager=sessions,
            command_service=self._command_service,
            dispatch_handler=self._dispatch,
            lane_max_queue=config.gateway.lane_max_queue,
        )
        self._worker_service = WorkerService(
            config.workers,
            self._paths.workers_dir,
            dispatch_fn=self._gateway.dispatch_and_wait,
            proactive_reply_fn=self._gateway.proactive_reply_fn,
        )

        self._cron_executor = CronExecutor(
            dispatch_fn=self._gateway.dispatch_and_wait,
            proactive_reply_fn=self._gateway.proactive_reply_fn,
        )
        self._cron_scheduler = CronScheduler(
            store=self._cron_store, executor=self._cron_executor, is_paused=lambda: self._gateway.paused
        )
        self._gateway.on_resume(self._cron_scheduler.wake)

        tool_providers: list[ToolProvider] = [
            lambda req, _visible: (
                make_memory_tools(
                    self._memory_hook.store,
                    req.conversation_id,
                    character_name=req.metadata.get(RequestMeta.CHARACTER),
                    user_key=self._permissions.user_key(req),
                    autonomous=bool(req.metadata.get(RequestMeta.AUTONOMOUS)),
                    on_forget=self._backgrounds.discard_all,
                )
                if isinstance(self._memory_hook.store, HistoryTreeStore)
                else []
            ),
            lambda req, visible: make_delegate_tools(self._sub_agent_runner, req, visible),
            lambda req, _visible: make_plan_tools(self._plan_store, req),
            lambda req, _visible: make_worker_tools(self._worker_service, req),
            lambda req, _visible: [
                make_cron_tool(
                    self._cron_store,
                    req,
                    is_owner=self._permissions.is_owner(req),
                    on_change=self._cron_scheduler.wake,
                )
            ],
        ]
        self._tool_calls = ToolCallService(
            self._permissions,
            self._approvals,
            self._tool_audit,
            tool_providers=tool_providers,
        )

        self._plugin_manager = PluginManager(
            hook_registry=self._hook_registry,
            plugin_registry=self._plugin_registry,
            store=conversation_service,
            sessions=sessions,
            command_service=self._command_service,
            gateway=self._gateway,
            services=self._services,
            gateway_config_service=gateway_config_service,
            voice=self._voice_service,
            mcp_manager=self._mcp_manager,
            app=app,
            utility_provider=self._utility_provider,
        )
        self._plugin_service = PluginService(self._plugin_repo, self._plugin_manager, self._plugin_loader)
        self._character_service = CharacterService(
            self._character_repo,
            self._relationship_repo,
            manager=self._character_manager,
            card_importer=self._card_importer,
            config_service=self._config_service,
            on_memory_change=self._backgrounds.discard_all,
        )
        self._token_analytics = TokenAnalyticsRepository()

        self._heartbeat_manager = HeartbeatManager(
            dispatch_fn=self._gateway.dispatch_and_wait,
            is_paused=lambda: self._gateway.paused,
            events=config.heartbeat,
            mood_tracker=self._mood_tracker,
            mood_prompt=config.mood.prompt,
            load_last_active=self._load_last_active_greeting,
            save_last_active=self._save_last_active_greeting,
        )
        if config.mood.enabled and EventName.IDLE not in self._heartbeat_manager.registered_events:
            self._heartbeat_manager.register(
                EventName.IDLE,
                MoodHeartbeatHandler(tracker=self._mood_tracker, prompt=config.mood.prompt),
            )
        self._group_batcher = GroupBatcher(
            config.gateway.group_batch,
            selector=lambda lines, limit: self._utility_ai.select_group_messages(lines, max_reply=limit),
            dispatch_fn=lambda req: self._gateway.dispatch(req),
        )

        self._services.register(ActiveCharacter, self._active_character)
        self._services.register(ApprovalService, self._approvals)
        self._services.register(PermissionService, self._permissions)
        self._services.register(HeartbeatManager, self._heartbeat_manager)
        self._services.register(GroupBatcher, self._group_batcher)
        self._services.register(CronScheduler, self._cron_scheduler)
        self._services.register(NodeManager, self._node_manager)
        node_executor = NodeToolExecutor(self._gateway, self._plugin_registry, self._tool_calls)
        self._services.register(NodeToolExecutor, node_executor)
        self._services.register(SkillRegistry, self._skill_registry)
        self._services.register(SessionManager, self._gateway.session_manager)
        self._services.register(SessionService, self._gateway.session_manager)
        self._services.register(ConversationService, conversation_service)
        if self._voice_service is not None:
            self._services.register(VoiceService, self._voice_service)
            self._services.register(VoiceServiceProtocol, self._voice_service)

    def _load_last_active_greeting(self) -> Optional[datetime]:
        raw = self._config_repo.get(_ACTIVE_LAST_GREETED_KEY)
        return datetime.fromisoformat(raw) if raw else None

    def _save_last_active_greeting(self, when: datetime) -> None:
        self._config_repo.set(_ACTIVE_LAST_GREETED_KEY, when.isoformat())

    def _apply_character(self, name: Optional[str]) -> None:
        card = self._character_manager.load_card(name) if name else None
        self._active_character.set(card)

    def _register_builtin_hooks(self, config: WaifuConfig) -> None:
        hooks = config.hooks
        if hooks.rate_limit_rpm:
            self._hook_registry.register(RateLimitHook(max_rpm=hooks.rate_limit_rpm))

        emotion_hook: Optional[EmotionHook] = None
        if hooks.emotion:
            emotion_hook = EmotionHook()
            self._hook_registry.register(emotion_hook)

        if hooks.tts and self._voice_service is not None and self._voice_service.has_tts:
            tts_hook = TTSHook(self._voice_service, clean=self._output.apply, emotion_hook=emotion_hook)
            self._hook_registry.register(tts_hook)

        if config.mood.enabled:
            self._hook_registry.register(MoodHook(self._mood_tracker))

        if hooks.logging:
            self._hook_registry.register(LoggingHook())

    def _register_builtin_tools(self) -> None:
        """將 waifu/tool/ 下的內建工具預先注冊到 PluginRegistry"""
        from waifu.tool import (
            file_edit_tool,
            file_patch_tool,
            file_search_tool,
            read_tool,
            shell_tool,
            webfetch_tool,
            websearch_tool,
            write_tool,
        )

        for t in (
            read_tool,
            write_tool,
            shell_tool,
            webfetch_tool,
            websearch_tool,
            file_search_tool,
            file_edit_tool,
            file_patch_tool,
        ):
            self._plugin_registry.add_tool(t)

    def mount(self, adapter: BaseGatewayAdapter) -> "Waifu":
        """掛載 Gateway Adapter（WebSocket / Discord / Telegram / HTTP / 第三方）"""
        adapter.on_mount(self._services)
        self._gateway.mount(adapter)
        return self

    @property
    def services(self) -> ServiceRegistry:
        return self._services

    @property
    def heartbeat_manager(self) -> HeartbeatManager:
        return self._heartbeat_manager

    @property
    def mood_tracker(self) -> MoodTracker:
        return self._mood_tracker

    @property
    def group_batcher(self) -> GroupBatcher:
        return self._group_batcher

    def use(self, hook: BaseHook) -> "Waifu":
        """注冊 Hook（pre/post 鏈）"""
        self._hook_registry.register(hook)
        return self

    async def plugin(self, p: BasePlugin, config: Optional[Dict[str, Any]] = None) -> "Waifu":
        """載入並啟用插件"""
        await self._plugin_manager.load(p, config)
        return self

    async def start(self) -> None:
        """啟動所有已掛載的 Adapter，並恢復非 config 的持久化狀態"""
        self._started_at = time.time()
        stale_workers = self._worker_service.mark_stale_interrupted()
        if stale_workers:
            logger.info("Marked {} stale worker task(s) as interrupted", stale_workers)
        self._import_cards_on_startup()
        await self._restore_persistent_state()
        self._gateway.capabilities.update(self._hook_registry.capabilities())
        await self._cron_scheduler.start()
        if not self._localmode:
            await self._gateway.start()

    async def stop(self) -> None:
        """停止 Scheduler、Gateway 與 MCP 連線，並關閉資料庫"""
        await self._group_batcher.stop()
        await self._cron_scheduler.stop()
        await self._worker_service.shutdown()
        await self._gateway.stop()
        await self._auto_title.wait_idle()
        await self._mcp_manager.shutdown()
        self._db.close()

    def _import_cards_on_startup(self) -> None:
        results, errors = self._character_service.import_all_cards(overwrite=False)
        imported = [r for r in results if r.status != "skipped"]
        skipped = [r for r in results if r.status == "skipped"]
        if imported:
            logger.info("Imported {} character card(s) from {}", len(imported), self._paths.cards_dir)
        if skipped:
            logger.info("Skipped {} existing character card(s) from {}", len(skipped), self._paths.cards_dir)
        active_name = self._config_service.get("character")
        if active_name:
            self._apply_character(active_name)
        for path, exc in errors:
            logger.warning("Failed to import card {}: {}", path, exc)

    async def _restore_persistent_state(self) -> None:
        """恢復非 config 的持久化狀態。config.toml 已在初始化時同步到 DB。"""
        await self._mcp_service.load_all()

        for row in self._plugin_repo.list_enabled():
            try:
                config = json.loads(cast(str, row.config_json))
                plugin_name = cast(str, row.plugin_name)
                self._plugin_loader.check_version(plugin_name)
                await asyncio.to_thread(self._plugin_loader.ensure_dependencies, plugin_name)
                plugin = self._plugin_loader.resolve(plugin_name)
                await self._plugin_manager.load(plugin, config)
            except Exception:
                logger.exception("Failed to restore plugin: {}", row.name)

    @property
    def gateway(self) -> GatewayCore:
        return self._gateway

    @property
    def gateway_config_service(self) -> GatewayConfigService | None:
        return self._gateway_config_service

    @property
    def approval_service(self) -> ApprovalService:
        return self._approvals

    @property
    def tool_audit(self) -> ToolAuditRepository:
        return self._tool_audit

    @property
    def plugin_manager(self) -> PluginManager:
        return self._plugin_manager

    @property
    def voice_service(self) -> Optional[VoiceService]:
        return self._voice_service

    @property
    def plugin_service(self) -> PluginService:
        return self._plugin_service

    @property
    def mcp_service(self) -> MCPService:
        return self._mcp_service

    @property
    def memory_service(self) -> MemoryService:
        return self._memory_service

    @property
    def config_service(self) -> AppConfigService:
        return self._config_service

    @property
    def status_service(self) -> StatusService:
        return self._status_service

    @property
    def active_character(self) -> ActiveCharacter:
        return self._active_character

    @property
    def character_service(self) -> CharacterService:
        return self._character_service

    @property
    def token_analytics(self) -> TokenAnalyticsRepository:
        return self._token_analytics

    @property
    def compactor(self) -> ContextCompactor:
        return self._compactor

    @property
    def conversation_store(self) -> ConversationStore:
        return self._conversation_store

    @property
    def plan_store(self) -> PlanStore:
        return self._plan_store

    @property
    def cron_store(self) -> CronStore:
        return self._cron_store

    @property
    def cron_scheduler(self) -> CronScheduler:
        return self._cron_scheduler

    @property
    def worker_service(self) -> WorkerService:
        return self._worker_service

    @property
    def paths(self) -> AppPaths:
        return self._paths

    @property
    def plugin_registry(self) -> PluginRegistry:
        return self._plugin_registry

    @property
    def skill_registry(self) -> SkillRegistry:
        return self._skill_registry

    @property
    def agent_registry(self) -> AgentRegistry:
        return self._agent_registry

    @property
    def sub_agent_runner(self) -> SubAgentRunner:
        return self._sub_agent_runner

    @property
    def mcp_manager(self) -> MCPManager:
        return self._mcp_manager

    @property
    def skill_service(self) -> SkillService:
        return self._skill_service

    @property
    def card_importer(self) -> CardImporter:
        return self._card_importer

    @property
    def localmode(self) -> bool:
        return self._localmode

    async def dispatch(
        self,
        request: "IncomingRequest | MessageParts",
        *,
        conversation_id: Optional[str] = None,
        reply_fn: Optional[ReplyFn] = None,
    ) -> OutgoingResponse:
        """送出請求並等待回應；與 adapter 進來的訊息一樣經過該對話的 Lane"""
        if isinstance(request, MessageParts):
            request = request.to_request(
                conversation_id=conversation_id,
                reply_fn=reply_fn,
            )
        request.metadata[RequestMeta.OWNER] = True
        return await self._gateway.dispatch_and_wait(request)

    @property
    def started_at(self) -> float:
        return self._started_at

    async def _dispatch(self, request: IncomingRequest) -> OutgoingResponse:
        """
        單一請求的完整生命週期（由 Lane 呼叫，同一對話保證串行）：
          Session → HookPipeline.pre → ContextBuilder → AgentRunner
          → OutputPipeline → HookPipeline.mid → 持久化 → StreamObserver.finish → HookPipeline.post → OutgoingResponse
        AgentRunner 串流期間，原始 chunk 同時交給 hook 的 StreamObserver（例如 TTS 邊生成邊合成）
        """
        command_response = await self._command_service.try_execute(request)
        if command_response is not None:
            return command_response

        self._cron_scheduler.notify_online(request)

        session, conversation = self._prepare_conversation(request)
        name = self._conversation_store.bind_character(
            conversation, default=request.metadata.get(RequestMeta.CHARACTER)
        )
        card, character = self._character_service.load_for_conversation(name)
        ctx = HookContext(
            request=request,
            session=session,
            character=character,
            user_key=self._permissions.user_key(request),
            messages=list(session.history),
        )

        if isinstance(self._memory_hook.store, FileMemoryStore):
            changed_at = self._memory_hook.store.changed_at(ctx)
            if changed_at is not None:
                self._backgrounds.discard_older(request.conversation_id, changed_at)

        turn = _Turn(ctx, self._backgrounds.version)
        picks = expand_identity(card, request.conversation_id)[1] if card is not None else {}
        macros = MacroExpander(self._rng, picks)
        delivered = _DeliveredTracker(request.reply_fn) if request.metadata.get(RequestMeta.SYSTEM_TRIGGER) else None
        if delivered is not None:
            request.reply_fn = delivered
        try:
            return await self._run_turn(turn, macros, card)
        except asyncio.CancelledError:
            if delivered is not None:
                self._record_interrupted_trigger(turn.ctx, delivered.text())
            elif not turn.recorded:
                self._record_interrupted(turn, macros, card)
            raise
        finally:
            if turn.observer is not None:
                await turn.observer.aclose()

    async def _run_turn(self, turn: _Turn, macros: MacroExpander, card: Optional[NormalizedCard]) -> OutgoingResponse:
        ctx = turn.ctx = await self._hook_pipeline.run_pre(turn.ctx)
        request = ctx.request
        session = ctx.session
        if ctx.abort:
            return self._build_response(request, content=ctx.response or "", ctx=ctx)

        system_trigger = bool(request.metadata.get(RequestMeta.SYSTEM_TRIGGER))
        self._add_greeting(ctx, card, macros)

        compacted = await self._compactor.maybe_compact(
            request.conversation_id, pending_text="" if system_trigger else request.content
        )
        if compacted is not None:
            ctx.messages = list(session.history)
            await request.reply_event(
                Event(
                    event=EventName.CONTEXT_COMPACTED,
                    data={
                        "before_tokens": compacted.before_tokens,
                        "after_tokens": compacted.after_tokens,
                        "summarized_messages": compacted.summarized_messages,
                    },
                )
            )

        if not system_trigger:
            self._persist_user_message(turn)

        system_prompt, context_manager = self._build_context(turn, macros, card)
        tools = self._tool_calls.tools_for(request, self._plugin_registry.get_all_tools())
        # Capture after hooks (MemoryHook.pre may prepend memory context messages to ctx.messages)
        history_len = len(ctx.messages)

        turn.observer = self._hook_pipeline.stream_observer(ctx)
        return await self._run_and_respond(
            turn, system_prompt, tools, context_manager, history_len, turn.observer, macros=macros, card=card
        )

    def _build_context(
        self, turn: _Turn, macros: MacroExpander, card: Optional[NormalizedCard]
    ) -> tuple[str, ContextManager]:
        request = turn.ctx.request
        system_prompt, context_manager = self._context_builder.build(turn.ctx, macros, card)
        if turn.user_message_id is not None:
            message = context_manager.history[-1]
            if request.mode == ConversationMode.world:
                # 背景資料含當前說話者的個人記憶，不可重播給世界裡的下一個人
                message = self._context_builder.user_message(request)
            turn.user_message = message
            self._conversation_store.set_background(turn.user_message_id, message.background)
        return system_prompt, context_manager

    def _user_message_for_history(self, turn: _Turn) -> HistoryUserMessage:
        """這輪途中有記憶被刪改時，本輪附上的背景資料也可能含舊內容，一併作廢。"""
        if turn.background_version != self._backgrounds.version:
            turn.user_message.background = ""
            self._conversation_store.set_background(turn.user_message_id, "")
        return turn.user_message

    def _persist_user_message(self, turn: _Turn) -> None:
        request = turn.ctx.request
        row = self._conversation_store.add_llm_message(
            request.conversation_id,
            {"role": "user", "content": request.content},
            attachments=request.attachments or None,
            speaker=self._context_builder.speaker(request),
        )
        turn.user_message_id = str(row.id)
        turn.user_message = self._context_builder.user_message(request)

    def _prepare_conversation(self, request: IncomingRequest) -> tuple[Any, Any]:
        session = self._gateway.session_manager.get_or_create(request.conversation_id)
        conversation = self._conversation_store.get(request.conversation_id)
        if conversation is not None and not session.history:
            self._restore_session_history(request.conversation_id, session)

        if conversation is None:
            # 標題暫時為 conversation_id，由 AutoTitleService 於回覆後命名
            conversation = self._conversation_store.create_with_id(
                request.conversation_id,
                title=request.conversation_id,
                auto_title=True,
                character=request.metadata.get(RequestMeta.CHARACTER),
            )
            if request.metadata:
                session.metadata.update(request.metadata)

        if SessionMeta.LIVE2D_EXPRESSIONS in request.metadata:
            session.metadata[SessionMeta.LIVE2D_EXPRESSIONS] = request.metadata[SessionMeta.LIVE2D_EXPRESSIONS]
        return session, conversation

    def _add_greeting(self, ctx: HookContext, card: Optional[NormalizedCard], macros: MacroExpander) -> None:
        if ctx.session.history or card is None:
            return
        request = ctx.request
        index = request.metadata.get(RequestMeta.GREETING)
        greeting = select_greeting(card, index, user=request.sender.display_name, macros=macros)
        if greeting is None:
            return
        message = AssistantMessage(content=greeting)
        ctx.messages.append(message)
        ctx.session.add_messages([message])
        self._conversation_store.add_llm_message(request.conversation_id, message.model_dump(exclude_none=True))
        if index:
            self._conversation_store.save_lore_state(request.conversation_id, card.name, LoreState(greeting=index))

    async def _run_and_respond(
        self,
        turn: _Turn,
        system_prompt: str,
        tools: Any,
        context_manager: Any,
        history_len: int,
        observer: StreamObserver,
        *,
        macros: MacroExpander,
        card: Optional[NormalizedCard],
    ) -> OutgoingResponse:
        ctx = turn.ctx
        request = ctx.request
        session = ctx.session
        system_trigger = bool(request.metadata.get(RequestMeta.SYSTEM_TRIGGER))

        outcome = await self._run_agent(
            turn, system_prompt, tools, context_manager, history_len, observer, macros=macros, card=card
        )
        if isinstance(outcome, OutgoingResponse):
            return outcome
        agent_result, context_manager, history_len = outcome

        # history = [ctx.messages..., 本輪使用者訊息, 本輪新訊息...]；只看本輪，模型回空內容時不可拿上一則回覆頂替
        final_content = ""
        for msg in reversed(context_manager.history[history_len:]):
            if msg.role == "assistant" and isinstance(msg.content, str) and msg.content:
                final_content = msg.content
                break

        ctx.response = final_content
        ctx.trace = agent_result.trace

        if system_trigger:
            cleaned = self._output.apply_history(final_content).strip()
            ctx.new_messages = [AssistantMessage(content=cleaned)] if cleaned else []
        else:
            # context_manager.history = [full_history..., user_msg, new_agent_msgs...]
            # Use context_manager.history (not agent_result.messages) so that context
            # truncation cannot cause user_msg to be dropped: agent_result.messages is
            # based on the *truncated* initial_messages, so slicing by history_len
            # would skip user_msg when len(ctx.messages) >= max_history_messages.
            # _persist_new_messages already skips role=="user" so no double-save.
            ctx.new_messages = self._clean_for_history(
                [turn.user_message, *map(to_waifu_message, context_manager.history[history_len + 1 :])]
            )
        ctx = await self._hook_pipeline.run_mid(ctx)
        usage = agent_result.trace.token_usage

        if not system_trigger:
            self._user_message_for_history(turn)
            session.add_messages(ctx.new_messages)
            self._persist_new_messages(request.conversation_id, ctx.new_messages, usage)
            turn.recorded = True

        await observer.finish()
        ctx = await self._hook_pipeline.run_post(ctx)

        if system_trigger:
            # 語音送完才保存：途中被打斷時由 _dispatch 只記下已送達的部分
            session.add_messages(ctx.new_messages)
            self._persist_new_messages(request.conversation_id, ctx.new_messages, usage, kind=MessageKind.PROACTIVE)

        display_content = self._output.apply(ctx.response or final_content).strip()
        self._auto_title.schedule(request, display_content)

        return self._build_response(request, content=display_content, ctx=ctx)

    def _clean_for_history(self, messages: List[BaseMessage]) -> List[BaseMessage]:
        """存入歷史前，對 assistant 文字套用 OutputTransformer（例如移除情緒標籤）"""
        for msg in messages:
            if isinstance(msg, AssistantMessage) and msg.content:
                msg.content = self._output.apply_history(msg.content).strip()
        return messages

    async def _compact_for_overflow(self, ctx: HookContext, *, system_trigger: bool) -> bool:
        cid = ctx.request.conversation_id
        try:
            compacted = await self._compactor.compact(cid)
        except CompactTooFewMessagesError:
            try:
                compacted = await self._compactor.compact(cid, keep=1)
            except CompactTooFewMessagesError:
                return False
        except Exception:
            logger.exception("Overflow compaction failed for conversation {}", cid)
            return False

        if not system_trigger and ctx.session.history and ctx.session.history[-1].role == "user":
            ctx.session.history.pop()
        ctx.messages = list(ctx.session.history)
        await ctx.request.reply_event(
            Event(
                event=EventName.CONTEXT_COMPACTED,
                data={
                    "before_tokens": compacted.before_tokens,
                    "after_tokens": compacted.after_tokens,
                    "summarized_messages": compacted.summarized_messages,
                },
            )
        )
        return True

    async def _run_agent(
        self,
        turn: _Turn,
        system_prompt: str,
        tools: Any,
        context_manager: Any,
        history_len: int,
        observer: StreamObserver,
        *,
        macros: MacroExpander,
        card: Optional[NormalizedCard],
    ) -> Any:
        ctx = turn.ctx
        request = ctx.request
        system_trigger = bool(request.metadata.get(RequestMeta.SYSTEM_TRIGGER))
        retried = False

        while True:
            try:
                result = await self._agent_runner.run(
                    ctx, system_prompt, tools, context_manager, self._output.stream(), observer
                )
                if isinstance(result, OutgoingResponse):
                    return result
                return result, context_manager, history_len
            except Exception as exc:
                error_kind = _classify_error(exc)
                if (
                    error_kind == ResponseError.CONTEXT_OVERFLOW
                    and not retried
                    and isinstance(exc, AgentExecutionError)
                    and not exc.tool_called  # 工具可能有副作用，不能整輪重跑
                ):
                    retried = True
                    if await self._compact_for_overflow(ctx, system_trigger=system_trigger):
                        observer.reset()
                        if exc.streamed_chars:
                            await request.reply_event(
                                Event(event=EventName.STREAM_RESET, data={"discard": exc.streamed_chars})
                            )
                        system_prompt, context_manager = self._build_context(turn, macros, card)
                        history_len = len(ctx.messages)
                        continue

                logger.exception(
                    "AgentRunner failed for request {} (kind={}), writing fallback message",
                    request.request_id,
                    error_kind,
                )
                fallback = _ERROR_MESSAGES[error_kind]
                if not system_trigger:
                    self._conversation_store.add_llm_message(
                        request.conversation_id,
                        {"role": "assistant", "content": fallback},
                    )
                    ctx.session.add_messages([self._user_message_for_history(turn), AssistantMessage(content=fallback)])
                    turn.recorded = True
                ctx.response = fallback
                return self._build_response(request, content=fallback, ctx=ctx, error=error_kind)

    def _record_interrupted(self, turn: _Turn, macros: MacroExpander, card: Optional[NormalizedCard]) -> None:
        ctx = turn.ctx
        cid = ctx.request.conversation_id
        logger.warning(
            "Request {} cancelled (interrupted or client disconnected), writing interrupt placeholder",
            ctx.request.request_id,
        )
        self._add_greeting(ctx, card, macros)
        if turn.user_message_id is None:
            self._persist_user_message(turn)
        spoken = self._output.apply_history(ctx.response or "").strip()
        placeholder = {"role": "assistant", "content": f"{spoken}〔已中斷〕"}
        self._conversation_store.add_llm_message(cid, placeholder)
        ctx.session.add_messages([self._user_message_for_history(turn), to_waifu_message(placeholder)])

    def _record_interrupted_trigger(self, ctx: HookContext, delivered: str) -> None:
        logger.warning("System trigger {} interrupted, delivered text: {!r}", ctx.request.request_id, delivered)
        if not delivered:
            return
        placeholder = {"role": "assistant", "content": f"{delivered}〔已中斷〕"}
        self._conversation_store.add_llm_message(ctx.request.conversation_id, placeholder, kind=MessageKind.PROACTIVE)
        ctx.session.add_messages([to_waifu_message(placeholder)])

    def _persist_new_messages(
        self,
        conversation_id: str,
        new_messages: List[BaseMessage],
        usage: Any,
        *,
        kind: str = MessageKind.MESSAGE,
    ) -> None:
        assistant_indices = [i for i, m in enumerate(new_messages) if m.role == "assistant"]
        last_assistant_idx = assistant_indices[-1] if assistant_indices else -1
        for i, msg in enumerate(new_messages):
            if msg.role == "user":
                continue
            is_last_assistant = i == last_assistant_idx
            self._conversation_store.add_llm_message(
                conversation_id,
                msg.model_dump(exclude_none=True),
                kind=kind,
                input_tokens=usage.input if is_last_assistant else None,
                output_tokens=usage.output if is_last_assistant else None,
                context_tokens=usage.last_input if is_last_assistant else None,
            )

    def _restore_session_history(self, conversation_id: str, session: Any) -> None:
        history = self._conversation_store.get_llm_messages(conversation_id, limit=0)
        if not history:
            return
        session.add_messages([to_waifu_message(msg) for msg in history])

    @staticmethod
    def _build_response(
        request: IncomingRequest,
        content: str,
        ctx: HookContext,
        *,
        error: Optional[str] = None,
    ) -> OutgoingResponse:
        return OutgoingResponse(
            request_id=request.request_id,
            conversation_id=request.conversation_id,
            source=request.source,
            content=content,
            trace=ctx.trace,
            events=ctx.events,
            error=error,
        )

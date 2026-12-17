import re
from dataclasses import dataclass
from typing import Awaitable, Callable, Dict, List, Optional, Tuple

from waifu.agent.compaction import CompactTooFewMessagesError, ContextCompactor
from waifu.gateway.session import SessionManager
from waifu.logger import logger
from waifu.plugin import PluginRegistry
from waifu.service.config import AppConfigService
from waifu.service.mcp import MCPService
from waifu.service.permission import PermissionService
from waifu.service.skill import SkillService
from waifu.service.status import StatusService
from waifu_types import (
    CommandArgument,
    CommandDefinition,
    CommandHandler,
    Event,
    EventName,
    IncomingRequest,
    OutgoingResponse,
)

_COMMAND_RE = re.compile(r"^/([A-Za-z][\w-]*)(?:@[A-Za-z0-9_]+)?(?:\s+(.*))?$")

ResetHandler = Callable[[str], Awaitable[None]]


@dataclass(frozen=True)
class ParsedCommand:
    name: str
    args: str = ""


class CommandService:
    """平台指令（/name args）；實作 waifu_types.CommandCatalog"""

    def __init__(
        self,
        *,
        status_service: StatusService,
        session_manager: SessionManager,
        plugin_registry: PluginRegistry,
        permissions: PermissionService,
        mcp_service: MCPService,
        skill_service: SkillService,
        config_service: AppConfigService,
        compactor: ContextCompactor,
    ) -> None:
        self._status_service = status_service
        self._session_manager = session_manager
        self._plugin_registry = plugin_registry
        self._permissions = permissions
        self._mcp_service = mcp_service
        self._skill_service = skill_service
        self._config_service = config_service
        self._compactor = compactor
        self._reset_handlers: List[ResetHandler] = []
        self._commands: Dict[str, Tuple[CommandDefinition, CommandHandler]] = {}
        builtins: List[Tuple[CommandDefinition, CommandHandler]] = [
            (CommandDefinition("health", "Check Waifu health"), self._health),
            (CommandDefinition("status", "Show Waifu runtime status"), self._status),
            (CommandDefinition("tools", "List available tools"), self._tools),
            (CommandDefinition("mcps", "List configured MCP servers"), self._mcps),
            (CommandDefinition("skills", "List installed skills"), self._skills),
            (
                CommandDefinition(
                    "model",
                    "Show the current model",
                    arguments=(CommandArgument("model", "Optional model name", required=False),),
                ),
                self._model,
            ),
            (CommandDefinition("models", "Show model discovery status"), self._models),
            (CommandDefinition("compact", "Summarize older messages in this chat"), self._compact),
            (CommandDefinition("new", "Start a new context for this chat"), self._new),
        ]
        for definition, handler in builtins:
            self.register(definition, handler)

    @property
    def definitions(self) -> Tuple[CommandDefinition, ...]:
        # 由 GatewayCore 在進入 lane 前處理。
        arguments = (CommandArgument("id", "Approval ID", required=True),)
        return (
            *(definition for definition, _ in self._commands.values()),
            CommandDefinition("approve", "Approve a tool call", arguments),
            CommandDefinition("deny", "Deny a tool call", arguments),
        )

    def register(self, definition: CommandDefinition, handler: CommandHandler) -> None:
        if definition.name in self._commands:
            logger.warning("Command /{} registered more than once, overriding", definition.name)
        self._commands[definition.name] = (definition, handler)

    def unregister(self, name: str, handler: Optional[CommandHandler] = None) -> None:
        current = self._commands.get(name)
        if current is not None and (handler is None or current[1] is handler):
            del self._commands[name]

    def on_reset(self, handler: ResetHandler) -> None:
        self._reset_handlers.append(handler)

    def parse(self, content: str) -> Optional[ParsedCommand]:
        match = _COMMAND_RE.match(content.strip())
        if not match:
            return None
        name = match.group(1).lower()
        args = (match.group(2) or "").strip()
        return ParsedCommand(name=name, args=args)

    async def try_execute(self, request: IncomingRequest) -> Optional[OutgoingResponse]:
        parsed = self.parse(request.content)
        if parsed is None:
            return None

        command = self._commands.get(parsed.name)
        if command is None:
            if request.platform_command:
                return self._response(request, self._unknown_command(parsed.name))
            return None

        content = await command[1](request, parsed.args)
        return self._response(request, content)

    async def _health(self, _request: IncomingRequest, _args: str) -> str:
        return "OK"

    async def _status(self, _request: IncomingRequest, _args: str) -> str:
        status = self._status_service.get_status()
        provider = status.get("provider", {})
        voice = status.get("voice", {})
        plugins = status.get("plugins_loaded", [])
        mcps = status.get("mcp_servers", [])
        lines = [
            "Status",
            f"Uptime: {_format_duration(int(status.get('uptime_seconds') or 0))}",
            f"Active sessions: {status.get('active_sessions', 0)}",
            f"Conversations: {status.get('active_conversations', 0)}",
            f"Model: {provider.get('model') or '-'}",
        ]
        if provider.get("base_url"):
            lines.append(f"Base URL: {provider['base_url']}")
        lines.append(f"Plugins: {', '.join(plugins) if plugins else '-'}")
        lines.append(f"MCP servers: {len(mcps)} configured")
        lines.append(
            "Voice: "
            f"{'enabled' if voice.get('enabled') else 'disabled'}"
            f" (STT: {_yes_no(voice.get('stt_enabled'))}, TTS: {_yes_no(voice.get('tts_enabled'))})"
        )
        return "\n".join(lines)

    async def _tools(self, request: IncomingRequest, _args: str) -> str:
        tools = self._permissions.visible_tools(request, self._plugin_registry.get_all_tools())
        if not tools:
            return "No tools registered."
        lines = [f"Tools: {len(tools)} available"]
        for tool in tools[:20]:
            name = getattr(tool, "name", "<unnamed>")
            description = _single_line(getattr(tool, "description", ""))
            lines.append(f"- {name}: {description}" if description else f"- {name}")
        if len(tools) > 20:
            lines.append(f"...and {len(tools) - 20} more")
        return "\n".join(lines)

    async def _mcps(self, _request: IncomingRequest, _args: str) -> str:
        rows = self._mcp_service.list_all()
        if not rows:
            return "No MCP servers configured."
        lines = [f"MCP servers: {len(rows)} configured"]
        for row in rows[:20]:
            enabled = "enabled" if row.get("enabled", True) else "disabled"
            target = _format_target(row.get("target"))
            suffix = f" → {target}" if target else ""
            lines.append(f"- {row.get('name')}: {row.get('type')} {enabled}{suffix}")
        if len(rows) > 20:
            lines.append(f"...and {len(rows) - 20} more")
        return "\n".join(lines)

    async def _skills(self, _request: IncomingRequest, _args: str) -> str:
        rows = self._skill_service.list()
        if not rows:
            return "No skills installed."
        lines = [f"Skills: {len(rows)} installed"]
        for row in rows[:20]:
            description = _single_line(str(row.get("description") or ""))
            lines.append(f"- {row.get('name')}: {description}" if description else f"- {row.get('name')}")
        if len(rows) > 20:
            lines.append(f"...and {len(rows) - 20} more")
        return "\n".join(lines)

    async def _model(self, _request: IncomingRequest, args: str) -> str:
        model = self._config_service.get("provider.model")
        base_url = self._config_service.get("provider.base_url")
        lines = [f"Current model: {model or '-'}"]
        if base_url:
            lines.append(f"Base URL: {base_url}")
        if args:
            lines.append("Model switching from platform commands is not enabled yet.")
        return "\n".join(lines)

    async def _models(self, _request: IncomingRequest, _args: str) -> str:
        model = self._config_service.get("provider.model")
        return (
            f"Current model: {model or '-'}\n"
            "Provider model discovery is not available yet. "
            "Use the configured provider model name in config or API settings."
        )

    async def _compact(self, request: IncomingRequest, _args: str) -> str:
        try:
            result = await self._compactor.compact(request.conversation_id)
        except CompactTooFewMessagesError as exc:
            return str(exc)
        await request.reply_event(
            Event(
                event=EventName.CONTEXT_COMPACTED,
                data={
                    "before_tokens": result.before_tokens,
                    "after_tokens": result.after_tokens,
                    "summarized_messages": result.summarized_messages,
                },
            )
        )
        return (
            f"Compacted {result.summarized_messages} message(s): {result.before_tokens} → {result.after_tokens} tokens."
        )

    async def _new(self, request: IncomingRequest, _args: str) -> str:
        self._session_manager.delete(request.conversation_id)
        for handler in self._reset_handlers:
            await handler(request.conversation_id)
        return "Started a new context for this chat."

    def _unknown_command(self, name: str) -> str:
        available = ", ".join(f"/{d.name}" for d in self.definitions)
        return f"Unknown command: /{name}\nAvailable commands: {available}"

    @staticmethod
    def _response(request: IncomingRequest, content: str) -> OutgoingResponse:
        return OutgoingResponse(
            request_id=request.request_id,
            conversation_id=request.conversation_id,
            source=request.source,
            content=content,
        )


def _format_duration(seconds: int) -> str:
    if seconds < 60:
        return f"{seconds}s"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m {sec}s"
    hours, minute = divmod(minutes, 60)
    if hours < 24:
        return f"{hours}h {minute}m"
    days, hour = divmod(hours, 24)
    return f"{days}d {hour}h"


def _format_target(target: object) -> str:
    if isinstance(target, list):
        return " ".join(str(p) for p in target[:3])[:80]
    if target is None:
        return ""
    return str(target)[:80]


def _single_line(text: str, limit: int = 100) -> str:
    value = " ".join(text.split())
    if len(value) <= limit:
        return value
    return value[: limit - 1] + "…"


def _yes_no(value: object) -> str:
    return "yes" if value else "no"

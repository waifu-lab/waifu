import time
from collections.abc import Callable, Collection
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING, Any, Optional

from hai.tool import Tool

from waifu.config import PermissionsConfig
from waifu.cron.change import CronChange, can_access_job, resolve_change
from waifu.cron.schedule import utc_now
from waifu.service.approval import ApprovalService, canonical_json, sha256
from waifu.store.repositories.audit import ToolAuditRepository
from waifu_types import ConversationMode, Event, EventName, IncomingRequest, RequestMeta

if TYPE_CHECKING:
    from waifu.store.cron import CronStore

# 交給外部 agent 或遠端控制電腦的工具一律要主人確認；
# 不放在 confirm_tools 預設值，因為既有的 config.toml 已寫死整份清單。
# 截圖、視窗清單、系統資訊、音訊裝置等唯讀 node 工具不在此列。
_ALWAYS_CONFIRM = (
    "assign_worker",
    "node_exec",
    "node_exec__*",
    "node_type_text",
    "node_type_text__*",
    "node_key_*",
    "node_mouse_*",
)
_PLUGIN_PREFIX = "plugin:"


def _matches_any(patterns: Collection[str], name: str) -> bool:
    return any(fnmatchcase(name, pattern) for pattern in patterns)


class PermissionService:
    def __init__(
        self,
        config: PermissionsConfig,
        plugin_tools: Optional[Callable[[str], Collection[str]]] = None,
        cron_store: Optional["CronStore"] = None,
    ) -> None:
        self._config = config
        self._plugin_tools = plugin_tools
        self._cron_store = cron_store

    def is_owner(self, request: IncomingRequest) -> bool:
        identity = f"{request.source}:{request.sender.user_id}"
        return request.metadata.get(RequestMeta.OWNER) is True or identity in self._config.owners

    def user_key(self, request: IncomingRequest) -> str | None:
        """群組一律不使用個人記憶；主人跨平台共用記憶，其他 SESSION 與無穩定身分的請求沒有長期個人記憶。"""
        if request.mode == ConversationMode.group:
            return None
        if self.is_owner(request):
            return "owner"
        if request.mode == ConversationMode.session:
            return None
        if not request.sender.stable:
            return None
        return f"{request.source}:{request.sender.user_id}"

    def visible_tools(self, request: IncomingRequest, tools: list[Tool]) -> list[Tool]:
        return [tool for tool in tools if self.can_use(request, tool.name)]

    def _matches_entry(self, entry: str, name: str) -> bool:
        if entry == name:
            return True
        return (
            entry.startswith(_PLUGIN_PREFIX)
            and self._plugin_tools is not None
            and name in self._plugin_tools(entry[len(_PLUGIN_PREFIX) :])
        )

    def can_use(self, request: IncomingRequest, name: str) -> bool:
        if self.is_owner(request) or name in self._config.public_tools:
            return True
        allowed = False
        for entry in self._config.source_tools.get(request.source, ()):
            if entry.startswith("-"):
                if self._matches_entry(entry[1:], name):
                    return False
            elif self._matches_entry(entry, name):
                allowed = True
        return allowed

    def _cron_change(self, arguments: dict[str, Any], request: Optional[IncomingRequest]) -> Optional[CronChange]:
        if self._cron_store is None:
            return None
        try:
            return resolve_change(
                self._cron_store,
                arguments,
                can_access=lambda job: request is None or can_access_job(job, request, is_owner=self.is_owner(request)),
                now=utc_now(),
            )
        except ValueError:
            return None  # list、無效參數或無權操作：不會變更任何工作，由工具以同一份解析回報錯誤

    def requires_confirmation(
        self, name: str, arguments: Optional[dict[str, Any]] = None, request: Optional[IncomingRequest] = None
    ) -> bool:
        if _matches_any(_ALWAYS_CONFIRM, name) or _matches_any(self._config.confirm_tools, name):
            return True
        if name == "cron" and arguments is not None:
            change = self._cron_change(arguments, request)
            return change is not None and change.requires_confirmation
        return False

    def confirmation_arguments(
        self, name: str, arguments: dict[str, Any], request: Optional[IncomingRequest] = None
    ) -> dict[str, Any]:
        """Build the payload shown to the owner and bound to Approval.action_hash."""
        change = self._cron_change(arguments, request) if name == "cron" else None
        return arguments if change is None else change.content


ToolProvider = Callable[[IncomingRequest, list[Tool]], list[Tool]]


class ToolCallService:
    def __init__(
        self,
        permissions: PermissionService,
        approvals: ApprovalService,
        audit: ToolAuditRepository,
        tool_providers: Optional[list[ToolProvider]] = None,
    ) -> None:
        self._permissions = permissions
        self._approvals = approvals
        self._audit = audit
        self._tool_providers: list[ToolProvider] = list(tool_providers or ())

    def tools_for(self, request: IncomingRequest, tools: list[Tool]) -> list[Tool]:
        wrapped = [self._wrap(request, tool) for tool in self._permissions.visible_tools(request, tools)]
        for provider in self._tool_providers:
            provided = provider(request, list(wrapped))
            wrapped.extend(self._wrap(request, tool) for tool in self._permissions.visible_tools(request, provided))
        return wrapped

    def _wrap(self, request: IncomingRequest, tool: Tool) -> Tool:
        async def invoke(**arguments: Any) -> Any:
            return await self.invoke(request, tool, arguments)

        return Tool(name=tool.name, description=tool.description, parameters=tool.parameters, func=invoke)

    async def invoke(self, request: IncomingRequest, tool: Tool, arguments: dict) -> Any:
        started = time.monotonic()
        encoded = canonical_json(arguments)
        approval = None
        decision = "allowed"
        error = False
        try:
            # waifu-node 會直接以名稱呼叫工具，不經過 tools_for 的過濾
            if not self._permissions.can_use(request, tool.name):
                decision = "rejected"
                raise PermissionError(f"Tool not available: {tool.name}")
            if self._permissions.requires_confirmation(tool.name, arguments, request):
                confirm_args = self._permissions.confirmation_arguments(tool.name, arguments, request)
                approval = self._approvals.create(request.conversation_id, tool.name, confirm_args)
                decision = "rejected"
                await approval.wait(request)
                decision = approval.status
                if decision == "rejected":
                    return f"[denied] {tool.name}"
                if decision == "expired":
                    return f"[expired] {tool.name}"
                # 等待期間其他呼叫可能改了目標；從這裡到寫入之間沒有 await，核對後不會再變
                if self._permissions.confirmation_arguments(tool.name, arguments, request) != confirm_args:
                    decision = "rejected"
                    return f"[denied] {tool.name}: 確認期間內容已變更，請重新確認"

            try:
                return await tool.invoke(encoded)
            except Exception:
                error = True
                raise
        finally:
            self._audit.record(
                request_id=request.request_id,
                conversation_id=request.conversation_id,
                tool=tool.name,
                args_sha256=sha256(encoded),
                decision=decision,
                approval_id=approval.id if approval else None,
                latency_ms=int((time.monotonic() - started) * 1000),
                error=error,
            )
            if approval:
                await request.reply_event(
                    Event(event=EventName.APPROVAL_RESOLVED, data={"id": approval.id, "status": approval.status})
                )

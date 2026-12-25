import asyncio
from functools import partial
from typing import Any, Awaitable, Callable, Dict, List, Optional

from waifu.logger import logger
from waifu.service.approval import ApprovalConflict, ApprovalService
from waifu.service.permission import PermissionService
from waifu_types import BaseGatewayAdapter, CommandCatalog, IncomingRequest, OutgoingResponse, ReplyFn, ResponseError

from .lane import LaneManager
from .session import SessionManager

_DispatchHandler = Callable[[IncomingRequest], Awaitable[OutgoingResponse]]


class GatewayCore:
    """實作 waifu_types.GatewayProtocol"""

    def __init__(
        self,
        permissions: PermissionService,
        approvals: ApprovalService,
        session_ttl: int = 3600,
        lane_max_queue: int = 10,
        *,
        session_manager: SessionManager | None = None,
        command_service: CommandCatalog | None = None,
        dispatch_handler: _DispatchHandler | None = None,
    ):
        self._permissions = permissions
        self._approvals = approvals
        self._paused = False
        self._resume_callbacks: List[Callable[[], None]] = []
        self._adapters: List[BaseGatewayAdapter] = []
        self._session_manager = session_manager or SessionManager(ttl=session_ttl)
        self._lane_manager = LaneManager(max_queue_size=lane_max_queue)
        self._dispatch_handler = dispatch_handler
        self._command_service = command_service
        self._started: bool = False
        self._capabilities: Dict[str, Any] = {}

    def mount(self, adapter: BaseGatewayAdapter) -> "GatewayCore":
        self._adapters.append(adapter)
        return self

    async def mount_adapter(self, adapter: BaseGatewayAdapter) -> None:
        self._adapters.append(adapter)
        if self._started:
            await adapter.start(self)

    async def unmount_adapter(self, adapter: BaseGatewayAdapter) -> None:
        self._adapters.remove(adapter)
        if self._started:
            await adapter.stop()

    @property
    def command_service(self) -> Optional[CommandCatalog]:
        return self._command_service

    @property
    def capabilities(self) -> Dict[str, Any]:
        return self._capabilities

    async def dispatch(self, request: IncomingRequest) -> None:
        """將請求放入對應 conversation 的 Lane，確保串行執行；結果透過 reply_fn 回傳"""
        fut = await self._enqueue(request, self._dispatch_handler)
        fut.add_done_callback(_consume_result)

    async def dispatch_and_wait(
        self, request: IncomingRequest, *, handler: _DispatchHandler | None = None
    ) -> OutgoingResponse:
        """同 dispatch，但等待並回傳最終回應（cron / heartbeat / SDK 使用）"""
        future = await self._enqueue(request, handler or self._dispatch_handler)
        try:
            return await future
        except asyncio.CancelledError:
            # 等待者取消時，佇列中的 future 已取消；執行中的工作只中斷同一個請求。
            await self._lane_manager.interrupt(request.conversation_id, target=request)
            raise

    async def interrupt(self, conversation_id: str) -> Optional[IncomingRequest]:
        """中斷該對話正在處理的請求（LLM 生成 / TTS 合成），回傳被中斷的請求；沒有則為 None"""
        return await self._lane_manager.interrupt(conversation_id)

    @property
    def paused(self) -> bool:
        return self._paused

    async def pause(self) -> None:
        self._paused = True
        await self._lane_manager.interrupt_all()

    def resume(self) -> None:
        self._paused = False
        for callback in self._resume_callbacks:
            callback()

    def on_resume(self, callback: Callable[[], None]) -> None:
        """註冊恢復運作時要呼叫的函式"""
        self._resume_callbacks.append(callback)

    def _approval_command(self, request: IncomingRequest) -> str | None:
        parts = request.content.split(maxsplit=1)
        if not parts:
            return None
        command = parts[0].partition("@")[0].lower()
        if command not in ("/approve", "/deny"):
            return None
        if not self._permissions.is_owner(request):
            return "只有主人可以核准或拒絕工具呼叫"
        if len(parts) == 1:
            return f"用法：{command} <id>"
        approval_id = parts[1].strip()
        try:
            approval = self._approvals.decide_by_id(approval_id, command == "/approve")
        except KeyError:
            return f"找不到確認請求 {approval_id}"
        except ApprovalConflict as exc:
            return str(exc)
        return f"{approval.tool} {approval.id}: {approval.status}"

    async def _enqueue(
        self, request: IncomingRequest, handler: _DispatchHandler | None
    ) -> "asyncio.Future[OutgoingResponse]":
        content = "目前暫停中" if self._paused else self._approval_command(request)
        if content is not None:
            error = ResponseError.PAUSED if self._paused else None
            response = await self._reply_direct(request, content, error=error)
            future = asyncio.get_running_loop().create_future()
            future.set_result(response)
            return future
        lane = self._lane_manager.get_or_create(request.conversation_id)
        return await lane.enqueue(request, partial(self._handle_request, handler=handler))

    async def _reply_direct(
        self, request: IncomingRequest, content: str, *, error: Optional[str] = None
    ) -> OutgoingResponse:
        response = OutgoingResponse(
            request_id=request.request_id,
            conversation_id=request.conversation_id,
            source=request.source,
            content=content,
            error=error,
        )
        await request.reply(response)
        return response

    async def start(self) -> None:
        """啟動所有掛載的 Adapter"""
        self._started = True
        await asyncio.gather(*[adapter.start(self) for adapter in self._adapters])

    async def stop(self) -> None:
        self._started = False
        for adapter in self._adapters:
            try:
                await adapter.stop()
            except Exception:
                logger.exception("GatewayCore: error stopping adapter {}", adapter.name)

    @property
    def session_manager(self) -> SessionManager:
        return self._session_manager

    @property
    def adapters(self) -> List[BaseGatewayAdapter]:
        return list(self._adapters)

    def proactive_reply_fn(self, request: IncomingRequest) -> Optional[ReplyFn]:
        for adapter in self._adapters:
            if adapter.name == request.source:
                return adapter.proactive_reply_fn(request)
        return None

    async def _handle_request(self, request: IncomingRequest, *, handler: _DispatchHandler | None) -> OutgoingResponse:
        # 暫停前已在佇列中等候的請求
        if self._paused:
            return await self._reply_direct(request, "目前暫停中", error=ResponseError.PAUSED)
        if handler is None:
            raise RuntimeError(f"GatewayCore: no dispatch_handler set, dropping request {request.request_id}")
        try:
            response = await handler(request)
        except Exception:
            # 讓 fire-and-forget 的客戶端（WS / Discord）收到結束回覆；例外照常往上丟給 Lane 記錄與 dispatch_and_wait
            await self._reply_direct(request, "系統發生錯誤，請稍後再試", error=ResponseError.UNKNOWN)
            raise
        try:
            await request.reply(response)
        except Exception:
            logger.exception("GatewayCore: failed to deliver response for request {}", request.request_id)
        return response


def _consume_result(fut: "asyncio.Future[OutgoingResponse]") -> None:
    # 錯誤已由 Lane 記錄；取出 exception 避免 "exception was never retrieved"
    if not fut.cancelled():
        fut.exception()

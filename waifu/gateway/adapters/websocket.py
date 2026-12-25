import base64
import uuid
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, cast

from waifu.logger import logger
from waifu.service.approval import ApprovalConflict, ApprovalService
from waifu_types import (
    Attachment,
    BaseGatewayAdapter,
    ConversationMode,
    Event,
    EventName,
    Feature,
    GatewayProtocol,
    IncomingRequest,
    OutgoingResponse,
    ReplyFn,
    RequestMeta,
    Sender,
    ServiceProvider,
    SessionMeta,
)

if TYPE_CHECKING:
    from fastapi.websockets import WebSocket
    from starlette.datastructures import Address

    from waifu.card import ActiveCharacter
    from waifu.cron import CronScheduler
    from waifu.heartbeat.manager import HeartbeatManager
    from waifu.voice.service import VoiceService


class WebSocketAdapter(BaseGatewayAdapter):
    """
    FastAPI WebSocket Adapter — SESSION 模式

    支援以下輸入訊息：
      { type: "chat",  conversation_id?, request_id?, content, attachments?: [...], live2d?, need_lipsync? }
      { type: "voice", conversation_id?, request_id?, audio: "<b64>", format: "webm" }
      { type: "event", name: "<event_name>", data: {...} }   ← heartbeat 觸發
      { type: "live2dsync", expressions: [...] }
      { type: "approval", id, approve, action_hash }
      { type: "stop",  conversation_id? }                    ← 中斷進行中的回覆，回 { type: "stopped", request_id }

    voice 訊息會先呼叫 VoiceService.transcribe() 轉為文字，再以正常 chat 流程處理。
    event 訊息路由到 HeartbeatManager，由各 handler 決定如何回應。
    """

    name = "websocket"

    @classmethod
    def default_gateway_config(cls) -> dict[str, object]:
        return {"enabled": True}

    @classmethod
    def from_gateway_config(cls, _config: dict[str, object], **deps: object) -> "WebSocketAdapter | None":
        del deps
        # Cannot disable
        return cls()

    def __init__(
        self,
        voice_service: Optional["VoiceService"] = None,
        path: str = "/ws",
    ) -> None:
        self._core: Optional[GatewayProtocol] = None
        self._voice: Optional["VoiceService"] = voice_service
        self._heartbeat: Optional["HeartbeatManager"] = None
        self._approvals: ApprovalService
        self._active_character: "ActiveCharacter"
        self._cron: "CronScheduler"
        self._connections: Dict[str, "WebSocket"] = {}  # session_token → websocket，依使用者活動由舊到新排列
        self._path = path

    def on_mount(self, services: ServiceProvider) -> None:
        from waifu.card import ActiveCharacter
        from waifu.cron import CronScheduler
        from waifu.heartbeat.manager import HeartbeatManager
        from waifu.voice.service import VoiceService

        self._heartbeat = services.get(HeartbeatManager)
        self._approvals = cast(ApprovalService, services.get(ApprovalService))
        self._active_character = cast(ActiveCharacter, services.get(ActiveCharacter))
        self._cron = cast(CronScheduler, services.get(CronScheduler))
        if self._voice is None:
            self._voice = services.get(VoiceService)

    def routers(self) -> List[Any]:
        from waifu.gateway.adapters.websocket_routes import make_ws_router

        return [make_ws_router(self, self._path)]

    async def start(self, core: GatewayProtocol) -> None:
        self._core = core

    def proactive_reply_fn(self, request: IncomingRequest) -> Optional[ReplyFn]:
        user_id = request.sender.user_id
        if not user_id.startswith("ws:"):
            return None
        websocket = self._connections.get(user_id[3:])
        if websocket is None and request.metadata.get(RequestMeta.OWNER) is True:
            # 重連後 session token 會換新：主人的訊息改送最近活動的主人連線
            websocket = next((ws for ws in reversed(self._connections.values()) if _is_owner(ws)), None)
        if websocket is None:
            return None
        return _make_heartbeat_reply_fn(websocket, self._active_character.name or "Assistant")

    async def handle(self, websocket: "WebSocket") -> None:
        await websocket.accept()
        session_token = str(uuid.uuid4())
        self._connections[session_token] = websocket

        capabilities = self._core.capabilities if self._core is not None else {}
        await websocket.send_json({"type": "connected", "session_token": session_token, **capabilities})
        if _is_owner(websocket):
            self._cron.notify_owner_online(self.name)

        try:
            while True:
                data: Dict[str, Any] = await websocket.receive_json()
                msg_type: str = data.get("type", "")
                if _is_user_activity(data):
                    self._connections[session_token] = self._connections.pop(session_token)

                if msg_type == "live2dsync":
                    await self._handle_live2dsync(websocket, session_token, data)
                elif msg_type == "event":
                    self._handle_heartbeat_event(websocket, session_token, data)
                elif msg_type in ("chat", "voice"):
                    await self._handle_chat(websocket, session_token, data, msg_type)
                elif msg_type == "approval":
                    await self._handle_approval(websocket, data)
                elif msg_type == "stop":
                    await self._handle_stop(websocket, session_token, data)

        except Exception:
            logger.debug("WebSocket connection closed: {}", session_token)
        finally:
            self._connections.pop(session_token, None)

    async def _handle_approval(self, websocket: "WebSocket", data: dict) -> None:
        if not _is_owner(websocket):
            await websocket.send_json({"type": "error", "id": data["id"], "content": "Owner required"})
            return
        try:
            self._approvals.decide(data["id"], data["approve"], data["action_hash"])
        except KeyError:
            await websocket.send_json({"type": "error", "id": data["id"], "content": "Unknown approval"})
        except ApprovalConflict as exc:
            await websocket.send_json({"type": "error", "id": data["id"], "content": str(exc)})

    def _connection_expressions(self, session_token: str) -> tuple[bool, list[str]]:
        if self._core is None:
            return False, []
        ws_session = self._core.session_manager.get_or_create(session_token)
        ws_session.touch()
        if SessionMeta.LIVE2D_EXPRESSIONS not in ws_session.metadata:
            return False, []
        return True, list(ws_session.metadata[SessionMeta.LIVE2D_EXPRESSIONS])

    async def _handle_live2dsync(self, websocket: "WebSocket", session_token: str, data: Dict[str, Any]) -> None:
        expressions: list = data.get("expressions", [])
        if self._core is not None:
            session = self._core.session_manager.get_or_create(session_token)
            session.metadata[SessionMeta.LIVE2D_EXPRESSIONS] = expressions
            session.touch()
            logger.debug("live2dsync: stored {} expressions for session {}", len(expressions), session_token)
        await websocket.send_json({"type": "live2dsync_ack", "count": len(expressions)})

    def _handle_heartbeat_event(self, websocket: "WebSocket", session_token: str, data: Dict[str, Any]) -> None:
        if self._heartbeat is None:
            return
        event_name: str = data.get("name", "")
        event_data: dict = data.get("data", {})
        has_exprs, exprs = self._connection_expressions(session_token)
        if has_exprs and exprs:
            event_data = {**event_data, SessionMeta.LIVE2D_EXPRESSIONS: exprs}
        conversation_id: str = data.get("conversation_id") or session_token
        reply_fn = _make_heartbeat_reply_fn(websocket, self._active_character.name or "Assistant")
        self._heartbeat.start(event_name, event_data, session_token, conversation_id, reply_fn)

    async def _handle_chat(
        self, websocket: "WebSocket", session_token: str, data: Dict[str, Any], msg_type: str
    ) -> None:
        request_id: str = data.get("request_id", str(uuid.uuid4()))
        conversation_id: str = data.get("conversation_id") or session_token

        content = await self._resolve_content(websocket, session_token, request_id, data, msg_type)
        if content is None:
            return

        attachments = _parse_attachments(data)
        if attachments:
            logger.debug(
                "WebSocket attachments: {}",
                [
                    {"filename": a.filename, "content_type": a.content_type, "data_len": len(a.data), "url": a.url}
                    for a in attachments
                ],
            )

        metadata: Dict[str, Any] = {RequestMeta.OWNER: _is_owner(websocket)}
        if "greeting" in data:
            metadata[RequestMeta.GREETING] = data["greeting"]
        has_exprs, exprs = self._connection_expressions(session_token)
        if has_exprs:
            metadata[SessionMeta.LIVE2D_EXPRESSIONS] = exprs

        request = IncomingRequest(
            request_id=request_id,
            conversation_id=conversation_id,
            mode=ConversationMode.session,
            sender=Sender(user_id=f"ws:{session_token}", display_name="User"),
            source=self.name,
            metadata=metadata,
            content=content,
            attachments=attachments,
            features=_parse_features(data),
            reply_fn=_make_ws_reply_fn(websocket, request_id),
        )

        if self._core is not None:
            await self._core.dispatch(request)

    async def _handle_stop(self, websocket: "WebSocket", session_token: str, data: Dict[str, Any]) -> None:
        """中斷進行中的回覆；被中斷的請求不會再送 chunk / event / done，之後一定會收到 stopped"""
        conversation_id: str = data.get("conversation_id") or session_token
        heartbeat = self._heartbeat.interrupt(session_token) if self._heartbeat is not None else None
        interrupted = await self._core.interrupt(conversation_id) if self._core is not None else None
        heartbeat_id = await heartbeat if heartbeat is not None else None
        request_id = interrupted.request_id if interrupted is not None else heartbeat_id
        logger.debug("WebSocket stop: conv={} interrupted={}", conversation_id, request_id)
        await websocket.send_json({"type": "stopped", "request_id": request_id})

    async def _resolve_content(
        self,
        websocket: "WebSocket",
        session_token: str,
        request_id: str,
        data: Dict[str, Any],
        msg_type: str,
    ) -> Optional[str]:
        if msg_type != "voice":
            return data.get("content", "")
        if self._voice is None or not self._voice.has_stt:
            logger.debug("voice message received but STT not configured, ignored")
            return None
        try:
            audio_bytes = base64.b64decode(data.get("audio", ""))
            content = await self._voice.transcribe(audio_bytes, format=data.get("format", "webm"))
            logger.debug("STT transcription result: {!r}", content)
            if not content.strip():
                logger.debug("STT returned empty content, ignoring")
                return None
            await websocket.send_json({"type": "transcript", "request_id": request_id, "content": content})
            return content
        except Exception:
            logger.exception("STT transcription failed for session {}", session_token)
            return None


def _is_owner(websocket: "WebSocket") -> bool:
    """本機連線視為主人"""
    return cast("Address", websocket.client).host in ("127.0.0.1", "::1")


def _is_user_activity(data: Dict[str, Any]) -> bool:
    """live2dsync 與 idle 是客戶端自動送出的，不代表使用者正在使用這個連線"""
    return data.get("type") != "live2dsync" and data.get("name") != EventName.IDLE


def _parse_features(data: Dict[str, Any]) -> Set[str]:
    """wire format：features: [...]，或舊版布林欄位 live2d / need_lipsync"""
    features = {str(f) for f in data.get("features") or []}
    if data.get("live2d"):
        features.add(Feature.LIVE2D)
    if data.get("need_lipsync"):
        features.add(Feature.LIPSYNC)
    return features


def _parse_attachments(data: Dict[str, Any]) -> list[Attachment]:
    attachments: list[Attachment] = []
    for raw in data.get("attachments", []):
        try:
            raw_data = base64.b64decode(raw.get("data", "")) if raw.get("data") else b""
            attachments.append(
                Attachment(
                    filename=raw.get("filename", ""),
                    content_type=raw.get("content_type", "application/octet-stream"),
                    data=raw_data,
                    url=raw.get("url") or None,
                )
            )
        except Exception:
            logger.warning("Failed to parse attachment in WebSocket message, skipping")
    return attachments


def _event_frame(event: Event) -> Dict[str, Any]:
    return {"type": "event", **event.model_dump()}


def _make_heartbeat_reply_fn(websocket: "WebSocket", name: str = "Assistant") -> ReplyFn:
    """由語音或字幕逐句顯示文字，沒有分段事件時才送完整 dialogue。"""
    has_segments = False

    async def send_event(event: Event) -> None:
        nonlocal has_segments
        frame = _event_frame(event)
        if event.event in (EventName.AUDIO, EventName.SUBTITLE):
            frame["data"]["dialogue_name"] = name
            has_segments = True
        await websocket.send_json(frame)

    async def reply_fn(
        response: Optional[OutgoingResponse] = None,
        *,
        chunk: Optional[str] = None,
        event: Optional[Event] = None,
    ) -> None:
        del chunk
        if event is not None:
            await send_event(event)
        elif response is not None:
            for ev in response.events:
                await send_event(ev)
            if response.content and not has_segments:
                await send_event(Event(event=EventName.DIALOGUE, data={"name": name, "text": response.content}))

    return reply_fn


def _make_ws_reply_fn(websocket: "WebSocket", request_id: str) -> ReplyFn:
    async def reply_fn(
        response: Optional[OutgoingResponse] = None,
        *,
        chunk: Optional[str] = None,
        event: Optional[Event] = None,
    ) -> None:
        if chunk is not None:
            await websocket.send_json({"type": "chunk", "request_id": request_id, "content": chunk})
        elif event is not None:
            await websocket.send_json(_event_frame(event))
        elif response is not None:
            for ev in response.events:
                await websocket.send_json(_event_frame(ev))
            await websocket.send_json({"type": "done", "request_id": response.request_id, "content": response.content})

    return reply_fn

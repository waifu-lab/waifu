import time
import uuid
from http import HTTPStatus
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Optional

import httpx

from waifu.gateway.adapters._stream import (
    AMBIGUOUS,
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_RETRY_DELAY,
    DEFINITE_PERMANENT,
    DEFINITE_RETRYABLE,
    ErrorKind,
    make_chunked_reply_fn,
)
from waifu.gateway.batcher import BufferedGroupMessage
from waifu.logger import logger
from waifu_types import (
    Attachment,
    BaseGatewayAdapter,
    ConversationMode,
    GatewayProtocol,
    IncomingRequest,
    ReplyFn,
    Sender,
    ServiceProvider,
)

if TYPE_CHECKING:
    from waifu.gateway.batcher import GroupBatcher


class TelegramAdapter(BaseGatewayAdapter):
    """
    Telegram Adapter — 支援 DIRECT（私聊）和 GROUP（群組）模式

    DIRECT：私聊，任何訊息都觸發
    GROUP ：群組，僅 @mention bot 或 /shuvi 指令時觸發

    streaming：連續 edit 同一則訊息模擬串流輸出

    用法：
        adapter = TelegramAdapter(token="BOT_TOKEN")
        waifu.mount(adapter)
        await waifu.start()
    """

    name = "telegram"

    @classmethod
    def default_gateway_config(cls) -> dict[str, object]:
        return {
            "enabled": False,
            "token": "",
            "trigger_command": "shuvi",
            "stream_edit": True,
            "group_sessions_per_user": True,
        }

    @classmethod
    def build_gateway_status(cls, config: dict[str, object]) -> dict[str, object]:
        return {
            "name": cls.name,
            "enabled": bool(config.get("enabled", False)),
            "configured": bool(config.get("token")),
        }

    @classmethod
    def from_gateway_config(cls, config: dict[str, object], **deps: object) -> "TelegramAdapter | None":
        del deps
        if not bool(config.get("enabled", False)):
            return None
        token = str(config.get("token", "") or "")
        if not token:
            return None
        return cls(
            token=token,
            trigger_command=str(config.get("trigger_command", "shuvi") or "shuvi"),
            stream_edit=bool(config.get("stream_edit", True)),
            group_sessions_per_user=bool(config.get("group_sessions_per_user", True)),
        )

    def __init__(
        self,
        token: str,
        trigger_command: str = "shuvi",
        stream_edit: bool = True,
        group_sessions_per_user: bool = True,
    ) -> None:
        try:
            import telegram  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "python-telegram-bot is required. Run uv tool install --upgrade 'waifucore[telegram]' "
                "or uv sync --extra telegram for development."
            ) from e

        self._token = token
        self._trigger_command = trigger_command
        self._stream_edit = stream_edit
        self._group_sessions_per_user = group_sessions_per_user
        self._core: Optional[GatewayProtocol] = None
        self._app: Optional[Any] = None
        self._bot_username: Optional[str] = None
        self._batcher: Optional["GroupBatcher"] = None
        self._chats: dict[str, Any] = {}

    def on_mount(self, services: ServiceProvider) -> None:
        from waifu.gateway.batcher import GroupBatcher

        self._batcher = services.get(GroupBatcher)

    def proactive_reply_fn(self, request: IncomingRequest) -> Optional[ReplyFn]:
        chat = self._chats.get(request.conversation_id)
        if chat is None:
            return None
        return _make_telegram_sender_reply_fn(chat.send_message, stream_edit=self._stream_edit)

    async def _handle_message(self, msg: Any, context: Any, *, platform_command: bool = False) -> None:
        chat = msg.chat
        user = msg.from_user
        text: str = msg.text or ""
        if user is None:
            return

        sender = Sender(
            user_id=f"telegram:user:{user.id}",
            display_name=user.full_name,
        )
        stream_edit = self._stream_edit and not platform_command
        reply_fn = _make_telegram_reply_fn(msg, stream_edit=stream_edit)
        attachments = await _telegram_attachments(msg, context)

        if chat.type == "private":
            mode = ConversationMode.direct
            conversation_id = f"telegram:chat:{chat.id}"
        else:
            mode = ConversationMode.group
            conversation_id = _telegram_group_conversation_id(
                chat.id,
                user.id,
                group_sessions_per_user=self._group_sessions_per_user,
            )
            bot_username = self._bot_username or ""
            mentioned = bool(bot_username and f"@{bot_username}" in text)
            triggered = text.startswith(f"/{self._trigger_command}")
            reply_to = getattr(msg, "reply_to_message", None)
            reply_user = getattr(reply_to, "from_user", None)
            is_reply_to_bot = bool(bot_username and getattr(reply_user, "username", None) == bot_username)
            direct_trigger = platform_command or mentioned or triggered or is_reply_to_bot
            if self._batcher is None:
                if not direct_trigger:
                    return
            else:
                routed = self._batcher.handle_group(
                    BufferedGroupMessage(
                        conversation_id=conversation_id,
                        source=self.name,
                        sender=sender,
                        content=text,
                        reply_fn=reply_fn,
                        attachments=attachments,
                    ),
                    direct_trigger=direct_trigger,
                    allow_prefix=not platform_command,
                )
                if routed is None:
                    return
                text = routed

        self._chats[conversation_id] = chat
        request = IncomingRequest(
            request_id=str(uuid.uuid4()),
            conversation_id=conversation_id,
            mode=mode,
            sender=sender,
            source=self.name,
            content=text,
            attachments=attachments,
            platform_command=_telegram_command_name(text) if platform_command else None,
            reply_fn=reply_fn,
        )
        if self._core is not None:
            await self._core.dispatch(request)

    async def start(self, core: GatewayProtocol) -> None:  # noqa: C901
        import asyncio

        from telegram import BotCommand, Update
        from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters

        self._core = core
        app = ApplicationBuilder().token(self._token).build()
        self._app = app

        adapter = self
        command_service = core.command_service

        async def dispatch_update(update: Update, context: Any, *, platform_command: bool = False) -> None:
            if not isinstance(update, Update) or update.message is None:
                return
            await adapter._handle_message(update.message, context, platform_command=platform_command)

        async def on_message(update: Update, context: Any) -> None:
            await dispatch_update(update, context)

        async def on_platform_command(update: Update, context: Any) -> None:
            await dispatch_update(update, context, platform_command=True)

        if command_service is not None:
            for definition in command_service.definitions:
                app.add_handler(CommandHandler(definition.name, on_platform_command), group=0)

        app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_message), group=1)
        app.add_handler(CommandHandler(self._trigger_command, on_message), group=1)
        app.add_handler(MessageHandler(filters.PHOTO, on_message), group=1)
        app.add_handler(MessageHandler(filters.Document.IMAGE, on_message), group=1)

        async def _run() -> None:
            await app.initialize()
            me = await app.bot.get_me()
            adapter._bot_username = me.username
            if command_service is not None:
                await app.bot.set_my_commands(
                    [BotCommand(d.name, d.description[:256]) for d in command_service.definitions]
                )
            logger.info("Telegram adapter ready: @{}", me.username)
            await app.start()
            if app.updater is not None:
                await app.updater.start_polling()

        asyncio.create_task(_run())

    async def stop(self) -> None:
        if self._app is not None:
            await self._app.updater.stop()
            await self._app.stop()
            await self._app.shutdown()


async def _telegram_attachments(msg: Any, context: Any) -> list[Attachment]:
    attachments: list[Attachment] = []
    try:
        if msg.photo:
            largest = msg.photo[-1]
            tg_file = await context.bot.get_file(largest.file_id)
            data = bytes(await tg_file.download_as_bytearray())
            attachments.append(Attachment(filename="photo.jpg", content_type="image/jpeg", data=data))
        elif msg.document and msg.document.mime_type and msg.document.mime_type.startswith("image/"):
            tg_file = await context.bot.get_file(msg.document.file_id)
            data = bytes(await tg_file.download_as_bytearray())
            attachments.append(
                Attachment(
                    filename=msg.document.file_name or "document",
                    content_type=msg.document.mime_type,
                    data=data,
                )
            )
    except Exception:
        logger.warning("Failed to download Telegram attachment, skipping")
    return attachments


def _telegram_command_name(text: str) -> str:
    command = (text.strip().split(maxsplit=1)[0] if text.strip() else "").lstrip("/")
    return command.split("@", 1)[0].lower()


def _telegram_group_conversation_id(chat_id: object, user_id: object, *, group_sessions_per_user: bool) -> str:
    base = f"telegram:group:{chat_id}"
    if group_sessions_per_user:
        return f"{base}:user:{user_id}"
    return base


# Telegram Bot API sendMessage / editMessageText 上限為 4096 字元
# （Unicode code points，對應 telegram.constants.MessageLimit.MAX_TEXT_LENGTH）
_TELEGRAM_MAX_MESSAGE_LENGTH = 4096
_TELEGRAM_STREAM_INTERVAL = 1.5


def _classify_httpx_error(exc: httpx.HTTPError) -> ErrorKind:
    if isinstance(exc, (httpx.ConnectTimeout, httpx.PoolTimeout, httpx.ConnectError, httpx.ProxyError)):
        return DEFINITE_RETRYABLE
    return AMBIGUOUS


def _classify_telegram_error(exc: BaseException) -> Optional[ErrorKind]:
    from telegram import error

    if isinstance(exc, httpx.HTTPError):
        return _classify_httpx_error(exc)
    if isinstance(exc, error.RetryAfter):
        return DEFINITE_RETRYABLE
    if isinstance(exc, (error.BadRequest, error.Forbidden, error.InvalidToken, error.ChatMigrated, error.Conflict)):
        return DEFINITE_PERMANENT
    if isinstance(exc, error.NetworkError):  # 包含 TimedOut
        # python-telegram-bot 把 httpx 例外包成 TimedOut / NetworkError，依 __cause__ 區分是否已送出
        if isinstance(exc.__cause__, httpx.HTTPError):
            return _classify_httpx_error(exc.__cause__)
        # HTTP 狀態碼沒有保留在例外上，504 只能從訊息辨認
        if isinstance(exc, error.TimedOut) or HTTPStatus.GATEWAY_TIMEOUT.phrase.lower() in str(exc).lower():
            return AMBIGUOUS
    return None


async def _edit_message(message: Any, text: str) -> None:
    from telegram.error import BadRequest

    try:
        await message.edit_text(text)
    except BadRequest as exc:
        # 上一次編輯逾時但其實已生效：內容已是目標文字，視為成功
        if "message is not modified" not in str(exc).lower():
            raise


def _make_telegram_reply_fn(message: Any, stream_edit: bool = True) -> ReplyFn:
    return _make_telegram_sender_reply_fn(message.reply_text, stream_edit=stream_edit)


def _make_telegram_sender_reply_fn(
    send_fn: Any,
    stream_edit: bool = True,
    *,
    edit_interval: float = _TELEGRAM_STREAM_INTERVAL,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    retry_delay: float = DEFAULT_RETRY_DELAY,
    clock: Callable[[], float] = time.monotonic,
    sleep: Optional[Callable[[float], Awaitable[Any]]] = None,
) -> ReplyFn:
    """建立綁定到此 Telegram 發送函式的 reply_fn

    stream_edit=True：每隔 edit_interval 秒 edit 一次訊息模擬串流，超過上限換新訊息；
                      最終 response 時強制更新為完整內容。
    stream_edit=False：等最終 response 再依上限分段送出
    """
    return make_chunked_reply_fn(
        lambda text, _nonce: send_fn(text),  # Telegram Bot API 沒有去重參數
        _edit_message,
        limit=_TELEGRAM_MAX_MESSAGE_LENGTH,
        platform="telegram",
        classify=_classify_telegram_error,
        stream_edit=stream_edit,
        edit_interval=edit_interval,
        max_attempts=max_attempts,
        retry_delay=retry_delay,
        clock=clock,
        sleep=sleep,
    )

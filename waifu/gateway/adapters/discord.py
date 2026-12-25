import inspect
import time
import uuid
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Optional

from waifu.gateway.adapters._stream import (
    AMBIGUOUS,
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_RETRY_DELAY,
    DEFINITE_PERMANENT,
    DEFINITE_RETRYABLE,
    ErrorKind,
    apply_stream_reset,
    approval_message,
    call_with_retry,
    make_chunked_reply_fn,
    split_message,
)
from waifu.gateway.batcher import BufferedGroupMessage
from waifu.logger import logger
from waifu_types import (
    Attachment,
    BaseGatewayAdapter,
    CommandDefinition,
    ConversationMode,
    DeliveryError,
    Event,
    EventName,
    GatewayProtocol,
    IncomingRequest,
    OutgoingResponse,
    ReplyFn,
    Sender,
    ServiceProvider,
)

if TYPE_CHECKING:
    from waifu.gateway.batcher import GroupBatcher


class DiscordAdapter(BaseGatewayAdapter):
    """
    Discord Adapter — 支援 DIRECT（DM）和 GROUP（伺服器頻道）模式

    DIRECT：私訊，任何訊息都觸發
    GROUP ：伺服器頻道，僅 @mention 或回覆 bot 訊息時觸發

    streaming：連續 edit 同一則訊息模擬串流輸出

    用法：
        adapter = DiscordAdapter(token="BOT_TOKEN")
        waifu.mount(adapter)
        await waifu.start()   # 內部呼叫 adapter.start()，啟動 discord client
    """

    name = "discord"

    @classmethod
    def default_gateway_config(cls) -> dict[str, object]:
        return {
            "enabled": False,
            "token": "",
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
    def from_gateway_config(cls, config: dict[str, object], **deps: object) -> "DiscordAdapter | None":
        del deps
        if not bool(config.get("enabled", False)):
            return None
        token = str(config.get("token", "") or "")
        if not token:
            return None
        return cls(
            token=token,
            stream_edit=bool(config.get("stream_edit", True)),
            group_sessions_per_user=bool(config.get("group_sessions_per_user", True)),
        )

    def __init__(self, token: str, stream_edit: bool = True, group_sessions_per_user: bool = True) -> None:
        try:
            import discord  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "discord.py is required. Run uv tool install --upgrade 'waifucore[discord]' "
                "or uv sync --extra discord for development."
            ) from e

        self._token = token
        self._stream_edit = stream_edit
        self._group_sessions_per_user = group_sessions_per_user
        self._core: Optional[GatewayProtocol] = None
        self._client: Optional[Any] = None
        self._batcher: Optional["GroupBatcher"] = None
        self._channels: dict[str, Any] = {}

    def on_mount(self, services: ServiceProvider) -> None:
        from waifu.gateway.batcher import GroupBatcher

        self._batcher = services.get(GroupBatcher)

    def proactive_reply_fn(self, request: IncomingRequest) -> Optional[ReplyFn]:
        channel = self._channels.get(request.conversation_id)
        if channel is None:
            return None
        return _make_discord_channel_reply_fn(channel, stream_edit=self._stream_edit)

    async def _handle_message(self, message: Any, bot_user: Any, *, is_dm: bool) -> None:
        if message.author == bot_user:
            return

        sender = Sender(
            user_id=f"discord:user:{message.author.id}",
            display_name=message.author.display_name,
        )
        reply_fn = _make_discord_reply_fn(message, stream_edit=self._stream_edit)
        attachments = [
            Attachment(
                filename=att.filename,
                content_type=att.content_type or "application/octet-stream",
                url=att.url,
            )
            for att in message.attachments
        ]
        content = message.clean_content

        if is_dm:
            mode = ConversationMode.direct
            conversation_id = f"discord:dm:{message.author.id}"
        else:
            mode = ConversationMode.group
            conversation_id = _discord_group_conversation_id(
                message.channel.id,
                message.author.id,
                group_sessions_per_user=self._group_sessions_per_user,
            )
            bot_mentioned = bot_user in message.mentions
            is_reply_to_bot = (
                message.reference is not None
                and message.reference.resolved is not None
                and getattr(message.reference.resolved, "author", None) == bot_user
            )
            direct_trigger = bot_mentioned or is_reply_to_bot
            if self._batcher is None:
                if not direct_trigger:
                    return
            else:
                routed = self._batcher.handle_group(
                    BufferedGroupMessage(
                        conversation_id=conversation_id,
                        source=self.name,
                        sender=sender,
                        content=content,
                        reply_fn=reply_fn,
                        attachments=attachments,
                    ),
                    direct_trigger=direct_trigger,
                )
                if routed is None:
                    return
                content = routed

        self._channels[conversation_id] = message.channel
        request = IncomingRequest(
            request_id=str(uuid.uuid4()),
            conversation_id=conversation_id,
            mode=mode,
            sender=sender,
            source=self.name,
            content=content,
            attachments=attachments,
            reply_fn=reply_fn,
        )
        if self._core is not None:
            await self._core.dispatch(request)

    async def start(self, core: GatewayProtocol) -> None:  # noqa: C901
        import asyncio

        import discord
        from discord import app_commands

        self._core = core
        intents = discord.Intents.default()
        intents.message_content = True

        client = discord.Client(intents=intents)
        tree = app_commands.CommandTree(client)
        self._client = client
        commands_synced = False

        command_service = core.command_service
        if command_service is not None:
            for definition in command_service.definitions:
                callback = _make_discord_command_callback(core, definition, self._group_sessions_per_user)
                if definition.arguments:
                    callback = app_commands.describe(**{a.name: a.description for a in definition.arguments})(callback)
                tree.add_command(
                    app_commands.Command(
                        name=definition.name,
                        description=definition.description,
                        callback=callback,
                    )
                )

        @client.event
        async def on_ready() -> None:
            nonlocal commands_synced
            logger.info("Discord adapter ready: {}", client.user)
            if command_service is not None and not commands_synced:
                try:
                    await tree.sync()
                    commands_synced = True
                    logger.info("Discord slash commands synced")
                except Exception:
                    logger.exception("Failed to sync Discord slash commands")

        @client.event
        async def on_message(message: discord.Message) -> None:
            await self._handle_message(
                message,
                client.user,
                is_dm=isinstance(message.channel, discord.DMChannel),
            )

        # discord.py 的 start() 會 block，用 asyncio.create_task 背景執行
        asyncio.create_task(client.start(self._token))

    async def stop(self) -> None:
        if self._client is not None:
            await self._client.close()


def _make_discord_command_callback(core: GatewayProtocol, definition: CommandDefinition, group_sessions_per_user: bool):
    """依 definition.arguments 產生 slash command callback；每個參數對應一個字串選項"""
    import discord

    async def callback(interaction: Any, **options: Optional[str]) -> None:
        args = " ".join(str(options[a.name]) for a in definition.arguments if options.get(a.name))
        await _dispatch_discord_interaction_command(
            core,
            interaction,
            definition.name,
            args,
            group_sessions_per_user=group_sessions_per_user,
        )

    # discord.py 由函式簽名推導 slash command 選項
    params = [inspect.Parameter("interaction", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=discord.Interaction)]
    for arg in definition.arguments:
        params.append(
            inspect.Parameter(
                arg.name,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                annotation=str if arg.required else Optional[str],
                default=inspect.Parameter.empty if arg.required else None,
            )
        )
    callback.__signature__ = inspect.Signature(params)  # type: ignore[attr-defined]
    return callback


async def _dispatch_discord_interaction_command(
    core: GatewayProtocol,
    interaction: Any,
    command_name: str,
    args: str = "",
    *,
    group_sessions_per_user: bool = True,
) -> None:
    try:
        if not interaction.response.is_done():
            await interaction.response.defer(thinking=True)
    except Exception:
        logger.debug("Discord interaction defer failed")

    mode, conversation_id = _discord_interaction_conversation(
        interaction,
        group_sessions_per_user=group_sessions_per_user,
    )
    user = interaction.user
    content = f"/{command_name}" + (f" {args}" if args else "")
    request = IncomingRequest(
        request_id=str(uuid.uuid4()),
        conversation_id=conversation_id,
        mode=mode,
        sender=Sender(
            user_id=f"discord:user:{user.id}",
            display_name=getattr(user, "display_name", None) or getattr(user, "name", str(user.id)),
        ),
        source=DiscordAdapter.name,
        content=content,
        platform_command=command_name,
        reply_fn=_make_discord_interaction_reply_fn(interaction),
    )
    await core.dispatch(request)


def _discord_interaction_conversation(
    interaction: Any, *, group_sessions_per_user: bool = True
) -> tuple[ConversationMode, str]:
    if getattr(interaction, "guild", None) is None:
        return ConversationMode.direct, f"discord:dm:{interaction.user.id}"
    channel_id = getattr(interaction, "channel_id", None) or getattr(getattr(interaction, "channel", None), "id", None)
    return ConversationMode.group, _discord_group_conversation_id(
        channel_id,
        interaction.user.id,
        group_sessions_per_user=group_sessions_per_user,
    )


def _discord_group_conversation_id(channel_id: Any, user_id: Any, *, group_sessions_per_user: bool) -> str:
    base = f"discord:channel:{channel_id}"
    if group_sessions_per_user:
        return f"{base}:user:{user_id}"
    return base


_DISCORD_MAX_MESSAGE_LENGTH = 2000
_DISCORD_STREAM_INTERVAL = 1.0


def _classify_discord_error(exc: BaseException) -> Optional[ErrorKind]:
    import aiohttp
    import discord

    if isinstance(exc, discord.RateLimited):
        return DEFINITE_RETRYABLE
    if isinstance(exc, discord.HTTPException):
        if exc.status in (504, 524):
            return AMBIGUOUS
        if 400 <= exc.status < 500 and exc.status != 429:
            return DEFINITE_PERMANENT
        return DEFINITE_RETRYABLE
    # 這兩種是連線建立前失敗，且都繼承下面的 ClientConnectionError，必須先判斷
    if isinstance(exc, (aiohttp.ConnectionTimeoutError, aiohttp.ClientConnectorError)):
        return DEFINITE_RETRYABLE
    # 連線已建立才斷（等回應時重置、逾時、回應讀到一半）：伺服器可能已收下
    if isinstance(exc, (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError)):
        return AMBIGUOUS
    return None


class _DiscordInteractionReply:
    """slash command 的回覆。

    Discord 的 interaction callback 與 followup（webhook）API 沒有 nonce 參數，無法去重；
    只能靠「可能已送達就不重送」避免重複。首段走 edit_original_response，本身可安全重送。
    """

    def __init__(
        self,
        interaction: Any,
        *,
        max_attempts: int,
        retry_delay: float,
        sleep: Optional[Callable[[float], Awaitable[Any]]],
    ) -> None:
        self._interaction = interaction
        self._max_attempts = max_attempts
        self._retry_delay = retry_delay
        self._sleep = sleep
        self._buffer: list[str] = []
        self._sent_count: int = 0
        self._ambiguous_send_error: Optional[DeliveryError] = None

    async def _send_followup(self, text: str, action: str) -> None:
        parts = split_message(text, _DISCORD_MAX_MESSAGE_LENGTH)
        for idx, part in enumerate(parts):
            await call_with_retry(
                lambda t=part: self._interaction.followup.send(t),
                action=action,
                classify=_classify_discord_error,
                idempotent=False,
                sent_chunks=idx,
                total_chunks=len(parts),
                max_attempts=self._max_attempts,
                retry_delay=self._retry_delay,
                sleep=self._sleep,
            )

    async def _send_first(self, text: str) -> Any:
        if not self._interaction.response.is_done():
            return await self._interaction.response.send_message(text)
        return await self._interaction.edit_original_response(content=text)

    async def _send_chunk(self, index: int, text: str, total: int) -> None:
        idempotent = index == 0 and bool(self._interaction.response.is_done())
        fn = (lambda: self._send_first(text)) if index == 0 else (lambda: self._interaction.followup.send(text))
        action = "discord interaction response" if index == 0 else "discord interaction followup"
        try:
            await call_with_retry(
                fn,
                action=action,
                classify=_classify_discord_error,
                idempotent=idempotent,
                sent_chunks=self._sent_count,
                total_chunks=total,
                max_attempts=self._max_attempts,
                retry_delay=self._retry_delay,
                sleep=self._sleep,
            )
        except DeliveryError as exc:
            if not idempotent and exc.maybe_delivered:
                self._ambiguous_send_error = exc
            raise
        self._sent_count = index + 1

    async def _send_final(self, final: str) -> None:
        if self._ambiguous_send_error is not None:
            raise self._ambiguous_send_error
        chunks = split_message(final, _DISCORD_MAX_MESSAGE_LENGTH)
        total = len(chunks)
        for idx in range(self._sent_count, total):
            await self._send_chunk(idx, chunks[idx], total)

    async def __call__(
        self,
        response: Optional[OutgoingResponse] = None,
        *,
        chunk: Optional[str] = None,
        event: Optional[Event] = None,
    ) -> None:
        if event is not None:
            if event.event == EventName.APPROVAL_REQUESTED:
                await self._send_followup(approval_message(event), "discord interaction approval")
            else:
                apply_stream_reset(self._buffer, event)
        elif chunk is not None:
            self._buffer.append(chunk)
        elif response is not None:
            if self._ambiguous_send_error is not None:
                raise self._ambiguous_send_error
            final = response.content or "".join(self._buffer)
            if final and final.strip():
                await self._send_final(final)


def _make_discord_interaction_reply_fn(
    interaction: Any,
    *,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    retry_delay: float = DEFAULT_RETRY_DELAY,
    sleep: Optional[Callable[[float], Awaitable[Any]]] = None,
) -> ReplyFn:
    return _DiscordInteractionReply(
        interaction,
        max_attempts=max_attempts,
        retry_delay=retry_delay,
        sleep=sleep,
    )


def _make_discord_reply_fn(message: Any, stream_edit: bool = True) -> ReplyFn:
    return _make_discord_channel_reply_fn(message.channel, stream_edit=stream_edit)


def _make_discord_channel_reply_fn(
    channel: Any,
    stream_edit: bool = True,
    *,
    edit_interval: float = _DISCORD_STREAM_INTERVAL,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    retry_delay: float = DEFAULT_RETRY_DELAY,
    clock: Callable[[], float] = time.monotonic,
    sleep: Optional[Callable[[float], Awaitable[Any]]] = None,
) -> ReplyFn:
    """建立綁定到此 Discord 頻道的 reply_fn

    stream_edit=True：依 edit_interval 節流 edit 訊息模擬串流，超過上限自動換新訊息
    stream_edit=False：等最終 response 再依上限分段送出
    """
    return make_chunked_reply_fn(
        # discord.py 收到 nonce 會自動帶 enforce_nonce：同一段重送時 Discord 回傳既有訊息，不會再建立一則
        lambda text, nonce: channel.send(text, nonce=nonce),
        lambda msg, text: msg.edit(content=text),
        limit=_DISCORD_MAX_MESSAGE_LENGTH,
        platform="discord",
        classify=_classify_discord_error,
        dedupes_by_nonce=True,
        stream_edit=stream_edit,
        edit_interval=edit_interval,
        max_attempts=max_attempts,
        retry_delay=retry_delay,
        clock=clock,
        sleep=sleep,
    )

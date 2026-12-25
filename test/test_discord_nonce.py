"""用真的 discord.py 對本機假 Discord API 驗證 nonce 去重：不重複、也不漏送。"""

import asyncio
import json
from collections.abc import AsyncIterator

import discord
import pytest
from aiohttp import web
from discord.http import Route

from waifu.gateway.adapters.discord import _make_discord_channel_reply_fn
from waifu_types import DeliveryError, Event, EventName, OutgoingResponse

_USER = {"id": "1", "username": "bot", "discriminator": "0", "avatar": None}


class _FakeDiscordAPI:
    """依官方文件實作 Create Message：enforce_nonce 為真且 nonce 用過時，回傳舊訊息、不建立新訊息。"""

    def __init__(self) -> None:
        self.messages: list[dict] = []
        self.requests: list[dict] = []
        self.edits = 0
        self.failures: list[int] = []
        """依序套用的失敗狀態碼；訊息已收下才回失敗，模擬回應遺失"""

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/users/@me", self._me)
        app.router.add_post("/channels/{cid}/messages", self._create)
        app.router.add_patch("/channels/{cid}/messages/{mid}", self._edit)
        return app

    async def _me(self, _request: web.Request) -> web.Response:
        return _json(_USER)

    async def _create(self, request: web.Request) -> web.Response:
        body = await request.json()
        self.requests.append(body)
        message = next((m for m in self.messages if body.get("enforce_nonce") and m["nonce"] == body["nonce"]), None)
        if message is None:
            message = _message(len(self.messages) + 100, body["content"], body["nonce"])
            self.messages.append(message)
        if self.failures:
            return _json({"message": "lost", "code": 0}, status=self.failures.pop(0))
        return _json(message)

    async def _edit(self, request: web.Request) -> web.Response:
        body = await request.json()
        self.edits += 1
        message = next(m for m in self.messages if m["id"] == request.match_info["mid"])
        message["content"] = body["content"]
        return _json(message)

    @property
    def contents(self) -> list[str]:
        return [m["content"] for m in self.messages]

    @property
    def nonces(self) -> list[str]:
        return [r["nonce"] for r in self.requests]


def _json(data: dict, status: int = 200) -> web.Response:
    # discord.py 只在 Content-Type 完全等於 application/json（不帶 charset）時解析
    return web.Response(body=json.dumps(data).encode(), status=status, content_type="application/json")


def _message(message_id: int, content: str, nonce: str) -> dict:
    return {
        "id": str(message_id),
        "channel_id": "9",
        "author": _USER,
        "content": content,
        "nonce": nonce,
        "timestamp": "2026-12-25T00:00:00+00:00",
        "edited_timestamp": None,
        "tts": False,
        "mention_everyone": False,
        "mentions": [],
        "mention_roles": [],
        "attachments": [],
        "embeds": [],
        "pinned": False,
        "type": 0,
        "components": [],
    }


async def _no_sleep(_delay: float) -> None:
    pass


@pytest.fixture
async def discord_api(monkeypatch) -> AsyncIterator[tuple[_FakeDiscordAPI, discord.PartialMessageable]]:
    api = _FakeDiscordAPI()
    runner = web.AppRunner(api.app())
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = runner.addresses[0][1]
    monkeypatch.setattr(Route, "BASE", f"http://127.0.0.1:{port}")

    real_sleep = asyncio.sleep
    monkeypatch.setattr("discord.http.asyncio.sleep", lambda _delay: real_sleep(0))  # 略過庫內重送的等待

    client = discord.Client(intents=discord.Intents.none())
    await client._async_setup_hook()
    await client.http.static_login("token")
    try:
        yield api, client.get_partial_messageable(9)
    finally:
        await client.http.close()
        await runner.cleanup()


def _response(content: str) -> OutgoingResponse:
    return OutgoingResponse(request_id="r1", conversation_id="c1", source="discord", content=content)


def _reply_fn(channel, **kwargs):
    return _make_discord_channel_reply_fn(channel, sleep=_no_sleep, **{"stream_edit": False, **kwargs})


@pytest.mark.offline
async def test_library_internal_resends_share_one_nonce(discord_api):
    api, channel = discord_api
    api.failures = [500, 502, 504, 524]
    await _reply_fn(channel)(_response("提醒吃藥"))

    assert len(api.requests) == 5
    assert len(set(api.nonces)) == 1
    assert all(r["enforce_nonce"] is True for r in api.requests)
    assert all(0 < len(n) <= 25 for n in api.nonces)
    assert api.contents == ["提醒吃藥"]


@pytest.mark.offline
async def test_our_resend_of_same_segment_reuses_nonce(discord_api):
    api, channel = discord_api
    api.failures = [503, 503]  # discord.py 不自己重送 503，直接拋給我們
    await _reply_fn(channel, max_attempts=3)(_response("提醒吃藥"))

    assert len(api.requests) == 3
    assert len(set(api.nonces)) == 1
    assert api.contents == ["提醒吃藥"]


@pytest.mark.offline
async def test_calling_same_reply_fn_again_after_failure_reuses_nonce(discord_api):
    api, channel = discord_api
    api.failures = [503, 503]
    reply = _reply_fn(channel, max_attempts=2)
    with pytest.raises(DeliveryError) as err:
        await reply(_response("提醒吃藥"))
    assert err.value.retryable is True

    await reply(_response("提醒吃藥"))
    assert len(set(api.nonces)) == 1
    assert api.contents == ["提醒吃藥"]


@pytest.mark.offline
async def test_identical_segments_and_replies_get_distinct_nonces(discord_api):
    api, channel = discord_api
    reply = _reply_fn(channel)
    await reply(_response("字" * 4000))  # 兩段內容完全相同
    await _reply_fn(channel)(_response("好"))
    await _reply_fn(channel)(_response("好"))

    assert api.contents == ["字" * 2000, "字" * 2000, "好", "好"]
    assert len(set(api.nonces)) == 4


@pytest.mark.offline
async def test_approval_prompt_resend_reuses_nonce(discord_api):
    api, channel = discord_api
    api.failures = [503]
    event = Event(event=EventName.APPROVAL_REQUESTED, data={"id": "abc", "tool": "write", "arguments": {}})
    reply = _reply_fn(channel)
    await reply(event=event)
    assert len(api.messages) == 1

    await reply(event=event)  # 內容相同的另一次確認仍要送出
    assert len(api.messages) == 2
    assert len(api.requests) == 3


@pytest.mark.offline
async def test_segment_grown_after_lost_stream_send_is_neither_duplicated_nor_truncated(discord_api):
    api, channel = discord_api
    api.failures = [503]
    reply = _reply_fn(channel, stream_edit=True, max_attempts=1)
    await reply(chunk="前半。")  # 伺服器已收下，但我們收到失敗
    await reply(_response("前半。後半。"))

    assert len(set(api.nonces)) == 1
    assert api.contents == ["前半。後半。"]


@pytest.mark.offline
async def test_gateway_timeout_stays_maybe_delivered_with_nonce(discord_api):
    api, channel = discord_api
    api.failures = [504] * 5
    with pytest.raises(DeliveryError) as err:
        await _reply_fn(channel)(_response("提醒吃藥"))
    assert err.value.maybe_delivered is True
    assert err.value.retryable is False
    assert api.contents == ["提醒吃藥"]

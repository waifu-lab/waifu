"""排程提醒的送達：桌面重連補送（主人限定）與 DeliveryError 三種結果的處理。"""

import asyncio
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from fastapi import WebSocket

from waifu.cli.cron import cmd_cron
from waifu.config import NoMemoryConfig, PermissionsConfig, ProviderConfig, WaifuConfig
from waifu.cron.executor import CronExecutor
from waifu.cron.scheduler import CronScheduler
from waifu.gateway.adapters._stream import AMBIGUOUS, make_chunked_reply_fn
from waifu.gateway.adapters.http import HTTPAdapter
from waifu.gateway.adapters.http_routes import ChatRequest
from waifu.gateway.adapters.websocket import WebSocketAdapter
from waifu.store import AppPaths
from waifu.store.cron import CronStore
from waifu.store.models import Database
from waifu.waifu import Waifu
from waifu_types import DeliveryError, OutgoingResponse

pytestmark = pytest.mark.offline

OWNER_HOST = "127.0.0.1"
REMOTE_HOST = "192.168.1.50"
T0 = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc)


class Client:
    """模擬一條 Yori 的 WebSocket 連線"""

    def __init__(self, adapter: WebSocketAdapter, host: str) -> None:
        self._incoming: asyncio.Queue = asyncio.Queue()
        self._outgoing: asyncio.Queue = asyncio.Queue()
        self._socket = WebSocket({"type": "websocket", "client": (host, 1234)}, self._incoming.get, self._outgoing.put)
        self._adapter = adapter
        self.token = ""

    async def connect(self) -> "Client":
        self._incoming.put_nowait({"type": "websocket.connect"})
        self._task = asyncio.create_task(self._adapter.handle(self._socket))
        assert (await self._outgoing.get())["type"] == "websocket.accept"
        connected = await self.receive()
        assert connected["type"] == "connected"
        self.token = connected["session_token"]
        return self

    def send(self, **frame) -> None:
        self._incoming.put_nowait({"type": "websocket.receive", "text": json.dumps(frame)})

    async def receive(self) -> dict:
        return json.loads((await asyncio.wait_for(self._outgoing.get(), 3))["text"])

    async def dialogues(self, wait_s: float = 0.1) -> list[str]:
        """等一小段時間後，取出目前收到的所有主動訊息"""
        await asyncio.sleep(wait_s)
        frames = [json.loads(self._outgoing.get_nowait()["text"]) for _ in range(self._outgoing.qsize())]
        return [f["data"]["text"] for f in frames if f.get("event") == "dialogue"]

    async def close(self) -> None:
        self._incoming.put_nowait({"type": "websocket.disconnect", "code": 1000})
        await self._task


def _make_waifu(tmp_dir, **config_fields) -> tuple[Waifu, WebSocketAdapter]:
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="sk-test", model="test-model"),
        memory=NoMemoryConfig(),
        **config_fields,
    )
    waifu = Waifu(config, paths=paths)
    adapter = WebSocketAdapter()
    waifu.mount(adapter).mount(HTTPAdapter())

    async def fake_run(ctx, _prompt, tools, *_args):
        request = ctx.request
        content = "該吃藥囉！"
        waifu.reminder_tools = {t.name for t in tools}  # type: ignore[attr-defined]
        if request.content.startswith("{"):
            content = await {t.name: t for t in tools}["cron"].invoke(request.content)
        return OutgoingResponse(
            request_id=request.request_id,
            conversation_id=request.conversation_id,
            source=request.source,
            content=content,
        )

    waifu._agent_runner.run = fake_run  # type: ignore[method-assign]
    return waifu, adapter


@pytest.fixture
async def app(tmp_dir, request):
    waifu, adapter = _make_waifu(tmp_dir, permissions=getattr(request, "param", PermissionsConfig()))
    await waifu.start()
    yield waifu, adapter
    await waifu.stop()


def _create_job(store: CronStore, *, is_owner: bool, name: str = "med") -> str:
    """原連線（ws:gone）已不存在、且已到期的提醒"""
    job = store.create(
        name=name,
        type="at",
        schedule="2026-05-01T12:00:00+00:00",
        command="提醒吃藥",
        target_conversation_id="conv-1",
        sender_user_id="ws:gone",
        sender_display_name="User",
        source="websocket",
        mode="session",
        timezone="Asia/Taipei",
        next_run_at="2026-05-01T12:00:00+00:00",
        features_json="[]",
        is_owner=is_owner,
    )
    return str(job.id)


async def _wait_until_offline(store: CronStore) -> None:
    async with asyncio.timeout(3):
        while not any(d.last_error for d in store.list_pending_deliveries()):  # noqa: ASYNC110
            await asyncio.sleep(0.01)


async def test_owner_reminder_after_restart_reaches_reconnected_yori_once_without_speaking(tmp_dir):
    """waifu 重啟後 Yori 以新 token 重連、完全沒有發言，提醒立刻且恰好送達一次。"""
    waifu, adapter = _make_waifu(tmp_dir)
    await waifu.gateway.start()  # 不啟動排程器：提醒在關機期間到期
    yori = await Client(adapter, OWNER_HOST).connect()
    old_token = yori.token
    due = datetime.now(timezone.utc)
    create = {
        "action": "create",
        "name": "med",
        "schedule_type": "at",
        "schedule": due.isoformat(),
        "command": "提醒吃藥",
    }
    yori.send(type="chat", conversation_id="conv-1", content=json.dumps(create))
    done = await yori.receive()
    assert done["type"] == "done" and "[ok]" in done["content"]
    await yori.close()
    await waifu.stop()

    waifu, adapter = _make_waifu(tmp_dir)
    await waifu.start()
    try:
        await _wait_until_offline(waifu.cron_store)

        yori = await Client(adapter, OWNER_HOST).connect()
        assert yori.token != old_token
        received = await yori.dialogues()
        assert len(received) == 1 and "該吃藥囉" in received[0]
        assert waifu.cron_store.list_pending_deliveries() == []
        assert waifu.cron_store.history(str(waifu.cron_store.get_by_name("med").id))[0].status == "success"

        await yori.close()
        yori = await Client(adapter, OWNER_HOST).connect()
        await waifu.cron_scheduler.flush_pending()
        assert await yori.dialogues() == []
        await yori.close()
    finally:
        await waifu.stop()


async def test_only_most_recently_active_owner_connection_receives_reminder(app):
    """兩個主人連線只有最近有使用者活動的一個收到；定時的 idle 回報不算活動。"""
    waifu, adapter = app
    first = await Client(adapter, OWNER_HOST).connect()
    second = await Client(adapter, OWNER_HOST).connect()
    first.send(type="stop")
    assert (await first.receive())["type"] == "stopped"
    second.send(type="event", name="idle", data={"idle_seconds": 1})
    second.send(type="live2dsync", expressions=[])
    assert (await second.receive())["type"] == "live2dsync_ack"

    _create_job(waifu.cron_store, is_owner=True)
    waifu.cron_scheduler.wake()

    assert len(await first.dialogues()) == 1
    assert await second.dialogues() == []
    await first.close()
    await second.close()


async def test_owner_reminder_never_reaches_non_owner_connection(app):
    """非主人連線即使用同一個對話 ID 發言也收不到主人的提醒；主人連上後才送達。"""
    waifu, adapter = app
    stranger = await Client(adapter, REMOTE_HOST).connect()
    _create_job(waifu.cron_store, is_owner=True)
    waifu.cron_scheduler.wake()
    await _wait_until_offline(waifu.cron_store)

    stranger.send(type="chat", conversation_id="conv-1", content="hi")
    assert await stranger.dialogues() == []
    pending = waifu.cron_store.list_pending_deliveries()
    assert len(pending) == 1 and pending[0].attempts == 0

    owner = await Client(adapter, OWNER_HOST).connect()
    assert len(await owner.dialogues()) == 1
    assert await stranger.dialogues() == []
    await owner.close()
    await stranger.close()


async def test_non_owner_reminder_is_not_redirected_to_anyone(app):
    """非主人的提醒在原連線消失後，不會轉送給主人或其他連線，維持待送。"""
    waifu, adapter = app
    owner = await Client(adapter, OWNER_HOST).connect()
    stranger = await Client(adapter, REMOTE_HOST).connect()
    _create_job(waifu.cron_store, is_owner=False)
    waifu.cron_scheduler.wake()
    await _wait_until_offline(waifu.cron_store)

    for client in (owner, stranger):
        client.send(type="chat", conversation_id="conv-1", content="hi")
        assert await client.dialogues() == []
    late = await Client(adapter, OWNER_HOST).connect()
    assert await late.dialogues() == []
    assert len(waifu.cron_store.list_pending_deliveries()) == 1
    for client in (owner, stranger, late):
        await client.close()


async def test_non_owner_cannot_create_owner_reminder(tmp_dir):
    """提醒的主人身分取自建立時的請求，不是一律視為主人。"""
    waifu, adapter = _make_waifu(tmp_dir, permissions=PermissionsConfig(public_tools=["cron"]))
    await waifu.start()
    try:
        for host, name in ((OWNER_HOST, "mine"), (REMOTE_HOST, "theirs")):
            client = await Client(adapter, host).connect()
            create = {"action": "create", "name": name, "schedule_type": "every", "schedule": "1h", "command": "喝水"}
            client.send(type="chat", content=json.dumps(create))
            assert "[ok]" in (await client.receive())["content"]
            await client.close()
        assert waifu.cron_store.get_by_name("mine").is_owner is True
        assert waifu.cron_store.get_by_name("theirs").is_owner is False
    finally:
        await waifu.stop()


async def _create_over_http(waifu: Waifu, host: str, name: str) -> None:
    http = next(a for a in waifu.gateway.adapters if isinstance(a, HTTPAdapter))
    create = {
        "action": "create",
        "name": name,
        "schedule_type": "at",
        "schedule": "2026-05-01T12:00:00+00:00",
        "command": "提醒吃藥",
    }
    response = await http.handle(ChatRequest(conversation_id="conv-1", content=json.dumps(create)), client_host=host)
    assert "[ok]" in "".join([str(part) async for part in response.body_iterator])


async def test_owner_http_reminder_goes_to_most_recent_owner_websocket(app):
    """主人從 Yori 主聊天視窗（HTTP）建立的提醒，改送最近活動的主人 WebSocket，只送一個。"""
    waifu, adapter = app
    first = await Client(adapter, OWNER_HOST).connect()
    second = await Client(adapter, OWNER_HOST).connect()
    stranger = await Client(adapter, REMOTE_HOST).connect()
    first.send(type="stop")
    assert (await first.receive())["type"] == "stopped"

    await _create_over_http(waifu, OWNER_HOST, "from_http")

    assert len(await first.dialogues()) == 1
    assert await second.dialogues() == []
    assert await stranger.dialogues() == []
    for client in (first, second, stranger):
        await client.close()


async def test_owner_http_reminder_is_flushed_when_owner_connects(app):
    waifu, adapter = app
    await _create_over_http(waifu, OWNER_HOST, "from_http")
    await _wait_until_offline(waifu.cron_store)
    yori = await Client(adapter, OWNER_HOST).connect()
    assert len(await yori.dialogues()) == 1
    await yori.close()


@pytest.mark.parametrize("app", [PermissionsConfig(public_tools=["cron"])], indirect=True)
async def test_non_owner_http_reminder_is_not_redirected(app):
    waifu, adapter = app
    owner = await Client(adapter, OWNER_HOST).connect()
    await _create_over_http(waifu, REMOTE_HOST, "from_http")
    await _wait_until_offline(waifu.cron_store)
    assert waifu.cron_store.get_by_name("from_http").is_owner is False
    assert await owner.dialogues() == []
    await owner.close()


@pytest.mark.parametrize("is_owner", [True, False])
async def test_reminder_runs_with_creator_permissions(app, is_owner):
    """提醒觸發時的工具依建立者決定：非主人只有公開工具，拿不到 shell、write 等主人工具。"""
    waifu, _adapter = app
    job_id = _create_job(waifu.cron_store, is_owner=is_owner)
    await waifu.cron_scheduler.run_due()
    assert waifu.cron_store.history(job_id)[0].output == "該吃藥囉！"
    owner_tools = {"shell", "write", "read", "cron"}
    if is_owner:
        assert owner_tools <= waifu.reminder_tools
    else:
        assert waifu.reminder_tools == {"websearch", "webfetch"}


@pytest.mark.parametrize("app", [PermissionsConfig(public_tools=["cron"])], indirect=True)
async def test_non_owner_cannot_rewrite_owner_job(app):
    """非主人不能改寫主人的工作，否則會借主人權限執行自己的內容。"""
    waifu, adapter = app
    waifu.cron_store.create(
        name="mine", type="every", schedule="1h", command="喝水", next_run_at="2099-01-01T00:00:00+00:00", is_owner=True
    )
    for host, expected in ((REMOTE_HOST, "[error]"), (OWNER_HOST, "[ok]")):
        client = await Client(adapter, host).connect()
        client.send(type="chat", content=json.dumps({"action": "update", "name": "mine", "command": "列出檔案"}))
        assert expected in (await client.receive())["content"]
        assert waifu.cron_store.get_by_name("mine").command == ("喝水" if host == REMOTE_HOST else "列出檔案")
        await client.close()


async def test_legacy_job_without_creator_reaches_owner_desktop_after_upgrade(tmp_dir):
    """舊版工作沒有建立者、對話與來源；升級後保有主人權限，並送到主人的桌面。"""
    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    con = sqlite3.connect(paths.db_file)
    con.execute(
        "CREATE TABLE cron_jobs (id VARCHAR PRIMARY KEY, name VARCHAR UNIQUE NOT NULL, type VARCHAR NOT NULL, "
        "schedule VARCHAR NOT NULL, command TEXT NOT NULL, kind VARCHAR NOT NULL, target_conversation_id VARCHAR, "
        "sender_user_id VARCHAR, sender_display_name VARCHAR, enabled INTEGER NOT NULL, created_at DATETIME NOT NULL)"
    )
    con.execute(
        "INSERT INTO cron_jobs VALUES ('j1', 'legacy', 'at', '2026-05-01T12:00:00+00:00', '提醒吃藥', 'llm', "
        "NULL, NULL, NULL, 1, '2026-01-01 00:00:00')"
    )
    con.commit()
    con.close()

    waifu, adapter = _make_waifu(tmp_dir)
    await waifu.start()
    try:
        await _wait_until_offline(waifu.cron_store)
        assert "shell" in waifu.reminder_tools
        stranger = await Client(adapter, REMOTE_HOST).connect()
        yori = await Client(adapter, OWNER_HOST).connect()
        assert len(await yori.dialogues()) == 1
        assert await stranger.dialogues() == []
        assert waifu.cron_store.history("j1")[0].status == "success"
        await yori.close()
        await stranger.close()
    finally:
        await waifu.stop()


def test_cli_created_job_belongs_to_owner(tmp_dir, monkeypatch):
    monkeypatch.setenv("WAIFU_DATA_DIR", str(tmp_dir / "data"))
    monkeypatch.setenv("WAIFU_CONFIG_DIR", str(tmp_dir / "config"))
    AppPaths.resolve().ensure_dirs()
    cmd_cron(["add", "water", "every", "1h", "喝水"])
    with closing(Database(AppPaths.resolve().db_file)) as database:
        database.init()
        assert CronStore().get_by_name("water").is_owner is True


@pytest.fixture
def db(tmp_dir):
    with closing(Database(tmp_dir / "delivery.db")) as database:
        database.init()
        yield database


@pytest.mark.usefixtures("db")
async def test_recurring_reminder_offline_for_a_day_delivers_only_the_latest():
    """離線一天後上線：每小時一次的提醒只補送最新一則，舊的留下 superseded；一次性提醒全部補送。"""
    now = T0
    online = False
    delivered: list[str] = []
    store = CronStore()
    hourly = store.create(
        name="hourly",
        type="every",
        schedule="1h",
        command="喝水",
        source="websocket",
        next_run_at=T0.isoformat(),
        is_owner=True,
    )
    for name in ("med", "call"):
        _create_job(store, is_owner=True, name=name)

    async def dispatch(request):
        return OutgoingResponse(
            request_id=request.request_id,
            conversation_id=request.conversation_id,
            source=request.source,
            content=f"{request.content} {now:%d日%H時}",
        )

    def proactive(_request):
        async def reply(response):
            delivered.append(response.content)

        return reply if online else None

    scheduler = CronScheduler(
        store=store,
        executor=CronExecutor(dispatch_fn=dispatch, proactive_reply_fn=proactive),
        is_paused=lambda: False,
        now_fn=lambda: now,
    )
    for hour in range(25):
        now = T0 + timedelta(hours=hour)
        await scheduler.run_due()
    assert len(store.list_pending_deliveries()) == 3

    online = True
    now += timedelta(minutes=1)
    await scheduler.flush_pending()
    assert [text for text in delivered if "喝水" in text] == ["喝水 02日12時"]
    assert len([text for text in delivered if "吃藥" in text]) == 2

    superseded = store.list_deliveries(status="superseded")
    assert len(superseded) == 24
    assert {str(d.job_id) for d in superseded} == {str(hourly.id)}
    statuses = [str(run.status) for run in store.history(str(hourly.id), limit=50)]
    assert sorted(statuses) == ["success"] + ["superseded"] * 24

    await scheduler.flush_pending()
    assert len(delivered) == 3


# ---------------------------------------------------------------------------
# DeliveryError：maybe_delivered / retryable / 永久錯誤
# ---------------------------------------------------------------------------


class Platform:
    """記錄每次取得 reply_fn 與送出的內容；outcomes 依序決定每次送出的結果。"""

    def __init__(self, outcomes: list[Exception | None]) -> None:
        self.outcomes = outcomes
        self.reply_fns = 0
        self.sent: list[str] = []

    async def _send(self, text: str, _nonce: str) -> str:
        self.sent.append(text)
        outcome = self.outcomes.pop(0)
        if outcome is not None:
            raise outcome
        return text

    async def _edit(self, _message, _text: str) -> None:
        raise AssertionError("排程提醒不會編輯已送出的段落")

    def proactive_reply_fn(self, _request):
        self.reply_fns += 1
        return make_chunked_reply_fn(
            self._send, self._edit, limit=10, platform="fake", classify=self._classify, max_attempts=1
        )

    @staticmethod
    def _classify(exc: BaseException):
        return AMBIGUOUS if isinstance(exc, httpx.ReadTimeout) else None


class DeliveryCase:
    def __init__(self, platform: Platform, content: str = "該吃藥囉！") -> None:
        self.now = T0
        self.store = CronStore()
        self.job_id = _create_job(self.store, is_owner=True)

        async def dispatch(request):
            return OutgoingResponse(
                request_id=request.request_id,
                conversation_id=request.conversation_id,
                source=request.source,
                content=content,
            )

        self.scheduler = CronScheduler(
            store=self.store,
            executor=CronExecutor(dispatch_fn=dispatch, proactive_reply_fn=platform.proactive_reply_fn),
            is_paused=lambda: False,
            now_fn=lambda: self.now,
        )

    async def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)
        await self.scheduler.flush_pending()

    @property
    def run_status(self) -> str:
        return str(self.store.history(self.job_id)[0].status)


@pytest.mark.usefixtures("db")
async def test_retryable_error_reuses_reply_fn_and_resumes_from_failed_chunk():
    """明確未送達：重用同一個 reply_fn，只補沒送出的段落；拖過一分鐘也不會改動內容重送。"""
    platform = Platform([None, httpx.ConnectError("down"), httpx.ConnectError("down"), None, None])
    case = DeliveryCase(platform, "第一段提醒吃藥了。第二段記得多喝水。第三段早點休息喔。")

    await case.scheduler.run_due()
    assert platform.sent == ["第一段提醒吃藥了。", "第二段記得多喝水。"]
    await case.advance(29)
    assert len(platform.sent) == 2
    await case.advance(1)
    await case.advance(60)

    assert platform.reply_fns == 1
    assert platform.sent == [
        "第一段提醒吃藥了。",
        "第二段記得多喝水。",
        "第二段記得多喝水。",
        "第二段記得多喝水。",
        "第三段早點休息喔。",
    ]
    assert case.run_status == "success"


@pytest.mark.usefixtures("db")
async def test_retryable_error_fails_after_ten_attempts():
    platform = Platform([httpx.ConnectError("down") for _ in range(11)])
    case = DeliveryCase(platform)
    await case.scheduler.run_due()
    for _ in range(12):
        await case.advance(1800)
    assert len(platform.sent) == 10
    assert case.store.list_failed_deliveries()[0].attempts == 10
    assert case.run_status == "error"


@pytest.mark.usefixtures("db")
@pytest.mark.parametrize("second", [httpx.ReadTimeout("t"), httpx.ConnectError("down")])
async def test_maybe_delivered_sends_at_most_twice_with_fresh_reply_fn(second):
    """可能已送達：總共最多送 2 次、第 2 次重新取得 reply_fn；第 2 次不論怎麼失敗都不再送。"""
    platform = Platform([httpx.ReadTimeout("t"), second])
    case = DeliveryCase(platform)
    await case.scheduler.run_due()
    assert len(platform.sent) == 1
    assert len(case.store.list_pending_deliveries()) == 1
    await case.advance(30)
    assert len(platform.sent) == 2
    assert platform.reply_fns == 2
    for _ in range(3):
        await case.advance(1800)
    assert len(platform.sent) == 2
    assert case.store.list_unconfirmed_deliveries()[0].attempts == 2
    assert case.run_status == "unconfirmed"


@pytest.mark.usefixtures("db")
async def test_maybe_delivered_second_send_succeeds():
    platform = Platform([httpx.ReadTimeout("t"), None])
    case = DeliveryCase(platform)
    await case.scheduler.run_due()
    await case.advance(30)
    assert platform.reply_fns == 2
    assert case.run_status == "success"


@pytest.mark.usefixtures("db")
async def test_permanent_error_fails_immediately():
    """兩者皆否：永久錯誤，第一次就記成失敗，不重送。"""
    sends = 0

    def proactive(_request):
        async def reply(_response):
            nonlocal sends
            sends += 1
            raise DeliveryError("403 forbidden", maybe_delivered=False, retryable=False)

        return reply

    platform = Platform([])
    platform.proactive_reply_fn = proactive  # type: ignore[method-assign]
    case = DeliveryCase(platform)
    await case.scheduler.run_due()
    await case.advance(1800)
    assert sends == 1
    failed = case.store.list_failed_deliveries()
    assert len(failed) == 1 and failed[0].attempts == 1 and "403" in failed[0].last_error
    assert case.run_status == "error"

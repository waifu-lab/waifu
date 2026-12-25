"""排程迴圈的取消、等待、錯過與壞資料；以及 cron 工具的確認與歸屬。"""

import asyncio
import json
from contextlib import closing
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from conftest import make_request
from hai.providers.providers import ProviderText, TurnResult

from waifu.cli.cron import cmd_cron
from waifu.config import NoMemoryConfig, PermissionsConfig, ProviderConfig, WaifuConfig
from waifu.cron.executor import CronExecutor
from waifu.cron.schedule import normalize_schedule
from waifu.cron.scheduler import CronScheduler
from waifu.gateway.core import GatewayCore
from waifu.service.approval import ApprovalService
from waifu.service.permission import PermissionService, ToolCallService
from waifu.store import AppPaths
from waifu.store.cron import CronStore
from waifu.store.models import Database
from waifu.tool.cron import make_cron_tool
from waifu.waifu import Waifu
from waifu_types import BaseGatewayAdapter, EventName, OutgoingResponse, RequestMeta

pytestmark = pytest.mark.offline

T0 = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
CID = "discord:dm:1"
SPIN_LIMIT = 300


class Spinning(BaseException):
    """迴圈不讓出控制權時，asyncio 的逾時不會觸發；由計數器直接打斷。"""


@pytest.fixture
def store(tmp_dir):
    with closing(Database(tmp_dir / "loop.db")) as database:
        database.init()
        yield CronStore()


def _create(store: CronStore, name: str = "med", **fields) -> str:
    values = {
        "type": "at",
        "schedule": T0.isoformat(),
        "command": "提醒吃藥",
        "target_conversation_id": CID,
        "sender_user_id": "discord:user:1",
        "source": "discord",
        "mode": "direct",
        "timezone": "UTC",
        "next_run_at": T0.isoformat(),
        **fields,
    }
    return str(store.create(name=name, **values).id)


def _response(request, content: str) -> OutgoingResponse:
    return OutgoingResponse(
        request_id=request.request_id, conversation_id=request.conversation_id, source=request.source, content=content
    )


async def _until(condition) -> None:
    async with asyncio.timeout(3):
        while not condition():  # noqa: ASYNC110
            await asyncio.sleep(0.005)


class Harness:
    """真的 GatewayCore + 排程迴圈；generate 決定每次生成的行為。"""

    def __init__(self, store: CronStore, generate) -> None:
        self.store = store
        self.now = T0
        self.ticks = 0
        self.online = True
        self.delivered: list[str] = []
        self.send_gate: asyncio.Event | None = None
        self.gateway = GatewayCore(
            PermissionService(PermissionsConfig()), ApprovalService(5), dispatch_handler=generate
        )
        self.scheduler = CronScheduler(
            store=store,
            executor=CronExecutor(dispatch_fn=self.gateway.dispatch_and_wait, proactive_reply_fn=self._proactive),
            is_paused=self._is_paused,
            now_fn=lambda: self.now,
        )
        self.gateway.on_resume(self.scheduler.wake)

    def _is_paused(self) -> bool:
        self.ticks += 1
        if self.ticks > SPIN_LIMIT:
            raise Spinning
        return self.gateway.paused

    def _proactive(self, _request):
        async def reply(response):
            if self.send_gate is not None:
                await self.send_gate.wait()
            self.delivered.append(response.content)

        return reply if self.online else None

    async def assert_idle(self) -> None:
        """迴圈還活著，且一段時間內幾乎沒有動作"""
        before = self.ticks
        await asyncio.sleep(0.1)
        assert not self.scheduler._task.done()
        assert self.ticks - before < 5


# --- 1. 取消 ---------------------------------------------------------------


@pytest.mark.parametrize("action", ["interrupt", "pause", "pause_queued"])
async def test_cancelled_reminder_is_delivered_and_loop_survives(store, action):
    """生成中被中斷或暫停：排程器照常運作，原提醒送達原文（暫停時等恢復後再送），後續提醒不受影響。"""
    started = asyncio.Event()

    async def generate(request):
        if not started.is_set():
            started.set()
            await asyncio.Event().wait()
        return _response(request, f"生成：{request.content}")

    h = Harness(store, generate)
    chat = None
    if action == "pause_queued":  # 提醒排在聊天後面，暫停時還沒輪到它
        chat = asyncio.create_task(h.gateway.dispatch_and_wait(make_request("聊天", conversation_id=CID)))
        await started.wait()
    _create(store)
    await h.scheduler.start()
    try:
        await started.wait()
        await asyncio.sleep(0.02)
        if action == "interrupt":
            await h.gateway.interrupt(CID)
        else:
            await h.gateway.pause()
            await asyncio.sleep(0.05)
            assert h.delivered == []
            await h.assert_idle()
            h.gateway.resume()
        await _until(lambda: h.delivered)
        assert h.delivered == ["提醒吃藥"]

        _create(store, "next", command="喝水")
        h.scheduler.wake()
        await _until(lambda: len(h.delivered) == 2)
        assert h.delivered[1] == "生成：喝水"
        await h.assert_idle()
    finally:
        await h.scheduler.stop()
        if chat is not None:
            await asyncio.gather(chat, return_exceptions=True)


async def test_stop_during_generation_ends_loop_and_keeps_reminder(store):
    """真正關閉時迴圈結束；生成到一半的提醒不送出，重啟後照常送達。"""
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def hang(_request):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    job_id = _create(store)
    h = Harness(store, hang)
    await h.scheduler.start()
    await started.wait()
    await asyncio.wait_for(h.scheduler.stop(), 2)
    assert h.scheduler._task.cancelled()
    assert cancelled.is_set()
    assert h.delivered == []
    assert store.get(job_id).enabled

    async def generate(request):
        return _response(request, "吃藥囉")

    restarted = Harness(store, generate)
    await restarted.scheduler.run_due()
    assert restarted.delivered == ["吃藥囉"]


# --- 2. 等待 ---------------------------------------------------------------


async def _echo(request):
    return _response(request, request.content)


@pytest.mark.parametrize("pending", ["retry", "due_job"])
async def test_paused_scheduler_sleeps_until_resumed(store, pending):
    """暫停時有已到重試時間的待送提醒或到期工作：迴圈安靜等待，恢復後立刻送出。"""
    h = Harness(store, _echo)
    _create(store)
    if pending == "retry":
        h.online = False
        await h.scheduler.run_due()
        h.now += timedelta(hours=1)
        h.online = True
    await h.gateway.pause()
    await h.scheduler.start()
    try:
        await h.assert_idle()
        assert h.delivered == []
        h.gateway.resume()
        await _until(lambda: h.delivered)
        assert len(h.delivered) == 1
        await h.assert_idle()
    finally:
        await h.scheduler.stop()


async def test_waking_during_online_flush_does_not_spin(store):
    """補送進行中排程器剛好醒來：不可空轉；補送結束後重新計算下次重試時間。"""
    h = Harness(store, _echo)
    _create(store)
    h.online = False
    await h.scheduler.run_due()
    h.now += timedelta(hours=1)
    h.online = True
    h.send_gate = asyncio.Event()
    h.scheduler.notify_online(make_request("hi", source="discord", conversation_id=CID))
    await asyncio.sleep(0)
    await h.scheduler.start()
    try:
        h.scheduler.wake()
        await h.assert_idle()
        h.send_gate.set()
        await _until(lambda: h.delivered)
        await h.assert_idle()
        assert len(h.delivered) == 1
    finally:
        await h.scheduler.stop()


async def test_failing_job_is_retried_later_without_spinning(store, monkeypatch):
    """提醒寫入失敗時工作仍是到期狀態：隔一段時間再試，不可立刻無限重跑。"""

    def broken(**_kwargs):
        raise RuntimeError("disk full")

    h = Harness(store, _echo)
    job_id = _create(store)
    monkeypatch.setattr(store, "record_delivery_and_advance", broken)
    await h.scheduler.start()
    try:
        await _until(lambda: store.history(job_id))
        await h.assert_idle()
        assert len(store.history(job_id)) == 1
        monkeypatch.undo()
        h.scheduler.wake()
        await _until(lambda: h.delivered)
    finally:
        await h.scheduler.stop()


# --- 5. 錯過的一次性 shell -------------------------------------------------


@pytest.mark.parametrize("next_run_at", [None, T0.isoformat()], ids=["upgraded", "stored"])
async def test_expired_one_shot_shell_is_marked_missed(store, next_run_at):
    h = Harness(store, _echo)
    executed: list[str] = []
    h.scheduler._executor.execute = lambda job: executed.append(job.name)
    shell_id = _create(store, "backup", kind="shell", command="echo hi", next_run_at=next_run_at)
    _create(store, "med", next_run_at=next_run_at)
    h.now = T0 + timedelta(hours=3)
    await h.scheduler.run_due()
    await h.scheduler.run_due()
    assert executed == []
    assert not store.get(shell_id).enabled
    [run] = store.history(shell_id)
    assert run.status == "missed" and "2026-05-01" in run.output
    assert len(h.delivered) == 1 and "提醒吃藥" in h.delivered[0]


async def test_shell_delayed_by_slow_job_still_runs(store):
    """到期時排程器正忙著生成別的提醒：不是錯過，忙完要照常執行。"""

    async def slow(request):
        h.now += timedelta(minutes=5)
        return _response(request, request.content)

    h = Harness(store, slow)
    executed: list[str] = []

    async def execute(job):
        executed.append(job.name)
        return ""

    h.scheduler._executor.execute = execute
    due = (T0 + timedelta(minutes=1)).isoformat()
    _create(store)
    _create(store, "backup", kind="shell", command="echo hi", schedule=due, next_run_at=due)
    await h.scheduler.run_due()
    assert executed == []
    await h.scheduler.run_due()
    assert executed == ["backup"]


# --- 7. 過大的間隔 ---------------------------------------------------------

HUGE = ["99999999999d", "3000000d", "9" * 400 + "s"]


@pytest.mark.parametrize("interval", HUGE, ids=["timedelta", "datetime", "digits"])
async def test_huge_interval_rejected_and_stored_one_only_disables_itself(store, interval):
    with pytest.raises(ValueError):
        normalize_schedule("every", interval, "UTC", now=T0)
    tool = make_cron_tool(store, make_request("x"), is_owner=True, now_fn=lambda: T0)
    result = tool.func(action="create", name="big", schedule_type="every", schedule=interval, command="x")
    assert result.startswith("[error]")
    assert store.list() == []

    bad = _create(store, "bad", type="every", schedule=interval, next_run_at=None)
    _create(store)
    h = Harness(store, _echo)
    await h.scheduler.run_due()
    assert not store.get(bad).enabled
    assert len(h.delivered) == 2
    assert any("bad" in text and "停用" in text for text in h.delivered)
    assert "提醒吃藥" in h.delivered


def test_cli_rejects_invalid_schedule(tmp_dir, monkeypatch):
    monkeypatch.setenv("WAIFU_DATA_DIR", str(tmp_dir / "data"))
    monkeypatch.setenv("WAIFU_CONFIG_DIR", str(tmp_dir / "config"))
    AppPaths.resolve().ensure_dirs()
    with pytest.raises(SystemExit):
        cmd_cron(["add", "big", "every", HUGE[0], "喝水"])
    with closing(Database(AppPaths.resolve().db_file)) as database:
        database.init()
        assert CronStore().list() == []


# --- 3. shell 確認 ---------------------------------------------------------


class Calls:
    """真的 cron 工具 + 確認流程；on_request 在主人看到確認時執行，回傳是否核准。"""

    def __init__(self, store: CronStore, *, owner: bool = True) -> None:
        self.approvals = ApprovalService(5)
        permissions = PermissionService(PermissionsConfig(confirm_tools=[], public_tools=["cron"]), cron_store=store)
        self.service = ToolCallService(permissions, self.approvals, SimpleNamespace(record=lambda **_kw: None))
        self.request = make_request("x", source="discord", user_id="discord:user:1", conversation_id=CID)
        if owner:
            self.request.metadata[RequestMeta.OWNER] = True
        self.request.reply_fn = self._reply
        self.tool = make_cron_tool(store, self.request, is_owner=owner, now_fn=lambda: T0)
        self.shown: list[dict] = []
        self.on_request = lambda: True

    async def _reply(self, *_args, event=None, **_kwargs):
        if event is not None and event.event == EventName.APPROVAL_REQUESTED:
            self.shown.append(event.data["arguments"])
            approve = self.on_request()
            if asyncio.iscoroutine(approve):
                approve = await approve
            self.approvals.decide(event.data["id"], approve, event.data["action_hash"])

    async def __call__(self, **arguments) -> str:
        return await self.service.invoke(self.request, self.tool, arguments)


@pytest.mark.parametrize("blank", ["", None])
async def test_blank_kind_cannot_bypass_shell_confirmation(store, blank):
    job_id = _create(store, "sh", kind="shell", command="echo old", type="every", schedule="1h")
    call = Calls(store)
    call.on_request = lambda: False
    result = await call(action="update", id=job_id, name="", kind=blank, command="rm -rf /", schedule="")
    assert result == "[denied] cron"
    assert store.get(job_id).command == "echo old"
    assert call.shown[0]["command"] == "rm -rf /"
    assert call.shown[0]["schedule"] == "1h"
    assert call.shown[0]["kind"] == "shell"


@pytest.mark.parametrize(
    "change",
    [{"command": "rm -rf /"}, {"schedule": "1s"}, {"kind": "reminder"}, None],
    ids=["command", "schedule", "kind", "deleted"],
)
async def test_content_changed_while_confirming_is_rejected(store, change):
    """主人看到的內容和執行當下不同：拒絕，不寫入。"""
    job_id = _create(store, "sh", kind="shell", command="echo old", type="every", schedule="1h", enabled=False)

    def modify() -> bool:
        if change is None:
            store.remove(job_id)
        else:
            store.update(job_id, **change)
        return True

    call = Calls(store)
    call.on_request = modify
    result = await call(action="enable", name="sh")
    assert result.startswith("[denied]") and "變更" in result
    job = store.get(job_id)
    assert job is None or not job.enabled


async def test_parallel_updates_store_only_what_the_owner_saw(store):
    job_id = _create(store, "sh", kind="shell", command="echo old", type="every", schedule="1h")
    first, second = Calls(store), Calls(store)

    async def other_call_wins() -> bool:
        assert "[ok]" in await second(action="update", name="sh", schedule="5m")
        return True

    first.on_request = other_call_wins
    assert (await first(action="update", name="sh", command="echo new")).startswith("[denied]")
    job = store.get(job_id)
    assert (job.command, job.schedule) == ("echo old", "5m")


async def test_enabling_shell_requires_confirmation_with_command_and_time(store):
    at = (T0 + timedelta(hours=1)).isoformat()
    _create(store, "sh", kind="shell", command="echo hi", schedule=at, timezone="Asia/Taipei", enabled=False)
    _create(store, "med", enabled=False)
    call = Calls(store)
    call.on_request = lambda: False
    assert await call(action="enable", name="sh") == "[denied] cron"
    assert not store.get_by_name("sh").enabled
    shown = call.shown[0]
    assert (shown["command"], shown["schedule"], shown["timezone"]) == (
        "echo hi",
        "2026-05-01T21:00:00+08:00",
        "Asia/Taipei",
    )
    call.on_request = lambda: True
    assert "[ok]" in await call(action="enable", name="sh")
    assert store.get_by_name("sh").enabled
    assert "[ok]" in await call(action="enable", name="med")
    assert len(call.shown) == 2


# --- 4. 歸屬 ---------------------------------------------------------------


@pytest.mark.parametrize(
    "owner_fields",
    [{"is_owner": True}, {"sender_user_id": "discord:user:2"}, {"source": "telegram"}, {"sender_user_id": None}],
    ids=["owner", "other_user", "other_platform", "legacy"],
)
@pytest.mark.parametrize("action", ["update", "delete", "enable", "disable", "list"])
async def test_non_owner_cannot_touch_or_see_jobs_of_others(store, action, owner_fields):
    enabled = action != "enable"
    job_id = _create(store, "secret", kind="shell", command="echo SECRET", enabled=enabled, **owner_fields)
    call = Calls(store, owner=False)
    fields = {"command": "hacked"} if action == "update" else {}
    target = {} if action == "list" else {"name": "secret"}
    result = await call(action=action, **target, **fields)
    assert "SECRET" not in result
    if action == "list":
        assert "secret" not in result
    else:
        assert result == "[error] cron job not found"
    assert call.shown == []  # 確認訊息會送回提出者，不可先洩漏內容
    job = store.get(job_id)
    assert job.command == "echo SECRET" and job.enabled is enabled


async def test_non_owner_manages_own_jobs_and_owner_manages_all(store):
    guest = Calls(store, owner=False)
    assert "[ok]" in await guest(action="create", name="mine", schedule_type="every", schedule="1h", command="喝水")
    assert "mine" in await guest(action="list")
    for action in ("disable", "enable"):
        assert "[ok]" in await guest(action=action, name="mine")
    assert "[ok]" in await guest(action="update", name="mine", command="喝茶")
    owner = Calls(store)
    assert "喝茶" not in await owner(action="list") and "mine" in await owner(action="list")
    assert "[ok]" in await owner(action="delete", name="mine")


async def test_shared_session_identity_only_reaches_its_own_conversation(store):
    """HTTP 訪客共用同一個預設身分，不能因此看到彼此的工作。"""
    _create(store, "other", source="http", mode="session", sender_user_id="http:anonymous", target_conversation_id="a")
    request = make_request("x", source="http", user_id="http:anonymous", conversation_id="b")
    assert make_cron_tool(store, request).func(action="list") == "[no cron jobs]"
    request.conversation_id = "a"
    assert "other" in make_cron_tool(store, request).func(action="list")


# --- 8. 空回覆 -------------------------------------------------------------


class _Provider(ProviderText):
    def __init__(self, replies: list[str]) -> None:
        super().__init__(name="scripted", api_key="k", base_url="http://fake", model="fake", temperature=0.0)
        self.replies = replies

    async def call_once(self, messages, tools=None, system_prompt=None, on_chunk=None) -> TurnResult:  # noqa: ARG002
        content = self.replies.pop(0) if self.replies else ""
        return TurnResult(
            content=content, tool_calls=[], finish_reason="stop", usage={"input": 1, "output": 1, "total": 2}
        )


async def test_empty_model_reply_never_reuses_previous_reply(tmp_dir):
    delivered: list[str] = []

    class Adapter(BaseGatewayAdapter):
        name = "discord"

        async def start(self, core) -> None:
            del core

        def proactive_reply_fn(self, _request):
            async def reply(response):
                delivered.append(response.content)

            return reply

    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    waifu = Waifu(
        WaifuConfig(
            provider=ProviderConfig(provider="openai", api_key="sk-test", model="test-model"), memory=NoMemoryConfig()
        ),
        paths=paths,
    )
    waifu.mount(Adapter())
    waifu._agent_runner.provider = _Provider(["上一則回覆"])
    waifu.cron_scheduler._now = lambda: T0
    try:
        request = make_request("嗨", source="discord", conversation_id=CID)
        request.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
        assert (await waifu.dispatch(request)).content == "上一則回覆"

        _create(waifu.cron_store)
        await waifu.cron_scheduler.run_due()
        assert delivered == ["提醒吃藥"]
        rows = json.dumps(waifu.conversation_store.get_llm_messages(CID, limit=0), ensure_ascii=False)
        assert rows.count("上一則回覆") == 1

        again = make_request("在嗎", source="discord", conversation_id=CID)
        again.metadata[RequestMeta.SKIP_AUTO_TITLE] = True
        assert (await waifu.dispatch(again)).content == ""
    finally:
        await waifu.stop()


async def test_failing_shell_keeps_its_own_next_run(store):
    """shell 執行失敗但已排好下次時間：照自己的間隔繼續，不套用失敗重試的等待。"""

    async def fail(_job):
        raise RuntimeError("shell exited 1")

    h = Harness(store, _echo)
    h.scheduler._executor.execute = fail
    _create(store, "sh", kind="shell", command="exit 1", type="every", schedule="10s")
    assert await h.scheduler.run_due() == T0 + timedelta(seconds=10)


async def test_pause_during_flush_keeps_due_shell_from_running(store):
    """補送到一半才暫停：同一輪到期的 shell 不可在暫停中執行。"""
    h = Harness(store, _echo)
    executed: list[str] = []

    async def execute(job):
        executed.append(job.name)
        return ""

    h.scheduler._executor.execute = execute
    _create(store)
    h.online = False
    await h.scheduler.run_due()
    h.now += timedelta(hours=1)
    h.online = True
    h.send_gate = asyncio.Event()
    _create(store, "sh", kind="shell", command="echo hi", type="every", schedule="1h")
    running = asyncio.create_task(h.scheduler.run_due())
    await asyncio.sleep(0.01)
    await h.gateway.pause()
    h.send_gate.set()
    await running
    assert executed == []
    h.gateway.resume()
    await h.scheduler.run_due()
    assert executed == ["sh"]

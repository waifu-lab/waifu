import asyncio
import json
import sys
import uuid
from contextlib import closing
from datetime import datetime, timedelta, timezone

import pytest

from waifu.cron.executor import CronExecutor
from waifu.cron.schedule import compute_next_run, parse_timestamp, resolve_timezone
from waifu.cron.scheduler import (
    DEFAULT_MAX_AMBIGUOUS_ATTEMPTS,
    DEFAULT_MAX_DELIVERY_ATTEMPTS,
    DEFAULT_OFFLINE_RETRY_S,
    DEFAULT_RETRY_BASE_S,
    DEFAULT_RETRY_MAX_S,
    CronScheduler,
    compute_retry_delay_s,
)
from waifu.store.cron import CronStore
from waifu.store.models import CronDelivery, CronJob, CronRun, Database, Message, MessageKind
from waifu.tool.cron import make_cron_tool
from waifu_types import (
    ConversationMode,
    DeliveryError,
    IncomingRequest,
    OutgoingResponse,
    RequestMeta,
    ResponseError,
    Sender,
)


def _make_job(**kwargs) -> CronJob:
    """Build an unsaved in-memory CronJob (peewee model, no DB required)."""
    defaults = dict(
        id=str(uuid.uuid4()),
        name=f"test_job_{uuid.uuid4().hex[:8]}",
        type="every",
        schedule="1h",
        command="echo unit_test",
        kind="shell",
        enabled=True,
        target_conversation_id=None,
        sender_user_id=None,
        sender_display_name=None,
        source=None,
        mode="direct",
        timezone="UTC",
        next_run_at=None,
        features_json="[]",
    )
    defaults.update(kwargs)
    return CronJob(**defaults)


def _discord_request(
    conversation_id: str = "discord:dm:100",
    user_id: str = "discord:user:100",
    display_name: str = "Alice",
) -> IncomingRequest:
    return IncomingRequest(
        conversation_id=conversation_id,
        mode=ConversationMode.direct,
        sender=Sender(user_id=user_id, display_name=display_name),
        source="discord",
        content="提醒我吃藥",
        reply_fn=lambda *_a, **_kw: None,
    )


# ---------------------------------------------------------------------------
# Shell execution (W6: timeout & output cap)
# ---------------------------------------------------------------------------


@pytest.mark.unit
async def test_executor_shell_echo():
    async def noop_dispatch(req):
        raise AssertionError("dispatch should not be called in shell mode")

    executor = CronExecutor(dispatch_fn=noop_dispatch)
    job = _make_job(command="echo shell_cron_ok", kind="shell")
    output = await executor.execute(job)
    assert "shell_cron_ok" in output


@pytest.mark.unit
async def test_executor_shell_nonzero_raises():
    executor = CronExecutor(dispatch_fn=lambda req: (_ for _ in ()).throw(AssertionError()))
    job = _make_job(command="exit 1", kind="shell")
    with pytest.raises(RuntimeError, match="shell exited"):
        await executor.execute(job)


@pytest.mark.unit
async def test_executor_shell_timeout_raises():
    executor = CronExecutor(
        dispatch_fn=lambda req: (_ for _ in ()).throw(AssertionError()),
        shell_timeout_s=0.3,
    )
    cmd = f'"{sys.executable}" -c "import time; time.sleep(5)"'
    job = _make_job(command=cmd, kind="shell")
    with pytest.raises((TimeoutError, RuntimeError), match="timed out"):
        await executor.execute(job)


@pytest.mark.unit
async def test_executor_shell_output_is_capped():
    executor = CronExecutor(
        dispatch_fn=lambda req: (_ for _ in ()).throw(AssertionError()),
        shell_max_output_chars=200,
    )
    cmd = f"\"{sys.executable}\" -c \"print('A' * 3000 + 'END_MARKER')\""
    job = _make_job(command=cmd, kind="shell")
    output = await executor.execute(job)
    assert len(output) <= 200
    assert "truncated" in output.lower()
    assert "END_MARKER" in output


# ---------------------------------------------------------------------------
# Schedule & Timezone calculations (W1)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_cron_expression_uses_iana_timezone():
    taipei = "Asia/Taipei"
    # 11:59 UTC == 19:59 Taipei -> next "0 20 * * *" should be 12:00 UTC (20:00 Taipei)
    after = datetime(2026, 5, 1, 11, 59, tzinfo=timezone.utc)
    job = _make_job(type="cron", schedule="0 20 * * *", timezone=taipei, kind="reminder")
    nxt = compute_next_run(job, after)
    assert nxt == datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc)
    assert nxt.tzinfo == timezone.utc

    # Daily 08:00 Taipei -> 00:00 UTC (NOT 08:00 UTC / 16:00 Taipei)
    after_morning = datetime(2026, 5, 1, 23, 55, tzinfo=timezone.utc)
    job_8am = _make_job(type="cron", schedule="0 8 * * *", timezone=taipei, kind="reminder")
    nxt_8am = compute_next_run(job_8am, after_morning)
    assert nxt_8am == datetime(2026, 5, 2, 0, 0, tzinfo=timezone.utc)


@pytest.mark.unit
def test_parse_timestamp_normalizes_to_aware_utc():
    taipei_tz = resolve_timezone("Asia/Taipei")
    dt_naive = parse_timestamp("2026-05-01T20:00:00", taipei_tz)
    assert dt_naive == datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc)
    assert dt_naive.tzinfo == timezone.utc

    dt_offset = parse_timestamp("2026-05-01T20:00:00+08:00", timezone.utc)
    assert dt_offset == datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc)

    dt_z = parse_timestamp("2026-05-01T12:00:00Z", taipei_tz)
    assert dt_z == datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Executor LLM / Reminder dispatch (W1)
# ---------------------------------------------------------------------------


@pytest.mark.unit
async def test_executor_llm_dispatches_request():
    """LLM-mode cron job calls dispatch_fn with the job's command as content."""
    received: list = []

    async def fake_dispatch(req):
        received.append(req)
        return OutgoingResponse(
            request_id=req.request_id,
            conversation_id=req.conversation_id,
            source=req.source,
            content="llm_cron_dispatched",
        )

    executor = CronExecutor(dispatch_fn=fake_dispatch)
    job = _make_job(command="what time is it?", kind="llm")
    result = await executor.execute(job)

    assert len(received) == 1
    assert received[0].content == "what time is it?"
    assert received[0].source == "cron"
    assert received[0].metadata.get(RequestMeta.SYSTEM_TRIGGER) is True
    assert result == "llm_cron_dispatched"


@pytest.mark.unit
async def test_executor_llm_uses_target_conversation_and_original_source():
    received: list = []

    async def fake_dispatch(req):
        received.append(req)
        return OutgoingResponse(
            request_id=req.request_id,
            conversation_id=req.conversation_id,
            source=req.source,
            content="ok",
        )

    executor = CronExecutor(dispatch_fn=fake_dispatch)
    job = _make_job(
        command="ping",
        kind="reminder",
        target_conversation_id="discord:dm:99",
        sender_user_id="discord:user:42",
        sender_display_name="Alice",
        source="discord",
    )
    await executor.execute(job)
    assert received[0].conversation_id == "discord:dm:99"
    assert received[0].sender.user_id == "discord:user:42"
    assert received[0].source == "discord"


# ---------------------------------------------------------------------------
# Cron tool (W1: default kind, auto-fill metadata, UTC normalization, wake)
# ---------------------------------------------------------------------------


@pytest.mark.offline
def test_cron_tool_defaults_to_reminder_and_autofills_request_context(tmp_dir):
    with closing(Database(tmp_dir / "tool.db")) as db:
        db.init()
        store = CronStore()
        wakes = 0

        def on_change() -> None:
            nonlocal wakes
            wakes += 1

        fixed_now = datetime(2026, 5, 1, 11, 0, tzinfo=timezone.utc)
        req = _discord_request()
        tool = make_cron_tool(
            store,
            req,
            on_change=on_change,
            default_timezone="Asia/Taipei",
            now_fn=lambda: fixed_now,
        )

        res = tool.func(
            action="create",
            name="med",
            schedule_type="at",
            schedule="2026-05-01T20:00:00",
            command="提醒吃藥",
        )
        assert "[ok]" in res, res
        assert wakes == 1

        job = store.get_by_name("med")
        assert job is not None
        assert job.kind == "reminder"
        assert job.target_conversation_id == "discord:dm:100"
        assert job.sender_user_id == "discord:user:100"
        assert job.sender_display_name == "Alice"
        assert job.source == "discord"
        assert job.mode == "direct"
        assert job.timezone == "Asia/Taipei"
        assert job.schedule == "2026-05-01T12:00:00+00:00"
        assert job.next_run_at == "2026-05-01T12:00:00+00:00"

        # Update wakes scheduler and recomputes UTC schedule
        upd = tool.func(action="update", name="med", schedule="2026-05-01T21:00:00")
        assert "[ok]" in upd
        assert wakes == 2
        assert store.get_by_name("med").next_run_at == "2026-05-01T13:00:00+00:00"

        # Disable / enable / delete all wake scheduler
        assert "[ok]" in tool.func(action="disable", name="med")
        assert wakes == 3
        assert "[ok]" in tool.func(action="enable", name="med")
        assert wakes == 4
        assert "[ok]" in tool.func(action="delete", name="med")
        assert wakes == 5
        assert store.get_by_name("med") is None


@pytest.mark.offline
def test_cron_tool_every_persists_next_run_at_and_invalid_action(tmp_dir):
    with closing(Database(tmp_dir / "every.db")) as db:
        db.init()
        store = CronStore()
        fixed_now = datetime(2026, 5, 1, 10, 0, tzinfo=timezone.utc)
        tool = make_cron_tool(store, _discord_request(), default_timezone="Asia/Taipei", now_fn=lambda: fixed_now)

        res = tool.func(action="create", name="water", schedule_type="every", schedule="30m", command="喝水")
        assert "[ok]" in res
        job = store.get_by_name("water")
        assert job is not None
        assert job.next_run_at == "2026-05-01T10:30:00+00:00"

        assert "water" in tool.func(action="list")
        assert "error" in tool.func(action="fly").lower()


# ---------------------------------------------------------------------------
# Scheduler + Delivery Acceptance Tests (W1)
# ---------------------------------------------------------------------------


@pytest.mark.offline
async def test_taipei_2000_reminder_delivers_once_via_proactive_reply(tmp_dir):
    """驗收：台北時間 20:00 提醒吃藥在 20:00 送達一次，平台確認後標記成功。"""
    with closing(Database(tmp_dir / "deliver.db")) as db:
        db.init()
        store = CronStore()
        current_time = datetime(2026, 5, 1, 11, 59, 59, tzinfo=timezone.utc)  # 19:59:59 Taipei
        delivered: list[tuple[IncomingRequest, OutgoingResponse]] = []

        async def fake_dispatch(req: IncomingRequest) -> OutgoingResponse:
            return OutgoingResponse(
                request_id=req.request_id,
                conversation_id=req.conversation_id,
                source=req.source,
                content="該吃藥囉！",
            )

        def proactive(req: IncomingRequest):
            if req.source != "discord":
                return None

            async def reply(response=None, *, chunk=None, event=None):
                del chunk, event
                if response is not None:
                    delivered.append((req, response))

            return reply

        tool = make_cron_tool(
            store,
            _discord_request(),
            default_timezone="Asia/Taipei",
            now_fn=lambda: current_time,
        )
        assert "[ok]" in tool.func(
            action="create",
            name="take_medicine",
            schedule_type="at",
            schedule="2026-05-01T20:00:00",
            command="提醒吃藥",
        )

        executor = CronExecutor(dispatch_fn=fake_dispatch, proactive_reply_fn=proactive)
        scheduler = CronScheduler(
            store=store,
            executor=executor,
            is_paused=lambda: False,
            now_fn=lambda: current_time,
        )

        # Before 20:00 Taipei: nothing delivered
        await scheduler.run_due()
        assert delivered == []

        # Advance to 20:00:00 Taipei (12:00:00 UTC)
        current_time = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
        await scheduler.run_due()
        assert len(delivered) == 1
        req, resp = delivered[0]
        assert req.source == "discord"
        assert req.conversation_id == "discord:dm:100"
        assert "吃藥" in resp.content

        # Job disabled and run marked success; running again does NOT re-deliver
        job = store.get_by_name("take_medicine")
        assert job is not None and not job.enabled
        runs = store.history(str(job.id))
        assert len(runs) == 1 and runs[0].status == "success"

        await scheduler.run_due()
        await scheduler.flush_pending()
        assert len(delivered) == 1


@pytest.mark.offline
async def test_offline_reminder_persists_across_restart_and_delivers_once_when_online(tmp_dir):
    """離線時保留待送，重啟後仍在，上線後恰好送達一次並附延遲說明。"""
    db_path = tmp_dir / "offline_restart.db"
    delivered: list[str] = []
    online = False

    async def fake_dispatch(req: IncomingRequest) -> OutgoingResponse:
        return OutgoingResponse(
            request_id=req.request_id,
            conversation_id=req.conversation_id,
            source=req.source,
            content="該吃藥囉！",
        )

    def proactive(req: IncomingRequest):
        if not online or req.source != "discord":
            return None

        async def reply(response=None, *, chunk=None, event=None):
            del chunk, event
            if response is not None:
                delivered.append(response.content)

        return reply

    # First process: create job and fire at 20:00 Taipei while offline
    current_time = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
    with closing(Database(db_path)) as db:
        db.init()
        store = CronStore()
        tool = make_cron_tool(store, _discord_request(), default_timezone="Asia/Taipei", now_fn=lambda: current_time)
        assert "[ok]" in tool.func(
            action="create",
            name="med_offline",
            schedule_type="at",
            schedule="2026-05-01T20:00:00",
            command="提醒吃藥",
        )
        executor = CronExecutor(dispatch_fn=fake_dispatch, proactive_reply_fn=proactive)
        scheduler = CronScheduler(store=store, executor=executor, is_paused=lambda: False, now_fn=lambda: current_time)

        await scheduler.run_due()
        assert delivered == []
        job = store.get_by_name("med_offline")
        assert job is not None
        runs = store.history(str(job.id))
        assert len(runs) == 1 and runs[0].status != "success"
        assert CronDelivery.select().where(CronDelivery.status == "pending").count() == 1

    # Second process (after restart at 20:15 Taipei): user comes online
    current_time = datetime(2026, 5, 1, 12, 15, 0, tzinfo=timezone.utc)
    online = True
    with closing(Database(db_path)) as db:
        db.init()
        store = CronStore()
        executor = CronExecutor(dispatch_fn=fake_dispatch, proactive_reply_fn=proactive)
        scheduler = CronScheduler(store=store, executor=executor, is_paused=lambda: False, now_fn=lambda: current_time)

        await scheduler.run_due()
        await scheduler.flush_pending()
        assert len(delivered) == 1
        assert "吃藥" in delivered[0]
        assert any(word in delivered[0] for word in ("延遲", "晚", "原定", "補送"))

        job = store.get_by_name("med_offline")
        runs = store.history(str(job.id))
        assert runs[0].status == "success"
        assert CronDelivery.select().where(CronDelivery.status == "pending").count() == 0

        # Flushing again does NOT duplicate delivery
        await scheduler.flush_pending()
        assert len(delivered) == 1


@pytest.mark.offline
async def test_platform_error_keeps_pending_until_platform_confirms(tmp_dir):
    """平台送出拋錯時不標記成功、不額外重試造成重複送出，待確認成功才標記且恰好送達一次。"""
    with closing(Database(tmp_dir / "platform_err.db")) as db:
        db.init()
        store = CronStore()
        current_time = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
        should_fail = True
        attempts = 0
        delivered: list[str] = []

        async def fake_dispatch(req: IncomingRequest) -> OutgoingResponse:
            return OutgoingResponse(
                request_id=req.request_id,
                conversation_id=req.conversation_id,
                source=req.source,
                content="喝水提醒",
            )

        def proactive(req: IncomingRequest):
            async def reply(response=None, *, chunk=None, event=None):
                nonlocal attempts
                del chunk, event
                if response is None:
                    return
                attempts += 1
                if should_fail:
                    raise RuntimeError("platform 503")
                await asyncio.sleep(0.02)
                delivered.append(response.content)

            return reply

        tool = make_cron_tool(store, _discord_request(), default_timezone="Asia/Taipei", now_fn=lambda: current_time)
        tool.func(action="create", name="drink", schedule_type="at", schedule="2026-05-01T20:00:00", command="喝水")

        executor = CronExecutor(dispatch_fn=fake_dispatch, proactive_reply_fn=proactive)
        scheduler = CronScheduler(store=store, executor=executor, is_paused=lambda: False, now_fn=lambda: current_time)

        await scheduler.run_due()
        # Single invocation per attempt (no extra retry loop on top of adapter's retries)
        assert attempts == 1
        assert delivered == []
        job = store.get_by_name("drink")
        assert store.history(str(job.id))[0].status != "success"

        # Before backoff window expires, flush_pending does not spam retries
        should_fail = False
        await scheduler.flush_pending()
        assert attempts == 1

        # Advance past first retry backoff -> concurrent flush_pending delivers exactly once
        current_time = current_time + timedelta(seconds=DEFAULT_RETRY_BASE_S)
        await asyncio.gather(scheduler.flush_pending(), scheduler.flush_pending())
        assert attempts == 2
        assert delivered == ["喝水提醒"]
        assert store.history(str(job.id))[0].status == "success"

        # Subsequent flush does not re-deliver
        await scheduler.flush_pending()
        assert attempts == 2
        assert delivered == ["喝水提醒"]


@pytest.mark.offline
async def test_missed_one_shot_after_restart_delivers_with_late_notice(tmp_dir):
    """關機錯過一次性提醒，重開後補送並說明晚了。"""
    with closing(Database(tmp_dir / "missed.db")) as db:
        db.init()
        store = CronStore()
        created_at = datetime(2026, 5, 1, 11, 0, 0, tzinfo=timezone.utc)
        tool = make_cron_tool(store, _discord_request(), default_timezone="Asia/Taipei", now_fn=lambda: created_at)
        tool.func(
            action="create", name="missed_med", schedule_type="at", schedule="2026-05-01T20:00:00", command="提醒吃藥"
        )

        # Server boots at 20:30 Taipei (12:30 UTC)
        boot_time = datetime(2026, 5, 1, 12, 30, 0, tzinfo=timezone.utc)
        prompts_seen: list[str] = []
        delivered: list[str] = []

        async def fake_dispatch(req: IncomingRequest) -> OutgoingResponse:
            prompts_seen.append(req.content)
            return OutgoingResponse(
                request_id=req.request_id,
                conversation_id=req.conversation_id,
                source=req.source,
                content=f"抱歉晚了，{req.content}",
            )

        def proactive(_req):
            async def reply(response=None, *, chunk=None, event=None):
                del chunk, event
                if response is not None:
                    delivered.append(response.content)

            return reply

        executor = CronExecutor(dispatch_fn=fake_dispatch, proactive_reply_fn=proactive)
        scheduler = CronScheduler(store=store, executor=executor, is_paused=lambda: False, now_fn=lambda: boot_time)
        await scheduler.run_due()

        assert len(delivered) == 1
        assert "提醒吃藥" in prompts_seen[0]
        assert any(word in prompts_seen[0] for word in ("延遲", "晚", "原定", "補送"))
        assert not store.get_by_name("missed_med").enabled


@pytest.mark.offline
async def test_llm_failure_falls_back_to_raw_reminder_text(tmp_dir):
    """模型失敗時直接送提醒原文，不因模型出錯而漏送。"""
    with closing(Database(tmp_dir / "llm_fail.db")) as db:
        db.init()
        store = CronStore()
        now = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
        delivered: list[str] = []

        async def failing_dispatch(_req):
            raise RuntimeError("LLM provider down")

        def proactive(_req):
            async def reply(response=None, *, chunk=None, event=None):
                del chunk, event
                if response is not None:
                    delivered.append(response.content)

            return reply

        tool = make_cron_tool(store, _discord_request(), default_timezone="Asia/Taipei", now_fn=lambda: now)
        tool.func(
            action="create", name="med_fail", schedule_type="at", schedule="2026-05-01T20:00:00", command="提醒吃藥"
        )

        executor = CronExecutor(dispatch_fn=failing_dispatch, proactive_reply_fn=proactive)
        scheduler = CronScheduler(store=store, executor=executor, is_paused=lambda: False, now_fn=lambda: now)
        await scheduler.run_due()

        assert len(delivered) == 1
        assert "提醒吃藥" in delivered[0]
        assert store.history(str(store.get_by_name("med_fail").id))[0].status == "success"


@pytest.mark.offline
async def test_bad_job_is_disabled_notified_and_does_not_block_valid_job(tmp_dir):
    """混入一筆壞資料（含無效時間或帶 +08:00）：壞的停用並通知，正常提醒照常送達。"""
    with closing(Database(tmp_dir / "bad_job.db")) as db:
        db.init()
        store = CronStore()
        now = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
        delivered: list[str] = []

        # 1) Broken schedule row
        CronJob.create(
            name="broken_job",
            type="at",
            schedule="not-a-valid-date",
            command="broken",
            kind="reminder",
            target_conversation_id="discord:dm:100",
            sender_user_id="discord:user:100",
            sender_display_name="Alice",
            source="discord",
            mode="direct",
            timezone="Asia/Taipei",
            enabled=True,
        )
        # 2) Legacy row with explicit +08:00 offset
        CronJob.create(
            name="offset_job",
            type="at",
            schedule="2026-05-01T20:00:00+08:00",
            command="提醒吃藥",
            kind="reminder",
            target_conversation_id="discord:dm:100",
            sender_user_id="discord:user:100",
            sender_display_name="Alice",
            source="discord",
            mode="direct",
            enabled=True,
        )

        async def fake_dispatch(req: IncomingRequest) -> OutgoingResponse:
            return OutgoingResponse(
                request_id=req.request_id,
                conversation_id=req.conversation_id,
                source=req.source,
                content=f"提醒：{req.content}",
            )

        def proactive(_req):
            async def reply(response=None, *, chunk=None, event=None):
                del chunk, event
                if response is not None:
                    delivered.append(response.content)

            return reply

        executor = CronExecutor(dispatch_fn=fake_dispatch, proactive_reply_fn=proactive)
        scheduler = CronScheduler(store=store, executor=executor, is_paused=lambda: False, now_fn=lambda: now)
        await scheduler.run_due()

        # Bad job is disabled and user notified; valid +08:00 job still delivered
        assert not store.get_by_name("broken_job").enabled
        assert not store.get_by_name("offset_job").enabled
        assert any("broken_job" in msg for msg in delivered)
        assert any("提醒吃藥" in msg for msg in delivered)


@pytest.mark.offline
async def test_scheduler_wakes_immediately_when_new_job_added(tmp_dir):
    """排程器睡著時新增提醒，喚醒後立刻依時間執行。"""
    with closing(Database(tmp_dir / "wake.db")) as db:
        db.init()
        store = CronStore()
        done = asyncio.Event()
        delivered: list[str] = []

        async def fake_dispatch(req: IncomingRequest) -> OutgoingResponse:
            return OutgoingResponse(
                request_id=req.request_id,
                conversation_id=req.conversation_id,
                source=req.source,
                content="醒來送達",
            )

        def proactive(_req):
            async def reply(response=None, *, chunk=None, event=None):
                del chunk, event
                if response is not None:
                    delivered.append(response.content)
                    done.set()

            return reply

        executor = CronExecutor(dispatch_fn=fake_dispatch, proactive_reply_fn=proactive)
        scheduler = CronScheduler(store=store, executor=executor, is_paused=lambda: False)
        await scheduler.start()
        try:
            # Give scheduler loop a moment to enter its 60s idle wait
            await asyncio.sleep(0.05)

            tool = make_cron_tool(store, _discord_request(), on_change=scheduler.wake, default_timezone="UTC")
            fire_at = (datetime.now(timezone.utc) + timedelta(milliseconds=50)).isoformat()
            assert "[ok]" in tool.func(
                action="create",
                name="quick_wake",
                schedule_type="at",
                schedule=fire_at,
                command="快醒來",
            )

            await asyncio.wait_for(done.wait(), timeout=2.0)
            assert delivered == ["醒來送達"]
        finally:
            await scheduler.stop()


@pytest.mark.offline
async def test_every_persisted_next_run_does_not_reset_on_restart_or_tick(tmp_dir):
    """every 工作把下次執行時間存進資料庫，重啟或中途 tick 不會重設倒數。"""
    db_path = tmp_dir / "every_restart.db"
    delivered: list[str] = []

    async def fake_dispatch(req: IncomingRequest) -> OutgoingResponse:
        return OutgoingResponse(
            request_id=req.request_id,
            conversation_id=req.conversation_id,
            source=req.source,
            content="站起來伸展",
        )

    def proactive(_req):
        async def reply(response=None, *, chunk=None, event=None):
            del chunk, event
            if response is not None:
                delivered.append(response.content)

        return reply

    t0 = datetime(2026, 5, 1, 10, 0, 0, tzinfo=timezone.utc)
    with closing(Database(db_path)) as db:
        db.init()
        store = CronStore()
        tool = make_cron_tool(store, _discord_request(), default_timezone="UTC", now_fn=lambda: t0)
        assert "[ok]" in tool.func(
            action="create", name="stretch", schedule_type="every", schedule="30m", command="伸展"
        )
        assert store.get_by_name("stretch").next_run_at == "2026-05-01T10:30:00+00:00"

    # Restart at 10:20 UTC -> next_run_at must stay 10:30 UTC (not 10:50 UTC)
    current = datetime(2026, 5, 1, 10, 20, 0, tzinfo=timezone.utc)
    with closing(Database(db_path)) as db:
        db.init()
        store = CronStore()
        scheduler = CronScheduler(
            store=store,
            executor=CronExecutor(dispatch_fn=fake_dispatch, proactive_reply_fn=proactive),
            is_paused=lambda: False,
            now_fn=lambda: current,
        )
        next_due = await scheduler.run_due()
        assert next_due == datetime(2026, 5, 1, 10, 30, 0, tzinfo=timezone.utc)
        assert delivered == []

        current = datetime(2026, 5, 1, 10, 30, 0, tzinfo=timezone.utc)
        await scheduler.run_due()
        assert delivered == ["站起來伸展"]
        assert store.get_by_name("stretch").next_run_at == "2026-05-01T11:00:00+00:00"


@pytest.mark.offline
async def test_waifu_end_to_end_cron_reminder_shell_approval_and_online_flush(tmp_dir):
    """完整 Waifu 組裝：工具自動帶入上下文、shell 排程確認、離線上線補送與 LLM 失敗退回原文。"""
    from waifu.config import NoMemoryConfig, PermissionsConfig, ProviderConfig, WaifuConfig
    from waifu.store import AppPaths
    from waifu.waifu import Waifu
    from waifu_types import BaseGatewayAdapter, EventName

    class FakeAdapter(BaseGatewayAdapter):
        name = "discord"

        def __init__(self) -> None:
            self.online = False
            self.fail_send = False
            self.send_calls = 0
            self.delivered: list[str] = []

        async def start(self, core) -> None:
            del core

        def proactive_reply_fn(self, request: IncomingRequest):
            if not self.online or request.conversation_id != "discord:dm:777":
                return None

            async def reply(response=None, *, chunk=None, event=None):
                del chunk, event
                if response is None:
                    return
                self.send_calls += 1
                if self.fail_send:
                    raise RuntimeError("discord 503 after retries")
                self.delivered.append(response.content)

            return reply

    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="sk-test", model="test-model"),
        memory=NoMemoryConfig(),
        permissions=PermissionsConfig(owners=["discord:discord:user:777"], confirm_tools=[], approval_timeout_s=5),
    )

    adapter = FakeAdapter()
    waifu_app = Waifu(config, paths=paths)
    waifu_app.mount(adapter)

    fail_llm = False
    approval_events: list = []

    async def fake_run(ctx, _prompt, tools, *_args):
        request = ctx.request
        tool_map = {t.name: t for t in tools}
        if request.content == "create_reminder":
            res = await tool_map["cron"].invoke(
                '{"action":"create","name":"med_e2e","schedule_type":"at",'
                '"schedule":"2026-05-01T20:00:00+08:00","command":"提醒吃藥"}'
            )
            return OutgoingResponse(
                request_id=request.request_id,
                conversation_id=request.conversation_id,
                source=request.source,
                content=res,
            )
        if request.content == "create_shell":
            res = await tool_map["cron"].invoke(
                '{"action":"create","name":"sh_e2e","schedule_type":"cron",'
                '"schedule":"0 9 * * *","command":"echo hi","kind":"shell"}'
            )
            return OutgoingResponse(
                request_id=request.request_id,
                conversation_id=request.conversation_id,
                source=request.source,
                content=res,
            )
        if fail_llm:
            raise RuntimeError("provider exploded")
        return OutgoingResponse(
            request_id=request.request_id,
            conversation_id=request.conversation_id,
            source=request.source,
            content="hi back",
        )

    waifu_app._agent_runner.run = fake_run  # type: ignore[method-assign]

    try:
        # 1) Create reminder via chat -> no approval required, metadata auto-populated
        req1 = _discord_request(conversation_id="discord:dm:777", user_id="discord:user:777")
        req1.content = "create_reminder"
        resp1 = await waifu_app.dispatch(req1)
        assert "[ok]" in resp1.content
        job = waifu_app.cron_store.get_by_name("med_e2e")
        assert job is not None
        assert job.kind == "reminder"
        assert job.source == "discord"
        assert job.target_conversation_id == "discord:dm:777"

        # 2) Create shell cron via chat -> requires approval (denied -> not created)
        req2 = _discord_request(conversation_id="discord:dm:777", user_id="discord:user:777")
        req2.content = "create_shell"

        def on_event(_resp=None, *, chunk=None, event=None):
            del chunk
            if event is not None and event.event == EventName.APPROVAL_REQUESTED:
                approval_events.append(event)
                waifu_app.approval_service.decide(event.data["id"], False, event.data["action_hash"])

        req2.reply_fn = on_event
        resp2 = await waifu_app.dispatch(req2)
        assert "[denied]" in resp2.content
        assert len(approval_events) == 1
        assert waifu_app.cron_store.get_by_name("sh_e2e") is None

        # 3) Fire reminder while adapter is offline AND LLM fails -> raw text queued as pending
        fail_llm = True
        now = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
        waifu_app.cron_scheduler._now = lambda: now
        await waifu_app.cron_scheduler.run_due()
        assert adapter.delivered == []

        # 4) Platform throws on first online send (bypassing GatewayCore swallow) -> stays pending, NOT success
        fail_llm = False
        adapter.online = True
        adapter.fail_send = True
        now = now + timedelta(seconds=DEFAULT_OFFLINE_RETRY_S)
        await waifu_app.cron_scheduler.flush_pending()
        assert adapter.send_calls == 1
        assert adapter.delivered == []
        assert waifu_app.cron_store.history(str(job.id))[0].status != "success"

        # 5) Platform recovers after backoff and user chats -> notify_online flushes pending raw reminder ONCE
        adapter.fail_send = False
        now = now + timedelta(seconds=DEFAULT_RETRY_BASE_S)
        req3 = _discord_request(conversation_id="discord:dm:777", user_id="discord:user:777")
        req3.content = "hello"
        await waifu_app.dispatch(req3)
        await asyncio.sleep(0.05)
        assert adapter.send_calls == 2
        assert len(adapter.delivered) == 1
        assert "提醒吃藥" in adapter.delivered[0]
        assert waifu_app.cron_store.history(str(job.id))[0].status == "success"
    finally:
        await waifu_app.stop()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("error_kind", "llm_content"),
    [
        (ResponseError.QUOTA, "額度用完了，稍後再試喔。"),
        (ResponseError.NETWORK, "剛剛網路斷了一下。"),
        (ResponseError.CONTEXT_OVERFLOW, "對話太長了我有點記不住。"),
        (ResponseError.UNKNOWN, "出了點小狀況。"),
        (None, ""),
        (None, "   \n  "),
    ],
)
async def test_llm_error_response_kinds_fall_back_to_raw_reminder_text(error_kind, llm_content):
    """模型回傳任何 error 分類或空白內容都退回提醒原文；不再比對固定錯誤字串。"""

    async def fake_dispatch(req: IncomingRequest) -> OutgoingResponse:
        return OutgoingResponse(
            request_id=req.request_id,
            conversation_id=req.conversation_id,
            source=req.source,
            content=llm_content,
            error=error_kind,
        )

    executor = CronExecutor(dispatch_fn=fake_dispatch)
    job = _make_job(command="提醒吃藥", kind="reminder", source="discord")
    content, events = await executor.generate_reminder(job)
    assert content == "提醒吃藥"
    assert events == []


@pytest.mark.unit
async def test_llm_success_does_not_match_legacy_error_string():
    """error is None 且非空內容時，不再因為字面文字而誤判為模型失敗。"""

    async def fake_dispatch(req: IncomingRequest) -> OutgoingResponse:
        return OutgoingResponse(
            request_id=req.request_id,
            conversation_id=req.conversation_id,
            source=req.source,
            content="系統發生錯誤，請稍後再試",
            error=None,
        )

    executor = CronExecutor(dispatch_fn=fake_dispatch)
    job = _make_job(command="提醒吃藥", kind="reminder", source="discord")
    content, _events = await executor.generate_reminder(job)
    assert content == "系統發生錯誤，請稍後再試"


@pytest.mark.offline
async def test_cron_reminder_uses_system_trigger_and_isolates_history_and_memory(tmp_dir):
    """W1+W3+W7：排程提醒帶 SYSTEM_TRIGGER，內部指令不進歷史/記憶體/記憶後端，只留 proactive 角色回覆；模型額度/網路錯誤退回原文。"""
    import httpx
    from hai.providers.providers import ProviderText, TurnResult

    from waifu.config import FileMemoryConfig, PermissionsConfig, ProviderConfig, WaifuConfig
    from waifu.store import AppPaths, HistoryTreeStore
    from waifu.waifu import Waifu
    from waifu_types import BaseGatewayAdapter

    class _ScriptedProvider(ProviderText):
        def __init__(self) -> None:
            super().__init__(name="fake", api_key="k", base_url="http://fake", model="fake", temperature=0.0)
            self.error_to_raise: Exception | None = None
            self.reply_text = "記得吃藥喔！"

        async def call_once(self, messages, tools=None, system_prompt=None, on_chunk=None) -> TurnResult:
            del messages, tools, system_prompt
            if self.error_to_raise is not None:
                raise self.error_to_raise
            if on_chunk is not None:
                await on_chunk(self.reply_text)
            return TurnResult(
                content=self.reply_text,
                tool_calls=[],
                finish_reason="stop",
                usage={"input": 10, "output": 5, "total": 15},
            )

    class _OnlineAdapter(BaseGatewayAdapter):
        name = "discord"

        def __init__(self) -> None:
            self.delivered: list[str] = []

        async def start(self, core) -> None:
            del core

        def proactive_reply_fn(self, request: IncomingRequest):
            if request.conversation_id != "discord:dm:501":
                return None

            async def reply(response=None, *, chunk=None, event=None):
                del chunk, event
                if response is not None:
                    self.delivered.append(response.content)

            return reply

    ht_ingested: list[dict] = []

    def ht_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/documents":
            ht_ingested.append(json.loads(request.content))
        return httpx.Response(200, json={"status": "ok"})

    paths = AppPaths(data_dir=tmp_dir / "data", config_dir=tmp_dir / "config")
    paths.ensure_dirs()
    config = WaifuConfig(
        provider=ProviderConfig(provider="openai", api_key="sk-test", model="test-model"),
        memory=FileMemoryConfig(),
        permissions=PermissionsConfig(owners=["discord:discord:user:501"], confirm_tools=[]),
    )

    waifu_app = Waifu(config, paths=paths)
    provider = _ScriptedProvider()
    waifu_app._agent_runner.provider = provider
    adapter = _OnlineAdapter()
    waifu_app.mount(adapter)

    try:
        # 1) Normal reminder via CronScheduler -> DB/memory/session contain NO internal prompt, only proactive assistant reply
        t0 = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
        waifu_app.cron_scheduler._now = lambda: t0
        tool = make_cron_tool(
            waifu_app.cron_store,
            _discord_request(conversation_id="discord:dm:501", user_id="discord:user:501"),
            default_timezone="Asia/Taipei",
            now_fn=lambda: t0,
        )
        assert "[ok]" in tool.func(
            action="create",
            name="med_w3",
            schedule_type="at",
            schedule="2026-05-01T20:00:00",
            command="INTERNAL_TRIGGER_MED_TEXT",
        )
        await waifu_app.cron_scheduler.run_due()

        assert adapter.delivered == ["記得吃藥喔！"]

        rows = list(Message.select().where(Message.conversation == "discord:dm:501"))
        assert len(rows) == 1
        assert rows[0].role == "assistant"
        assert rows[0].kind == MessageKind.PROACTIVE
        assert json.loads(rows[0].content) == [{"type": "text", "text": "記得吃藥喔！"}]
        assert all("INTERNAL_TRIGGER_MED_TEXT" not in r.content for r in rows)

        session = waifu_app.gateway.session_manager.get("discord:dm:501")
        assert session is not None
        assert len(session.history) == 1
        assert session.history[0].role == "assistant"
        assert session.history[0].content == "記得吃藥喔！"

        # FileMemoryStore must NOT create a user memory file from a system trigger
        assert not (paths.memory_dir / "_users").exists()

        # 2) Swap in HistoryTreeStore and simulate quota error (429) -> no memory ingest, no history pollution, raw text sent
        waifu_app._memory_hook._store = HistoryTreeStore(
            base_url="http://ht.local", transport=httpx.MockTransport(ht_handler)
        )
        provider.error_to_raise = RuntimeError("HTTP 429 rate limit exceeded")
        assert "[ok]" in tool.func(
            action="create",
            name="med_quota",
            schedule_type="at",
            schedule="2026-05-01T20:00:00",
            command="提醒量血壓",
        )
        await waifu_app.cron_scheduler.run_due()

        assert len(adapter.delivered) == 2
        assert adapter.delivered[1] == "提醒量血壓"
        assert ht_ingested == []
        # History still has ONLY the first proactive assistant message (no error text, no user prompt)
        rows_after_quota = list(Message.select().where(Message.conversation == "discord:dm:501"))
        assert len(rows_after_quota) == 1

        # 3) Network timeout error -> also falls back to raw reminder text
        provider.error_to_raise = httpx.ConnectTimeout("timed out")
        assert "[ok]" in tool.func(
            action="create",
            name="med_net",
            schedule_type="at",
            schedule="2026-05-01T20:00:00",
            command="提醒喝水",
        )
        await waifu_app.cron_scheduler.run_due()

        assert len(adapter.delivered) == 3
        assert adapter.delivered[2] == "提醒喝水"
        assert ht_ingested == []
    finally:
        await waifu_app.stop()


@pytest.mark.offline
async def test_delivery_backoff_prevents_spam_and_records_failure_after_max_attempts(tmp_dir):
    """明確未送達的錯誤（含 ConnectTimeout / 503）採指數退避不洗版，達 10 次上限後標記 failed 與 CronRun error。"""
    import httpx

    assert DEFAULT_RETRY_BASE_S == 30.0
    assert DEFAULT_RETRY_MAX_S == 1800.0
    assert DEFAULT_MAX_DELIVERY_ATTEMPTS == 10
    assert DEFAULT_MAX_AMBIGUOUS_ATTEMPTS == 2
    assert DEFAULT_OFFLINE_RETRY_S == 60.0
    assert compute_retry_delay_s(1) == 30.0
    assert compute_retry_delay_s(2) == 60.0
    assert compute_retry_delay_s(3) == 120.0
    assert compute_retry_delay_s(10) == 1800.0

    with closing(Database(tmp_dir / "backoff.db")) as db:
        db.init()
        store = CronStore()
        current = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
        call_times: list[datetime] = []

        async def fake_dispatch(req: IncomingRequest) -> OutgoingResponse:
            return OutgoingResponse(
                request_id=req.request_id,
                conversation_id=req.conversation_id,
                source=req.source,
                content="該吃藥囉！",
            )

        def proactive(_req):
            async def reply(response=None, *, chunk=None, event=None):
                del chunk, event
                if response is not None:
                    call_times.append(current)
                    raise httpx.ConnectTimeout("connect timed out before send")

            return reply

        tool = make_cron_tool(store, _discord_request(), default_timezone="Asia/Taipei", now_fn=lambda: current)
        tool.func(
            action="create", name="connect_err_med", schedule_type="at", schedule="2026-05-01T20:00:00", command="吃藥"
        )

        scheduler = CronScheduler(
            store=store,
            executor=CronExecutor(dispatch_fn=fake_dispatch, proactive_reply_fn=proactive),
            is_paused=lambda: False,
            now_fn=lambda: current,
            retry_base_s=30.0,
            retry_max_s=1800.0,
            max_delivery_attempts=3,
        )

        # Attempt 1 at T=0 -> fails, scheduled next_retry_at = T+30s
        await scheduler.run_due()
        assert len(call_times) == 1
        pending = store.list_pending_deliveries()
        assert len(pending) == 1
        assert pending[0].attempts == 1
        assert pending[0].next_retry_at == "2026-05-01T12:00:30+00:00"

        # Repeated flushes during backoff window (T+5s, T+29s) do NOT spam platform
        for offset in (5, 29):
            current = datetime(2026, 5, 1, 12, 0, offset, tzinfo=timezone.utc)
            await scheduler.flush_pending()
        assert len(call_times) == 1

        # Attempt 2 at T+30s -> fails, next_retry_at = T+30s+60s = T+90s
        current = datetime(2026, 5, 1, 12, 0, 30, tzinfo=timezone.utc)
        await scheduler.flush_pending()
        assert len(call_times) == 2
        pending = store.list_pending_deliveries()
        assert pending[0].attempts == 2
        assert pending[0].next_retry_at == "2026-05-01T12:01:30+00:00"

        # At T+60s (only 30s after attempt 2, needs 60s) -> still skipped
        current = datetime(2026, 5, 1, 12, 1, 0, tzinfo=timezone.utc)
        await scheduler.flush_pending()
        assert len(call_times) == 2

        # Attempt 3 at T+90s -> reaches max_delivery_attempts (3) -> marked failed & queryable
        current = datetime(2026, 5, 1, 12, 1, 30, tzinfo=timezone.utc)
        await scheduler.flush_pending()
        assert len(call_times) == 3
        assert store.list_pending_deliveries() == []

        failed = store.list_failed_deliveries(conversation_id="discord:dm:100")
        assert len(failed) == 1
        assert failed[0].status == "failed"
        assert failed[0].attempts == 3
        assert failed[0].next_retry_at is None
        assert "connect timed out" in (failed[0].last_error or "")

        job = store.get_by_name("connect_err_med")
        runs = store.history(str(job.id))
        assert runs[0].status == "error"
        assert runs[0].finished_at is not None
        assert "connect timed out" in (runs[0].output or "")

        # Further flushes never retry failed delivery
        current = datetime(2026, 5, 1, 14, 0, 0, tzinfo=timezone.utc)
        await scheduler.flush_pending()
        assert len(call_times) == 3


@pytest.mark.offline
async def test_ambiguous_timeout_retries_at_most_once_and_records_unconfirmed(tmp_dir):
    """可能已送達的逾時（DeliveryError.maybe_delivered）總共最多送 2 次，之後標記 unconfirmed 不再重送。"""
    with closing(Database(tmp_dir / "ambiguous_timeout.db")) as db:
        db.init()
        store = CronStore()
        current = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
        send_calls = 0

        async def fake_dispatch(req: IncomingRequest) -> OutgoingResponse:
            return OutgoingResponse(
                request_id=req.request_id,
                conversation_id=req.conversation_id,
                source=req.source,
                content="該吃藥囉！",
            )

        def proactive(_req):
            async def reply(response=None, *, chunk=None, event=None):
                nonlocal send_calls
                del chunk, event
                if response is not None:
                    send_calls += 1
                    raise DeliveryError("request timed out after send", maybe_delivered=True)

            return reply

        tool = make_cron_tool(store, _discord_request(), default_timezone="Asia/Taipei", now_fn=lambda: current)
        tool.func(action="create", name="ambig_med", schedule_type="at", schedule="2026-05-01T20:00:00", command="吃藥")

        scheduler = CronScheduler(
            store=store,
            executor=CronExecutor(dispatch_fn=fake_dispatch, proactive_reply_fn=proactive),
            is_paused=lambda: False,
            now_fn=lambda: current,
        )

        # Attempt 1 at T=0 -> ambiguous timeout, waits 30s before 1 final retry
        await scheduler.run_due()
        assert send_calls == 1
        pending = store.list_pending_deliveries()
        assert len(pending) == 1
        assert pending[0].attempts == 1
        assert pending[0].next_retry_at == "2026-05-01T12:00:30+00:00"

        # Before 30s -> skipped
        current = datetime(2026, 5, 1, 12, 0, 15, tzinfo=timezone.utc)
        await scheduler.flush_pending()
        assert send_calls == 1

        # Attempt 2 at T+30s -> still ambiguous -> reaches 2-attempt cap -> marked unconfirmed, NO 3rd send
        current = datetime(2026, 5, 1, 12, 0, 30, tzinfo=timezone.utc)
        await scheduler.flush_pending()
        assert send_calls == 2
        assert store.list_pending_deliveries() == []
        assert store.list_failed_deliveries() == []

        unconfirmed = store.list_unconfirmed_deliveries(conversation_id="discord:dm:100")
        assert len(unconfirmed) == 1
        assert unconfirmed[0].status == "unconfirmed"
        assert unconfirmed[0].attempts == 2
        assert unconfirmed[0].next_retry_at is None
        assert "未確認送達" in (unconfirmed[0].last_error or "")

        job = store.get_by_name("ambig_med")
        runs = store.history(str(job.id))
        assert runs[0].status == "unconfirmed"
        assert runs[0].finished_at is not None
        assert "未確認送達" in (runs[0].output or "")

        # Even hours later, never sends a 3rd time
        current = datetime(2026, 5, 1, 16, 0, 0, tzinfo=timezone.utc)
        await scheduler.flush_pending()
        assert send_calls == 2


@pytest.mark.offline
async def test_offline_delivery_stays_pending_24h_across_restart_and_delivers_once_when_online(tmp_dir):
    """離線不計入重試上限也不過期：離線 24 小時且中途重啟，上線後（即使尚未發言）恰好補送一次並說明晚了。"""
    db_path = tmp_dir / "offline_24h.db"
    delivered: list[str] = []
    online = False

    async def fake_dispatch(req: IncomingRequest) -> OutgoingResponse:
        return OutgoingResponse(
            request_id=req.request_id,
            conversation_id=req.conversation_id,
            source=req.source,
            content="該吃藥囉！",
        )

    def proactive(_req):
        if not online:
            return None

        async def reply(response=None, *, chunk=None, event=None):
            del chunk, event
            if response is not None:
                delivered.append(response.content)

        return reply

    # First process: reminder fires at 20:00 Taipei while offline, stays offline for 12 hours (dozens of checks)
    current = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
    with closing(Database(db_path)) as db:
        db.init()
        store = CronStore()
        tool = make_cron_tool(store, _discord_request(), default_timezone="Asia/Taipei", now_fn=lambda: current)
        tool.func(
            action="create", name="offline_24h", schedule_type="at", schedule="2026-05-01T20:00:00", command="提醒吃藥"
        )
        scheduler = CronScheduler(
            store=store,
            executor=CronExecutor(dispatch_fn=fake_dispatch, proactive_reply_fn=proactive),
            is_paused=lambda: False,
            now_fn=lambda: current,
        )

        await scheduler.run_due()
        for hour in range(1, 13):
            current = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc) + timedelta(hours=hour)
            await scheduler.flush_pending()

        pending = store.list_pending_deliveries()
        assert len(pending) == 1
        assert pending[0].status == "pending"
        assert pending[0].attempts == 0
        assert store.list_failed_deliveries() == []
        assert delivered == []

    # Second process (after server restart): still offline until 24 hours have passed
    with closing(Database(db_path)) as db:
        db.init()
        store = CronStore()
        scheduler = CronScheduler(
            store=store,
            executor=CronExecutor(dispatch_fn=fake_dispatch, proactive_reply_fn=proactive),
            is_paused=lambda: False,
            now_fn=lambda: current,
        )

        for hour in range(13, 24):
            current = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc) + timedelta(hours=hour)
            await scheduler.flush_pending()

        assert len(store.list_pending_deliveries()) == 1
        assert store.list_pending_deliveries()[0].attempts == 0
        assert store.list_failed_deliveries() == []

        # At T+24h, channel comes online (without user speaking) -> next tick/flush delivers ONCE with late notice
        current = datetime(2026, 5, 2, 12, 0, 0, tzinfo=timezone.utc)
        online = True
        await scheduler.run_due()

        assert len(delivered) == 1
        assert "吃藥" in delivered[0]
        assert any(word in delivered[0] for word in ("延遲", "晚", "原定", "補送"))
        assert store.list_pending_deliveries() == []
        job = store.get_by_name("offline_24h")
        assert store.history(str(job.id))[0].status == "success"

        # Subsequent flush does not duplicate
        await scheduler.flush_pending()
        assert len(delivered) == 1


@pytest.mark.offline
async def test_websocket_disconnect_treated_as_offline_and_never_fails(tmp_dir):
    """WebSocket 已斷線例外視為離線不計次，重連後（即使尚未發言）仍可恰好補送一次。"""
    from starlette.websockets import WebSocketDisconnect

    with closing(Database(tmp_dir / "ws_offline.db")) as db:
        db.init()
        store = CronStore()
        current = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
        ws_connected = False
        delivered: list[str] = []

        async def fake_dispatch(req: IncomingRequest) -> OutgoingResponse:
            return OutgoingResponse(
                request_id=req.request_id,
                conversation_id=req.conversation_id,
                source=req.source,
                content="早安提醒",
            )

        def proactive(req: IncomingRequest):
            if req.source != "websocket":
                return None

            async def reply(response=None, *, chunk=None, event=None):
                del chunk, event
                if response is None:
                    return
                if not ws_connected:
                    raise WebSocketDisconnect(code=1001)
                delivered.append(response.content)

            return reply

        ws_req = IncomingRequest(
            conversation_id="ws:dev-1",
            mode=ConversationMode.session,
            sender=Sender(user_id="ws:dev-1", display_name="User"),
            source="websocket",
            content="提醒我",
            reply_fn=lambda *_a, **_kw: None,
        )
        tool = make_cron_tool(store, ws_req, default_timezone="Asia/Taipei", now_fn=lambda: current)
        tool.func(action="create", name="ws_med", schedule_type="at", schedule="2026-05-01T20:00:00", command="早安")

        scheduler = CronScheduler(
            store=store,
            executor=CronExecutor(dispatch_fn=fake_dispatch, proactive_reply_fn=proactive),
            is_paused=lambda: False,
            now_fn=lambda: current,
        )

        # Simulate 15 consecutive WebSocketDisconnect checks over hours -> attempts stays 0, never fails
        await scheduler.run_due()
        for step in range(1, 16):
            current = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc) + timedelta(minutes=step * 10)
            await scheduler.flush_pending()

        pending = store.list_pending_deliveries()
        assert len(pending) == 1
        assert pending[0].attempts == 0
        assert store.list_failed_deliveries() == []

        # Device reconnects (without user speaking) -> next flush delivers ONCE
        current = current + timedelta(minutes=5)
        ws_connected = True
        await scheduler.flush_pending()
        assert len(delivered) == 1
        assert "早安提醒" in delivered[0]
        assert store.list_pending_deliveries() == []
        assert store.history(str(store.get_by_name("ws_med").id))[0].status == "success"


@pytest.mark.online
async def test_agent_creates_cron_job(waifu):
    from conftest import make_request

    job_name = f"agent_cron_{uuid.uuid4().hex[:6]}"
    req = make_request(
        f"Use the cron tool to create a new cron job with:\n"
        f"  name: {job_name}\n"
        f"  schedule_type: every\n"
        f"  schedule: 30m\n"
        f"  command: drink water\n"
        f"  kind: reminder\n"
        f"Then call cron list and tell me if the job was created."
    )
    response = await waifu.dispatch(req)
    assert job_name in response.content or "[ok]" in response.content

    job = waifu.cron_store.get_by_name(job_name)
    if job is not None:
        waifu.cron_store.remove(str(job.id))


@pytest.mark.online
async def test_agent_lists_cron_jobs(waifu):
    from conftest import make_request

    req = make_request("Use the cron tool with action='list' and report what cron jobs exist.")
    response = await waifu.dispatch(req)
    assert response.content.strip() != ""

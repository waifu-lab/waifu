import asyncio
import sys
import uuid
from contextlib import closing
from datetime import datetime, timedelta, timezone

import pytest

from waifu.cron.executor import CronExecutor
from waifu.cron.schedule import compute_next_run, parse_timestamp, resolve_timezone
from waifu.cron.scheduler import CronScheduler
from waifu.store.cron import CronStore
from waifu.store.models import CronDelivery, CronJob, CronRun, Database
from waifu.tool.cron import make_cron_tool
from waifu_types import ConversationMode, IncomingRequest, OutgoingResponse, Sender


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
            retry_interval_s=0.05,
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

        # Concurrent flush_pending calls only invoke reply_fn once and deliver exactly once
        should_fail = False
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
        waifu_app.cron_scheduler._now = lambda: datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
        await waifu_app.cron_scheduler.run_due()
        assert adapter.delivered == []

        # 4) Platform throws on first online send (bypassing GatewayCore swallow) -> stays pending, NOT success
        fail_llm = False
        adapter.online = True
        adapter.fail_send = True
        await waifu_app.cron_scheduler.flush_pending()
        assert adapter.send_calls == 1
        assert adapter.delivered == []
        assert waifu_app.cron_store.history(str(job.id))[0].status != "success"

        # 5) Platform recovers and user chats -> notify_online flushes pending raw reminder ONCE and marks success
        adapter.fail_send = False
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

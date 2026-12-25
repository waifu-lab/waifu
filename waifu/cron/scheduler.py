import asyncio
from datetime import datetime
from typing import TYPE_CHECKING, Callable, Optional

from waifu.cron.executor import REMINDER_KINDS, target_metadata_for_job
from waifu.cron.schedule import advance_next_run, due_time_for_job, format_utc, utc_now
from waifu.logger import logger
from waifu_types import Event, IncomingRequest

if TYPE_CHECKING:
    from waifu.cron.executor import CronExecutor
    from waifu.store.cron import CronStore
    from waifu.store.models import CronDelivery, CronJob

_IDLE_SLEEP_S = 60.0
_DEFAULT_RETRY_INTERVAL_S = 5.0


class CronScheduler:
    def __init__(
        self,
        store: "CronStore",
        executor: "CronExecutor",
        is_paused: Callable[[], bool],
        *,
        now_fn: Callable[[], datetime] = utc_now,
        default_timezone: Optional[str] = None,
        retry_interval_s: float = _DEFAULT_RETRY_INTERVAL_S,
    ) -> None:
        self._store = store
        self._executor = executor
        self._is_paused = is_paused
        self._now = now_fn
        self._default_timezone = default_timezone
        self._retry_interval_s = retry_interval_s
        self._task: Optional[asyncio.Task[None]] = None
        self._wake_event = asyncio.Event()
        self._in_flight: set[str] = set()
        self._delivering: set[str] = set()
        self._bg_tasks: set[asyncio.Task[None]] = set()

    def wake(self) -> None:
        """Wake the scheduler loop immediately after a job is created, modified, enabled, or disabled."""
        self._wake_event.set()

    def notify_online(self, request: IncomingRequest) -> None:
        """Non-blocking trigger to flush pending reminders when a user/conversation becomes active."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if not self._store.list_pending_deliveries(conversation_id=request.conversation_id):
            return
        task = loop.create_task(
            self._flush_pending_safe(conversation_id=request.conversation_id, online_request=request),
            name=f"cron-flush-{request.conversation_id}",
        )
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def start(self) -> None:
        self._task = asyncio.create_task(self._loop(), name="cron-scheduler")
        logger.info("CronScheduler started")

    async def stop(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        for task in list(self._bg_tasks):
            if not task.done():
                task.cancel()
        if self._bg_tasks:
            await asyncio.gather(*self._bg_tasks, return_exceptions=True)
        logger.info("CronScheduler stopped")

    async def _loop(self) -> None:
        while True:
            try:
                await self._tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("CronScheduler tick error, retrying in 60s")
                await self._wait(_IDLE_SLEEP_S)

    async def _wait(self, seconds: float) -> None:
        if seconds <= 0:
            return
        try:
            await asyncio.wait_for(self._wake_event.wait(), timeout=seconds)
        except asyncio.TimeoutError:
            pass

    async def _tick(self) -> None:
        # Clear wake flag before inspecting DB so mutations during inspection are never lost.
        self._wake_event.clear()

        next_time = await self.run_due()
        has_pending = bool(self._store.list_pending_deliveries())

        if next_time is None:
            sleep_secs = self._retry_interval_s if has_pending else _IDLE_SLEEP_S
        else:
            sleep_secs = max(0.0, (next_time - self._now()).total_seconds())
            if has_pending:
                sleep_secs = min(sleep_secs, self._retry_interval_s)

        await self._wait(sleep_secs)

    async def run_due(self) -> Optional[datetime]:
        """Flush pending deliveries, validate/run all due jobs, and return the earliest future due time."""
        await self.flush_pending()

        jobs = self._store.list_enabled()
        if not jobs:
            return None

        now = self._now()
        due_jobs: list[tuple[datetime, "CronJob"]] = []
        future_times: list[datetime] = []

        for job in jobs:
            job_id = str(job.id)
            if job_id in self._in_flight:
                continue
            try:
                due_at = due_time_for_job(job, now, default_tz_name=self._default_timezone)
            except ValueError as exc:
                await self._handle_invalid_job(job, str(exc), now)
                continue

            if not job.next_run_at:
                self._store.set_next_run(job_id, format_utc(due_at))

            if due_at <= now:
                due_jobs.append((due_at, job))
            else:
                future_times.append(due_at)

        if due_jobs:
            await asyncio.gather(*(self._run_job(job, scheduled_at=due_at) for due_at, job in due_jobs))
            self._append_rescheduled_times(due_jobs, future_times)

        return min(future_times) if future_times else None

    def _append_rescheduled_times(
        self,
        due_jobs: list[tuple[datetime, "CronJob"]],
        future_times: list[datetime],
    ) -> None:
        recheck_now = self._now()
        for _, job in due_jobs:
            refreshed = self._store.get(str(job.id))
            if refreshed is None or not bool(refreshed.enabled) or not refreshed.next_run_at:
                continue
            try:
                future_times.append(due_time_for_job(refreshed, recheck_now, self._default_timezone))
            except ValueError:
                pass

    async def flush_pending(
        self,
        conversation_id: Optional[str] = None,
        online_request: Optional[IncomingRequest] = None,
    ) -> int:
        if self._is_paused():
            return 0
        deliveries = self._store.list_pending_deliveries(conversation_id=conversation_id)
        delivered_count = 0
        for delivery in deliveries:
            if await self._deliver_one(delivery, online_request=online_request):
                delivered_count += 1
        return delivered_count

    async def _flush_pending_safe(
        self,
        conversation_id: Optional[str] = None,
        online_request: Optional[IncomingRequest] = None,
    ) -> None:
        try:
            await self.flush_pending(conversation_id=conversation_id, online_request=online_request)
        except Exception:
            logger.exception("CronScheduler: error flushing pending deliveries for {}", conversation_id)

    async def _deliver_one(
        self,
        delivery: "CronDelivery",
        *,
        online_request: Optional[IncomingRequest] = None,
        events: Optional[list[Event]] = None,
    ) -> bool:
        delivery_id = str(delivery.id)
        if delivery_id in self._delivering:
            return False
        self._delivering.add(delivery_id)
        try:
            fresh = self._store.get_delivery(delivery_id)
            if fresh is None or str(fresh.status) != "pending":
                return False
            try:
                confirmed = await self._executor.deliver(
                    fresh,
                    now=self._now(),
                    override_request=online_request,
                    events=events,
                )
            except Exception as exc:
                logger.warning("CronDelivery {} failed on platform {}: {}", delivery_id, fresh.source, exc)
                self._store.mark_delivery_attempt_failed(delivery_id, str(exc))
                return False

            if not confirmed:
                return False

            self._store.mark_delivery_delivered(delivery_id, format_utc(self._now()))
            logger.info("CronDelivery {} confirmed delivered via {}", delivery_id, fresh.source)
            return True
        finally:
            self._delivering.discard(delivery_id)

    async def _handle_invalid_job(self, job: "CronJob", reason: str, now: datetime) -> None:
        job_id = str(job.id)
        logger.warning("CronJob {!r} ({}) is invalid ({}); disabling and notifying", job.name, job_id, reason)
        self._store.disable(job_id)
        run = self._store.start_run(job_id)
        self._store.finish_run(str(run.id), status="error", output=f"invalid schedule/config: {reason}")

        meta = target_metadata_for_job(job)
        if not job.target_conversation_id or meta["source"] == "cron":
            return

        notice = f"排程工作「{job.name}」的設定無效（{reason}），已自動停用。"
        delivery = self._store.enqueue_delivery(
            job_id=job_id,
            run_id=None,
            conversation_id=str(meta["conversation_id"]),
            source=str(meta["source"]),
            mode=str(meta["mode"]),
            sender_user_id=str(meta["sender_user_id"]),
            sender_display_name=str(meta["sender_display_name"]),
            features_json=str(meta["features_json"]),
            content=notice,
            scheduled_at=format_utc(now),
            timezone_name=meta["timezone_name"],
            is_one_shot=False,
        )
        await self._deliver_one(delivery)

    async def _run_job(self, job: "CronJob", *, scheduled_at: datetime) -> None:
        if self._is_paused():
            return
        job_id = str(job.id)
        if job_id in self._in_flight:
            return
        self._in_flight.add(job_id)
        try:
            run = self._store.start_run(job_id)
            run_id = str(run.id)
            logger.info("CronJob {!r} started (kind={})", job.name, job.kind)
            try:
                if str(job.kind) in REMINDER_KINDS:
                    await self._run_reminder_job(job, run_id, scheduled_at)
                else:
                    await self._run_shell_job(job, run_id)
            except asyncio.CancelledError:
                self._store.finish_run(run_id, status="error", output="interrupted")
                raise
            except Exception as exc:
                logger.exception("CronJob {!r} failed", job.name)
                self._store.finish_run(run_id, status="error", output=str(exc))
        finally:
            self._in_flight.discard(job_id)

    async def _run_shell_job(self, job: "CronJob", run_id: str) -> None:
        job_id = str(job.id)
        now = self._now()
        next_run = advance_next_run(job, now, default_tz_name=self._default_timezone)
        if next_run is None:
            self._store.disable(job_id)
        else:
            self._store.set_next_run(job_id, format_utc(next_run))

        output = await self._executor.execute(job)
        self._store.finish_run(run_id, status="success", output=output)
        logger.info("CronJob {!r} finished successfully", job.name)

    async def _run_reminder_job(self, job: "CronJob", run_id: str, scheduled_at: datetime) -> None:
        job_id = str(job.id)
        now = self._now()
        content, events = await self._executor.generate_reminder(job, scheduled_at=scheduled_at, now=now)
        next_run = advance_next_run(job, now, default_tz_name=self._default_timezone)
        is_one_shot = str(job.type) == "at"
        meta = target_metadata_for_job(job)

        # Headless legacy jobs with no target platform complete immediately after dispatch.
        if not self._executor.has_proactive_delivery or meta["source"] == "cron":
            if is_one_shot:
                self._store.disable(job_id)
            elif next_run is not None:
                self._store.set_next_run(job_id, format_utc(next_run))
            self._store.finish_run(run_id, status="success", output=content)
            return

        delivery = self._store.record_delivery_and_advance(
            job_id=job_id,
            run_id=run_id,
            conversation_id=str(meta["conversation_id"]),
            source=str(meta["source"]),
            mode=str(meta["mode"]),
            sender_user_id=str(meta["sender_user_id"]),
            sender_display_name=str(meta["sender_display_name"]),
            features_json=str(meta["features_json"]),
            content=content,
            scheduled_at=format_utc(scheduled_at),
            timezone_name=meta["timezone_name"],
            is_one_shot=is_one_shot,
            next_run_at=format_utc(next_run) if next_run is not None else None,
            disable_job=is_one_shot,
        )
        await self._deliver_one(delivery, events=events)

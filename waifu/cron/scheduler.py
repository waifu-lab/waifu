import asyncio
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Awaitable, Callable, Optional

from waifu.cron.executor import DEFAULT_MISSED_THRESHOLD_S, REMINDER_KINDS, target_metadata_for_job
from waifu.cron.schedule import advance_next_run, due_time_for_job, format_utc, parse_timestamp, utc_now
from waifu.logger import logger
from waifu_types import DeliveryError, Event, IncomingRequest, RequestMeta

if TYPE_CHECKING:
    from waifu.cron.executor import CronExecutor
    from waifu.store.cron import CronStore
    from waifu.store.models import CronDelivery, CronJob

_IDLE_SLEEP_S = 60.0
_OFFLINE_ERROR = "platform offline"
DEFAULT_RETRY_BASE_S = 30.0
DEFAULT_RETRY_MAX_S = 1800.0
DEFAULT_OFFLINE_RETRY_S = 60.0
DEFAULT_MAX_DELIVERY_ATTEMPTS = 10
DEFAULT_MAX_AMBIGUOUS_ATTEMPTS = 2


def _is_websocket_disconnect(source: str, exc: Exception) -> bool:
    if source != "websocket":
        return False
    name = type(exc).__name__
    if name == "WebSocketDisconnect" or name.startswith("ConnectionClosed"):
        return True
    if isinstance(exc, ConnectionError):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return any(word in msg for word in ("close", "disconnect", "not connected"))
    return False


def compute_retry_delay_s(
    attempts: int,
    *,
    base_s: float = DEFAULT_RETRY_BASE_S,
    max_s: float = DEFAULT_RETRY_MAX_S,
) -> float:
    """Exponential backoff delay in seconds: 30s, 60s, 120s, ..., capped at 1800s (30m)."""
    return min(base_s * (2 ** max(0, attempts - 1)), max_s)


class CronScheduler:
    def __init__(
        self,
        store: "CronStore",
        executor: "CronExecutor",
        is_paused: Callable[[], bool],
        *,
        now_fn: Callable[[], datetime] = utc_now,
        default_timezone: Optional[str] = None,
        retry_base_s: float = DEFAULT_RETRY_BASE_S,
        retry_max_s: float = DEFAULT_RETRY_MAX_S,
        offline_retry_s: float = DEFAULT_OFFLINE_RETRY_S,
        max_delivery_attempts: int = DEFAULT_MAX_DELIVERY_ATTEMPTS,
        max_ambiguous_attempts: int = DEFAULT_MAX_AMBIGUOUS_ATTEMPTS,
    ) -> None:
        self._store = store
        self._executor = executor
        self._is_paused = is_paused
        self._now = now_fn
        self._default_timezone = default_timezone
        self._retry_base_s = retry_base_s
        self._retry_max_s = retry_max_s
        self._offline_retry_s = offline_retry_s
        self._max_delivery_attempts = max_delivery_attempts
        self._max_ambiguous_attempts = max_ambiguous_attempts
        self._task: Optional[asyncio.Task[None]] = None
        self._wake_event = asyncio.Event()
        self._in_flight: set[str] = set()
        self._delivering: set[str] = set()
        self._resumable: dict[str, Callable[[], Awaitable[None]]] = {}
        self._bg_tasks: set[asyncio.Task[None]] = set()
        self._last_batch_done = datetime.min.replace(tzinfo=timezone.utc)

    def wake(self) -> None:
        """Wake the scheduler loop immediately after a job is created, modified, enabled, or disabled."""
        self._wake_event.set()

    def notify_online(self, request: IncomingRequest) -> None:
        """Non-blocking trigger to flush pending reminders when a user/conversation becomes active."""
        if request.source == "cron" or request.metadata.get(RequestMeta.SYSTEM_TRIGGER):
            return
        self._flush_online(self._store.list_pending_deliveries(conversation_id=request.conversation_id))

    def notify_owner_online(self, source: str) -> None:
        """Non-blocking trigger to flush the owner's pending reminders when the owner connects to a platform."""
        self._flush_online([d for d in self._store.list_pending_deliveries() if d.source == source and d.is_owner])

    def _flush_online(self, deliveries: list["CronDelivery"]) -> None:
        if not deliveries:
            return
        task = asyncio.create_task(self._flush_online_safe(deliveries), name="cron-flush-online")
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
        try:
            await asyncio.wait_for(self._wake_event.wait(), timeout=seconds)
        except asyncio.TimeoutError:
            pass

    async def _tick(self) -> None:
        # Clear wake flag before inspecting DB so mutations during inspection are never lost.
        self._wake_event.clear()

        next_run = await self.run_due()
        await self._wait(self._seconds_until_next(next_run))

    def _seconds_until_next(self, next_run: Optional[datetime]) -> float:
        """距離下一件「現在做得了的事」還有多久；做不了的事不列入，等它可以做時由 wake() 喚醒。

        CLI 在另一個行程修改資料庫，無法 wake()，所以最多等 _IDLE_SLEEP_S 就重新檢查。
        """
        if self._is_paused():
            return _IDLE_SLEEP_S  # 恢復時由 wake() 喚醒
        targets = [] if next_run is None else [next_run]
        for delivery in self._store.list_pending_deliveries():
            if str(delivery.id) in self._delivering:
                continue  # 正由上線補送處理，結束時會 wake()
            if delivery.next_retry_at:
                targets.append(parse_timestamp(str(delivery.next_retry_at), timezone.utc))
            else:
                targets.append(self._now())
        if not targets:
            return _IDLE_SLEEP_S
        return min(_IDLE_SLEEP_S, max(0.0, (min(targets) - self._now()).total_seconds()))

    async def run_due(self) -> Optional[datetime]:
        """Flush pending deliveries, validate/run all due jobs, and return the earliest future due time."""
        if self._is_paused():
            return None
        checked_at = self._now()
        await self.flush_pending()

        jobs = self._store.list_enabled()
        if not jobs:
            return None

        due_jobs, future_times, notices = self._sort_jobs(jobs, checked_at)
        if due_jobs:
            finished = await asyncio.gather(*(self._run_job(job, scheduled_at=due_at) for due_at, job in due_jobs))
            self._append_rescheduled_times(due_jobs, finished, future_times)
        await self._deliver_all(notices, online=False)
        self._last_batch_done = self._now()

        return min(future_times) if future_times else None

    def _sort_jobs(
        self, jobs: list["CronJob"], checked_at: datetime
    ) -> tuple[list[tuple[datetime, "CronJob"]], list[datetime], list["CronDelivery"]]:
        """分出現在要執行的工作、其餘工作的到期時間與待送的停用通知；中途不可 await，否則 jobs 會過期。"""
        now = self._now()
        due_jobs: list[tuple[datetime, "CronJob"]] = []
        future_times: list[datetime] = []
        notices: list["CronDelivery"] = []

        for job in jobs:
            if str(job.id) in self._in_flight:
                continue
            try:
                due_at = due_time_for_job(job, now, default_tz_name=self._default_timezone)
            except ValueError as exc:
                notices.extend(self._disable_invalid_job(job, str(exc), now))
                continue

            if not job.next_run_at:
                self._store.advance_if_unchanged(job, format_utc(due_at))

            if self._is_missed_shell(job, due_at, checked_at):
                self._mark_missed(job, due_at)
            elif due_at <= now:
                due_jobs.append((due_at, job))
            else:
                future_times.append(due_at)
        return due_jobs, future_times, notices

    def _is_missed_shell(self, job: "CronJob", due_at: datetime, checked_at: datetime) -> bool:
        """一次性 shell 只在準時的時候執行；因為排程器忙著處理上一批工作而延後的不算錯過。"""
        if str(job.type) != "at" or str(job.kind) in REMINDER_KINDS:
            return False
        late = checked_at - max(due_at, self._last_batch_done)
        return late.total_seconds() > DEFAULT_MISSED_THRESHOLD_S

    def _mark_missed(self, job: "CronJob", due_at: datetime) -> None:
        if not self._store.advance_if_unchanged(job, None):
            return
        job_id = str(job.id)
        logger.warning("CronJob {!r} ({}) missed its one-shot shell run at {}", job.name, job_id, due_at)
        run = self._store.start_run(job_id)
        self._store.finish_run(str(run.id), status="missed", output=f"已錯過原定時間 {format_utc(due_at)}，不補跑")

    def _append_rescheduled_times(
        self,
        due_jobs: list[tuple[datetime, "CronJob"]],
        finished: list[bool],
        future_times: list[datetime],
    ) -> None:
        recheck_now = self._now()
        for (_, job), ok in zip(due_jobs, finished, strict=True):
            refreshed = self._store.get(str(job.id))
            if refreshed is None or not bool(refreshed.enabled):
                continue
            try:
                due_at = due_time_for_job(refreshed, recheck_now, self._default_timezone)
            except ValueError:
                continue
            if not ok and due_at <= recheck_now:
                # 沒跑完的工作仍是到期狀態，隔一段時間再試，不能立刻重跑
                due_at = recheck_now + timedelta(seconds=_IDLE_SLEEP_S)
            future_times.append(due_at)

    async def flush_pending(self) -> int:
        return await self._deliver_all(self._store.list_pending_deliveries(), online=False)

    async def _deliver_all(self, deliveries: list["CronDelivery"], *, online: bool) -> int:
        delivered_count = 0
        for delivery in deliveries:
            if await self._deliver_one(delivery, online=online):
                delivered_count += 1
        return delivered_count

    async def _flush_online_safe(self, deliveries: list["CronDelivery"]) -> None:
        try:
            await self._deliver_all(deliveries, online=True)
        except Exception:
            logger.exception("CronScheduler: error flushing pending deliveries")
        finally:
            self.wake()  # 補送期間迴圈略過了這些提醒，重新計算下次時間

    def _record_delivery_offline(self, delivery_id: str, fresh: "CronDelivery", now: datetime) -> None:
        next_retry = format_utc(now + timedelta(seconds=self._offline_retry_s))
        self._store.mark_delivery_offline(delivery_id, next_retry_at=next_retry, error=_OFFLINE_ERROR)
        logger.debug(
            "CronDelivery {} waiting for {} to come online; next check at {}", delivery_id, fresh.source, next_retry
        )

    def _record_delivery_error(
        self,
        delivery_id: str,
        fresh: "CronDelivery",
        exc: Exception,
        now: datetime,
        send: Callable[[], Awaitable[None]],
    ) -> None:
        error_text = str(exc) or type(exc).__name__
        attempts = int(fresh.attempts) + 1
        is_delivery_error = isinstance(exc, DeliveryError)
        # 只要有一次可能已送達，之後不論怎麼失敗都受同一個送出次數上限約束
        maybe_delivered = bool(fresh.maybe_delivered) or (is_delivery_error and exc.maybe_delivered)
        if maybe_delivered:
            if attempts >= self._max_ambiguous_attempts:
                reason = f"未確認送達（可能已送達，嘗試 {attempts} 次後停止重送）：{error_text}"
                self._store.mark_delivery_unconfirmed(delivery_id, attempts=attempts, error=reason)
                logger.warning("CronDelivery {} marked unconfirmed via {}: {}", delivery_id, fresh.source, reason)
                return
            cap = self._max_ambiguous_attempts
        else:
            permanent = is_delivery_error and not exc.retryable
            if permanent or attempts >= self._max_delivery_attempts:
                reason = f"delivery failed after {attempts} attempts: {error_text}"
                self._store.mark_delivery_failed(delivery_id, attempts=attempts, error=reason)
                logger.error("CronDelivery {} permanently failed via {}: {}", delivery_id, fresh.source, reason)
                return
            cap = self._max_delivery_attempts
            if is_delivery_error:
                self._resumable[delivery_id] = send

        delay_s = compute_retry_delay_s(attempts, base_s=self._retry_base_s, max_s=self._retry_max_s)
        next_retry = format_utc(now + timedelta(seconds=delay_s))
        self._store.mark_delivery_retry(
            delivery_id,
            attempts=attempts,
            next_retry_at=next_retry,
            error=error_text,
            maybe_delivered=maybe_delivered,
        )
        logger.warning(
            "CronDelivery {} attempt {}/{} failed via {} ({}); next retry at {}",
            delivery_id,
            attempts,
            cap,
            fresh.source,
            error_text,
            next_retry,
        )

    def _is_retry_due(self, fresh: "CronDelivery", now: datetime, *, online: bool) -> bool:
        if not fresh.next_retry_at:
            return True
        if online and fresh.last_error == _OFFLINE_ERROR:
            return True
        return now >= parse_timestamp(str(fresh.next_retry_at), timezone.utc)

    async def _deliver_one(
        self,
        delivery: "CronDelivery",
        *,
        online: bool = False,
        events: Optional[list[Event]] = None,
    ) -> bool:
        delivery_id = str(delivery.id)
        if self._is_paused() or delivery_id in self._delivering:
            return False
        self._delivering.add(delivery_id)
        try:
            fresh = self._store.get_delivery(delivery_id)
            if fresh is None or str(fresh.status) != "pending":
                return False
            now = self._now()
            if not self._is_retry_due(fresh, now, online=online):
                return False
            send = self._resumable.pop(delivery_id, None) or self._executor.prepare_delivery(
                fresh, now=now, events=events
            )
            if send is None:
                self._record_delivery_offline(delivery_id, fresh, now)
                return False
            try:
                await send()
            except Exception as exc:
                if _is_websocket_disconnect(str(fresh.source), exc):
                    self._record_delivery_offline(delivery_id, fresh, now)
                else:
                    self._record_delivery_error(delivery_id, fresh, exc, now, send)
                return False

            self._store.mark_delivery_delivered(delivery_id, format_utc(self._now()))
            logger.info("CronDelivery {} confirmed delivered via {}", delivery_id, fresh.source)
            return True
        finally:
            self._delivering.discard(delivery_id)

    def _disable_invalid_job(self, job: "CronJob", reason: str, now: datetime) -> list["CronDelivery"]:
        """停用設定無效的工作，回傳待送出的通知。"""
        if not self._store.advance_if_unchanged(job, None):
            return []
        job_id = str(job.id)
        logger.warning("CronJob {!r} ({}) is invalid ({}); disabling and notifying", job.name, job_id, reason)
        run = self._store.start_run(job_id)
        self._store.finish_run(str(run.id), status="error", output=f"invalid schedule/config: {reason}")

        meta = target_metadata_for_job(job)
        if meta["source"] == "cron":
            return []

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
            is_owner=bool(job.is_owner),
        )
        return [delivery]

    async def _run_job(self, job: "CronJob", *, scheduled_at: datetime) -> bool:
        """執行一個到期工作；沒有執行或失敗時回傳 False。"""
        job_id = str(job.id)
        if self._is_paused() or job_id in self._in_flight:
            return False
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
                return True
            except asyncio.CancelledError:
                self._store.finish_run(run_id, status="error", output="interrupted")
                raise
            except Exception as exc:
                logger.exception("CronJob {!r} failed", job.name)
                self._store.finish_run(run_id, status="error", output=str(exc))
                return False
        finally:
            self._in_flight.discard(job_id)

    async def _run_shell_job(self, job: "CronJob", run_id: str) -> None:
        next_run_at = self._next_run_at(job, self._now())
        if not self._store.advance_if_unchanged(job, next_run_at, same_content=True):
            self._store.finish_run(run_id, status="error", output="執行前設定已變更，沒有執行")
            return

        output = await self._executor.execute(job)
        self._store.finish_run(run_id, status="success", output=output)
        logger.info("CronJob {!r} finished successfully", job.name)

    def _next_run_at(self, job: "CronJob", now: datetime) -> Optional[str]:
        next_run = advance_next_run(job, now, default_tz_name=self._default_timezone)
        return None if next_run is None else format_utc(next_run)

    def _waiting_offline(self, job_id: str) -> list["CronDelivery"]:
        return [
            d
            for d in self._store.list_pending_deliveries()
            if str(d.job_id) == job_id and d.last_error == _OFFLINE_ERROR and str(d.id) not in self._delivering
        ]

    async def _run_reminder_job(self, job: "CronJob", run_id: str, scheduled_at: datetime) -> None:
        job_id = str(job.id)
        now = self._now()
        content, events = await self._executor.generate_reminder(job, scheduled_at=scheduled_at, now=now)
        next_run_at = self._next_run_at(job, now)
        is_one_shot = str(job.type) == "at"
        if is_one_shot:
            current = self._store.get_if_unchanged(job)
            if current is not None and current.kind in REMINDER_KINDS and current.command != job.command:
                content, events = str(current.command), []  # 沒有下一次可用新內容，直接改送新的原文
        meta = target_metadata_for_job(job)

        # Headless legacy jobs with no target platform complete immediately after dispatch.
        if not self._executor.has_proactive_delivery or meta["source"] == "cron":
            self._store.advance_if_unchanged(job, next_run_at)
            self._store.finish_run(run_id, status="success", output=content)
            return

        delivery = self._store.record_delivery_and_advance(
            job=job,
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
            is_owner=bool(job.is_owner),
            next_run_at=next_run_at,
            superseded=[] if is_one_shot else self._waiting_offline(job_id),
        )
        await self._deliver_one(delivery, events=events)

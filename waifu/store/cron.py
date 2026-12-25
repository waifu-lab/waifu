from datetime import datetime, timezone
from typing import Any, List, Optional, cast

from peewee import BooleanField, CharField, DateTimeField, ForeignKeyField

from waifu.store.models import CronDelivery, CronJob, CronRun, _db


def _utc_naive() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class CronStore:
    """All cron job operations. Inject into CLI and scheduler."""

    def create(
        self,
        name: str,
        type: str,
        schedule: str,
        command: str,
        kind: str = "reminder",
        target_conversation_id: Optional[str] = None,
        sender_user_id: Optional[str] = None,
        sender_display_name: Optional[str] = None,
        source: Optional[str] = None,
        mode: Optional[str] = None,
        timezone: Optional[str] = None,
        next_run_at: Optional[str] = None,
        features_json: Optional[str] = None,
        is_owner: bool = False,
        enabled: bool = True,
    ) -> CronJob:
        return CronJob.create(
            name=name,
            type=type,
            schedule=schedule,
            command=command,
            kind=kind,
            target_conversation_id=target_conversation_id,
            sender_user_id=sender_user_id,
            sender_display_name=sender_display_name,
            source=source,
            mode=mode,
            timezone=timezone,
            next_run_at=next_run_at,
            features_json=features_json,
            is_owner=is_owner,
            enabled=enabled,
        )

    def get(self, id: str) -> Optional[CronJob]:
        return CronJob.get_or_none(CronJob.id == id)

    def get_by_name(self, name: str) -> Optional[CronJob]:
        return CronJob.get_or_none(CronJob.name == name)

    def list(self) -> List[CronJob]:
        return list(CronJob.select().order_by(cast(DateTimeField, CronJob.created_at).asc()))

    def list_enabled(self) -> List[CronJob]:
        return list(
            CronJob.select()
            .where(cast(BooleanField, CronJob.enabled) == True)  # noqa: E712 — peewee expression
            .order_by(cast(DateTimeField, CronJob.created_at).asc())
        )

    def update(self, id: str, **fields: Any) -> Optional[CronJob]:
        if fields:
            CronJob.update(**fields).where(CronJob.id == id).execute()
        return self.get(id)

    def get_if_unchanged(self, job: CronJob) -> Optional[CronJob]:
        """排程與啟用狀態仍和 job 讀出時相同才回傳目前的資料。"""
        return CronJob.get_or_none(*self._same_schedule(job))

    def advance_if_unchanged(self, job: CronJob, next_run_at: Optional[str], *, same_content: bool = False) -> bool:
        """推進到下次時間（None 表示停用）；讀出 job 之後排程或啟用狀態被改過就不寫入，保留新設定。"""
        conditions = self._same_schedule(job)
        if next_run_at is None or same_content:
            conditions.append(CronJob.kind == job.kind)  # 途中改成別種工作時，新的那種還沒執行過
        if same_content:
            conditions.append(CronJob.command == job.command)
        fields: dict[str, Any] = {"next_run_at": next_run_at}
        if next_run_at is None:
            fields["enabled"] = False
        return CronJob.update(**fields).where(*conditions).execute() > 0

    @staticmethod
    def _same_schedule(job: CronJob) -> List[Any]:
        fields = (CronJob.id, CronJob.type, CronJob.schedule, CronJob.timezone, CronJob.enabled)
        return [field == getattr(job, field.name) for field in fields]

    def enable(self, id: str) -> bool:
        n = CronJob.update(enabled=True).where(CronJob.id == id).execute()
        return n > 0

    def disable(self, id: str) -> bool:
        n = CronJob.update(enabled=False, next_run_at=None).where(CronJob.id == id).execute()
        return n > 0

    def remove(self, id: str) -> bool:
        n = CronJob.delete().where(CronJob.id == id).execute()
        return n > 0

    def start_run(self, job_id: str) -> CronRun:
        return CronRun.create(job_id=job_id, started_at=_utc_naive(), status="running")

    def finish_run(self, run_id: str, status: str, output: Optional[str] = None) -> None:
        CronRun.update(
            finished_at=_utc_naive(),
            status=status,
            output=output,
        ).where(CronRun.id == run_id).execute()

    def history(self, job_id: str, limit: int = 20) -> List[CronRun]:
        return list(
            CronRun.select()
            .where(cast(ForeignKeyField, CronRun.job) == job_id)
            .order_by(cast(DateTimeField, CronRun.started_at).desc())
            .limit(limit)
        )

    def enqueue_delivery(
        self,
        *,
        job_id: Optional[str],
        run_id: Optional[str],
        conversation_id: str,
        source: str,
        mode: str,
        sender_user_id: str,
        sender_display_name: str,
        features_json: str,
        content: str,
        scheduled_at: str,
        timezone_name: Optional[str],
        is_one_shot: bool,
        is_owner: bool,
    ) -> CronDelivery:
        return CronDelivery.create(
            job=job_id,
            run=run_id,
            conversation_id=conversation_id,
            source=source,
            mode=mode,
            sender_user_id=sender_user_id,
            sender_display_name=sender_display_name,
            features_json=features_json,
            content=content,
            scheduled_at=scheduled_at,
            timezone=timezone_name,
            is_one_shot=is_one_shot,
            is_owner=is_owner,
            status="pending",
            created_at=_utc_naive(),
        )

    def record_delivery_and_advance(
        self,
        *,
        job: CronJob,
        run_id: str,
        conversation_id: str,
        source: str,
        mode: str,
        sender_user_id: str,
        sender_display_name: str,
        features_json: str,
        content: str,
        scheduled_at: str,
        timezone_name: Optional[str],
        is_one_shot: bool,
        is_owner: bool,
        next_run_at: Optional[str],
        superseded: List[CronDelivery],
    ) -> CronDelivery:
        """Atomically enqueue a pending delivery, retire the ones it replaces, and advance/disable the job."""
        with _db.atomic():
            exists = self.get(str(job.id)) is not None  # 生成途中被刪除時，執行紀錄也一併刪掉了
            delivery = self.enqueue_delivery(
                job_id=str(job.id) if exists else None,
                run_id=run_id if exists else None,
                conversation_id=conversation_id,
                source=source,
                mode=mode,
                sender_user_id=sender_user_id,
                sender_display_name=sender_display_name,
                features_json=features_json,
                content=content,
                scheduled_at=scheduled_at,
                timezone_name=timezone_name,
                is_one_shot=is_one_shot,
                is_owner=is_owner,
            )
            for old in superseded:
                self._finish_terminal_delivery(
                    str(old.id),
                    delivery_status="superseded",
                    run_status="superseded",
                    attempts=int(old.attempts),
                    error=f"離線期間由較新的提醒取代：{delivery.id}",
                )
            CronRun.update(status="pending", output=content).where(CronRun.id == run_id).execute()
            self.advance_if_unchanged(job, next_run_at)
            return delivery

    def get_delivery(self, delivery_id: str) -> Optional[CronDelivery]:
        return CronDelivery.get_or_none(CronDelivery.id == delivery_id)

    def list_deliveries(
        self,
        *,
        status: Optional[str] = None,
        conversation_id: Optional[str] = None,
    ) -> List[CronDelivery]:
        q = CronDelivery.select()
        if status is not None:
            q = q.where(cast(CharField, CronDelivery.status) == status)
        if conversation_id is not None:
            q = q.where(cast(CharField, CronDelivery.conversation_id) == conversation_id)
        return list(q.order_by(cast(DateTimeField, CronDelivery.created_at).asc()))

    def list_pending_deliveries(self, conversation_id: Optional[str] = None) -> List[CronDelivery]:
        return self.list_deliveries(status="pending", conversation_id=conversation_id)

    def list_failed_deliveries(self, conversation_id: Optional[str] = None) -> List[CronDelivery]:
        return self.list_deliveries(status="failed", conversation_id=conversation_id)

    def list_unconfirmed_deliveries(self, conversation_id: Optional[str] = None) -> List[CronDelivery]:
        return self.list_deliveries(status="unconfirmed", conversation_id=conversation_id)

    def mark_delivery_delivered(self, delivery_id: str, delivered_at: str) -> bool:
        with _db.atomic():
            delivery = CronDelivery.get_or_none(CronDelivery.id == delivery_id)
            if delivery is None or str(delivery.status) != "pending":
                return False
            CronDelivery.update(
                status="delivered",
                delivered_at=delivered_at,
                next_retry_at=None,
                last_error=None,
            ).where(CronDelivery.id == delivery_id).execute()
            run_id = delivery.run_id
            if run_id is not None:
                CronRun.update(
                    status="success",
                    finished_at=_utc_naive(),
                ).where(CronRun.id == str(run_id)).execute()
            return True

    def mark_delivery_offline(self, delivery_id: str, *, next_retry_at: str, error: str) -> None:
        """Keep delivery pending without consuming failure attempts while target is offline."""
        CronDelivery.update(
            next_retry_at=next_retry_at,
            last_error=error,
        ).where(CronDelivery.id == delivery_id).execute()

    def mark_delivery_retry(
        self, delivery_id: str, *, attempts: int, next_retry_at: str, error: str, maybe_delivered: bool
    ) -> None:
        CronDelivery.update(
            attempts=attempts,
            maybe_delivered=maybe_delivered,
            next_retry_at=next_retry_at,
            last_error=error,
        ).where(CronDelivery.id == delivery_id).execute()

    def mark_delivery_failed(self, delivery_id: str, *, attempts: int, error: str) -> bool:
        return self._finish_terminal_delivery(
            delivery_id,
            delivery_status="failed",
            run_status="error",
            attempts=attempts,
            error=error,
        )

    def mark_delivery_unconfirmed(self, delivery_id: str, *, attempts: int, error: str) -> bool:
        return self._finish_terminal_delivery(
            delivery_id,
            delivery_status="unconfirmed",
            run_status="unconfirmed",
            attempts=attempts,
            error=error,
        )

    def _finish_terminal_delivery(
        self,
        delivery_id: str,
        *,
        delivery_status: str,
        run_status: str,
        attempts: int,
        error: str,
    ) -> bool:
        with _db.atomic():
            delivery = CronDelivery.get_or_none(CronDelivery.id == delivery_id)
            if delivery is None or str(delivery.status) != "pending":
                return False
            CronDelivery.update(
                status=delivery_status,
                attempts=attempts,
                next_retry_at=None,
                last_error=error,
            ).where(CronDelivery.id == delivery_id).execute()
            run_id = delivery.run_id
            if run_id is not None:
                CronRun.update(
                    status=run_status,
                    finished_at=_utc_naive(),
                    output=error,
                ).where(CronRun.id == str(run_id)).execute()
            return True

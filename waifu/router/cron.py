from typing import Any, Literal, Optional

from fastapi import APIRouter, HTTPException
from peewee import IntegrityError
from pydantic import BaseModel

from waifu.cron.change import CronChange, resolve_change
from waifu.cron.schedule import utc_now
from waifu.cron.scheduler import CronScheduler
from waifu.store.cron import CronStore
from waifu.store.models import CronJob


class CronJobUpdate(BaseModel):
    kind: Optional[Literal["reminder", "llm"]] = None
    command: Optional[str] = None
    schedule_type: Optional[Literal["at", "every", "cron"]] = None
    schedule: Optional[str] = None
    timezone: Optional[str] = None


class CronJobCreate(CronJobUpdate):
    name: str


def _job_info(job: CronJob) -> dict[str, Any]:
    return {
        "id": job.id,
        "name": job.name,
        "kind": job.kind,
        "command": job.command,
        "schedule_type": job.type,
        "schedule": job.schedule,
        "timezone": job.timezone,
        "next_run_at": job.next_run_at,
        "source": job.source,
        "enabled": job.enabled,
    }


def make_cron_router(store: CronStore, scheduler: CronScheduler) -> APIRouter:
    """排程管理；shell 工作只能從 CLI 或經主人確認的對話建立、修改與啟用。"""
    router = APIRouter(prefix="/cron", tags=["cron"])

    def find(id: str) -> CronJob:
        job = store.get(id)
        if job is None:
            raise HTTPException(404, "Unknown cron job")
        return job

    def resolve(action: str, **arguments: Any) -> CronChange:
        try:
            change = resolve_change(store, {"action": action, **arguments}, can_access=lambda _job: True, now=utc_now())
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if change.requires_confirmation:
            raise HTTPException(403, "Shell jobs can only be changed with `waifu cron`")
        return change

    def apply(id: str, change: CronChange) -> dict[str, Any]:
        store.update(id, **change.fields)
        scheduler.wake()
        return _job_info(find(id))

    @router.get("")
    async def list_jobs() -> list[dict[str, Any]]:
        return [_job_info(job) for job in store.list()]

    @router.post("", status_code=201)
    async def create_job(body: CronJobCreate) -> dict[str, Any]:
        change = resolve("create", **body.model_dump())
        try:
            job = store.create(name=body.name, is_owner=True, **change.fields)
        except IntegrityError as exc:
            raise HTTPException(409, f"Cron job {body.name!r} already exists") from exc
        scheduler.wake()
        return _job_info(job)

    @router.patch("/{id}")
    async def update_job(id: str, body: CronJobUpdate) -> dict[str, Any]:
        find(id)
        return apply(id, resolve("update", id=id, **body.model_dump()))

    @router.post("/{id}/enable")
    async def enable_job(id: str) -> dict[str, Any]:
        find(id)
        return apply(id, resolve("enable", id=id))

    @router.post("/{id}/disable")
    async def disable_job(id: str) -> dict[str, Any]:
        find(id)
        store.disable(id)
        scheduler.wake()
        return _job_info(find(id))

    @router.delete("/{id}", status_code=204)
    async def delete_job(id: str) -> None:
        find(id)
        store.remove(id)
        scheduler.wake()

    return router

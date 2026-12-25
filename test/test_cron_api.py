"""排程管理 API，以及執行中的排程器能及時看到 CLI 新增的工作。"""

from contextlib import closing
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from fastapi import FastAPI

from waifu.cli.cron import cmd_cron
from waifu.cron.executor import CronExecutor
from waifu.cron.scheduler import CronScheduler
from waifu.router import include_routers
from waifu.store.cron import CronStore
from waifu.store.models import Database

pytestmark = pytest.mark.offline


@pytest.fixture
def store(tmp_dir):
    with closing(Database(tmp_dir / "cron-api.db")) as database:
        database.init()
        yield CronStore()


@pytest.fixture
def scheduler(store):
    return CronScheduler(store=store, executor=CronExecutor(dispatch_fn=None), is_paused=lambda: False)


@pytest.fixture
async def client(store, scheduler):
    app = FastAPI()
    include_routers(app, cron_store=store, cron_scheduler=scheduler)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        yield http


def _payload(**fields):
    return {
        "name": "喝水",
        "command": "提醒我喝水",
        "schedule_type": "cron",
        "schedule": "0 9 * * *",
        "timezone": "Asia/Taipei",
        **fields,
    }


async def test_reminder_lifecycle(client, store, scheduler):
    created = await client.post("/cron", json=_payload())
    assert created.status_code == 201
    job = created.json()
    assert (job["kind"], job["enabled"]) == ("reminder", True)
    assert datetime.fromisoformat(job["next_run_at"]).hour == 1  # 台北 09:00
    assert store.get(job["id"]).is_owner  # 才會送到主人的桌面連線
    assert scheduler._wake_event.is_set()

    updated = (await client.patch(f"/cron/{job['id']}", json={"schedule_type": "every", "schedule": "30m"})).json()
    assert (updated["schedule_type"], updated["schedule"], updated["command"]) == ("every", "30m", "提醒我喝水")

    disabled = (await client.post(f"/cron/{job['id']}/disable")).json()
    assert (disabled["enabled"], disabled["next_run_at"]) == (False, None)
    enabled = (await client.post(f"/cron/{job['id']}/enable")).json()
    assert enabled["enabled"] and enabled["next_run_at"]

    assert (await client.get("/cron")).json() == [enabled]
    assert (await client.delete(f"/cron/{job['id']}")).status_code == 204
    assert (await client.get("/cron")).json() == []


async def test_invalid_requests(client):
    assert (await client.post("/cron", json=_payload(schedule="not cron"))).status_code == 400
    assert (await client.post("/cron", json=_payload(command=""))).status_code == 400
    assert (await client.post("/cron", json=_payload())).status_code == 201
    assert (await client.post("/cron", json=_payload())).status_code == 409
    assert (await client.patch("/cron/missing", json={"command": "x"})).status_code == 404
    assert (await client.delete("/cron/missing")).status_code == 404


async def test_shell_jobs_are_view_and_stop_only(client, store):
    assert (await client.post("/cron", json=_payload(kind="shell"))).status_code == 422
    job = store.create(name="backup", type="every", schedule="1h", command="echo hi", kind="shell", is_owner=True)

    assert (await client.patch(f"/cron/{job.id}", json={"command": "echo changed"})).status_code == 403
    assert (await client.post(f"/cron/{job.id}/disable")).status_code == 200
    assert (await client.post(f"/cron/{job.id}/enable")).status_code == 403
    assert store.get(job.id).command == "echo hi"
    assert (await client.delete(f"/cron/{job.id}")).status_code == 204


def test_scheduler_rechecks_store_while_waiting_for_distant_job(scheduler):
    assert scheduler._seconds_until_next(datetime.now(timezone.utc) + timedelta(hours=8)) == 60


def test_cli_jobs_store_next_run(store, monkeypatch):
    monkeypatch.setattr("waifu.cli.cron.get_store", lambda: store)
    cmd_cron(["add", "--kind", "reminder", "tea", "cron", "0 15 * * *", "喝茶"])
    job = store.get_by_name("tea")
    assert datetime.fromisoformat(job.next_run_at) > datetime.now(timezone.utc)

    cmd_cron(["disable", "tea"])
    cmd_cron(["enable", "tea"])
    job = store.get_by_name("tea")
    assert job.enabled and job.next_run_at

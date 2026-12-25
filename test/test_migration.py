import sqlite3
from contextlib import closing

import pytest


@pytest.mark.unit
def test_title_status_column_added_and_backfilled(tmp_dir):
    from waifu.store.models import Conversation, Database, TitleStatus

    db_path = tmp_dir / "old.db"
    con = sqlite3.connect(db_path)
    con.execute(
        "CREATE TABLE conversations (id VARCHAR PRIMARY KEY, title VARCHAR NOT NULL, "
        "created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL)"
    )
    con.execute("INSERT INTO conversations VALUES ('c1', 'c1', '2026-01-01', '2026-01-01')")
    con.execute("INSERT INTO conversations VALUES ('c2', '已命名', '2026-01-01', '2026-01-01')")
    con.commit()
    con.close()

    with closing(Database(db_path)) as db:
        db.init()
        assert Conversation.get_by_id("c1").title_status == TitleStatus.PENDING
        assert Conversation.get_by_id("c2").title_status == TitleStatus.SET
        db.init()  # 再次初始化不會重複 migrate


@pytest.mark.unit
def test_cron_jobs_migration_preserves_existing_jobs_and_runs(tmp_dir):
    from waifu.store.models import CronDelivery, CronJob, CronRun, Database

    db_path = tmp_dir / "old_cron.db"
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys = 1")
    con.execute(
        "CREATE TABLE cron_jobs ("
        "id VARCHAR PRIMARY KEY, name VARCHAR UNIQUE NOT NULL, type VARCHAR NOT NULL, "
        "schedule VARCHAR NOT NULL, command TEXT NOT NULL, kind VARCHAR NOT NULL DEFAULT 'shell', "
        "target_conversation_id VARCHAR, sender_user_id VARCHAR, sender_display_name VARCHAR, "
        "enabled INTEGER NOT NULL DEFAULT 1, created_at DATETIME NOT NULL)"
    )
    con.execute(
        "CREATE TABLE cron_runs ("
        "id VARCHAR PRIMARY KEY, job_id VARCHAR NOT NULL REFERENCES cron_jobs(id) ON DELETE CASCADE, "
        "started_at DATETIME NOT NULL, finished_at DATETIME, status VARCHAR NOT NULL, output TEXT)"
    )
    con.execute(
        "INSERT INTO cron_jobs VALUES "
        "('j1', 'legacy_shell', 'every', '1h', 'echo hi', 'shell', NULL, NULL, NULL, 1, '2026-01-01 00:00:00')"
    )
    con.execute(
        "INSERT INTO cron_jobs VALUES "
        "('j2', 'legacy_llm', 'cron', '0 8 * * *', '早安', 'llm', 'discord:dm:1', 'discord:user:1', 'Alice', 1, '2026-01-01 00:00:00')"
    )
    con.execute(
        "INSERT INTO cron_runs VALUES ('r1', 'j1', '2026-01-01 01:00:00', '2026-01-01 01:00:01', 'success', 'hi')"
    )
    con.commit()
    con.close()

    with closing(Database(db_path)) as db:
        db.init()
        j1 = CronJob.get_by_id("j1")
        j2 = CronJob.get_by_id("j2")
        assert j1.name == "legacy_shell" and j1.kind == "shell"
        assert j2.name == "legacy_llm" and j2.target_conversation_id == "discord:dm:1"
        assert j1.source is None and j1.timezone is None and j1.next_run_at is None
        assert j1.is_owner is True  # 舊版從未記錄建立者
        assert j2.is_owner is False  # 有記錄建立者，但無從證明是主人
        assert CronRun.get_by_id("r1").output == "hi"
        assert CronDelivery.select().count() == 0
        CronJob.update(is_owner=False).where(CronJob.id == "j1").execute()
        db.init()  # 再次初始化不會重複 migrate 且不遺失資料
        assert CronJob.get_by_id("j1").is_owner is False
        assert CronJob.select().count() == 2
        assert CronRun.select().count() == 1


@pytest.mark.unit
def test_cron_deliveries_migration_adds_next_retry_at_preserving_pending(tmp_dir):
    from waifu.store.models import CronDelivery, Database

    db_path = tmp_dir / "old_delivery.db"
    con = sqlite3.connect(db_path)
    con.execute(
        "CREATE TABLE cron_deliveries ("
        "id VARCHAR PRIMARY KEY, job_id VARCHAR, run_id VARCHAR, "
        "conversation_id VARCHAR NOT NULL, source VARCHAR NOT NULL, mode VARCHAR NOT NULL DEFAULT 'direct', "
        "sender_user_id VARCHAR NOT NULL, sender_display_name VARCHAR NOT NULL DEFAULT 'Scheduler', "
        "features_json TEXT NOT NULL DEFAULT '[]', content TEXT NOT NULL, scheduled_at VARCHAR NOT NULL, "
        "timezone VARCHAR, is_one_shot INTEGER NOT NULL DEFAULT 0, status VARCHAR NOT NULL DEFAULT 'pending', "
        "attempts INTEGER NOT NULL DEFAULT 0, last_error TEXT, created_at DATETIME NOT NULL, delivered_at VARCHAR)"
    )
    con.execute(
        "INSERT INTO cron_deliveries VALUES "
        "('d1', NULL, NULL, 'discord:dm:1', 'discord', 'direct', 'discord:user:1', 'Alice', '[]', "
        "'提醒吃藥', '2026-05-01T12:00:00+00:00', 'Asia/Taipei', 1, 'pending', 1, 'platform offline', "
        "'2026-05-01 12:00:00', NULL)"
    )
    con.commit()
    con.close()

    with closing(Database(db_path)) as db:
        db.init()
        d1 = CronDelivery.get_by_id("d1")
        assert d1.content == "提醒吃藥"
        assert d1.status == "pending"
        assert d1.next_retry_at is None
        assert d1.is_owner is False and d1.maybe_delivered is False
        db.init()
        assert CronDelivery.select().count() == 1

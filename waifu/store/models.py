import uuid
from datetime import datetime
from pathlib import Path
from typing import cast

from peewee import (
    AutoField,
    BooleanField,
    CharField,
    CompositeKey,
    DateField,
    DateTimeField,
    ForeignKeyField,
    IntegerField,
    Model,
    SqliteDatabase,
    TextField,
)

# Deferred proxy — models reference this, path set by Database.init()
_db = SqliteDatabase(None)


class BaseModel(Model):
    class Meta:
        database = _db


# FIXME: 解決reportAssignmentType
# TODO: 重新思索表的設計


class TitleStatus:
    PENDING = "pending"  # 標題為暫時值，等待自動命名
    SET = "set"  # 已由使用者或自動命名決定，不再自動修改


class Conversation(BaseModel):
    id = CharField(primary_key=True, default=lambda: str(uuid.uuid4()))
    title = CharField()
    title_status = CharField(default=TitleStatus.SET)
    character = CharField(null=True)
    created_at = DateTimeField(default=datetime.utcnow)
    updated_at = DateTimeField(default=datetime.utcnow)

    class Meta:
        table_name = "conversations"

    def save(self, *args, **kwargs):
        self.updated_at = datetime.utcnow()
        return super().save(*args, **kwargs)


class MessageKind:
    MESSAGE = "message"
    SUMMARY = "summary"
    PROACTIVE = "proactive"


class Message(BaseModel):
    id = CharField(primary_key=True, default=lambda: str(uuid.uuid4()))
    conversation = ForeignKeyField(Conversation, backref="messages", on_delete="CASCADE", column_name="conversation_id")
    role = CharField()  # user | assistant | system | tool
    kind = CharField(default=MessageKind.MESSAGE)  # message | summary | proactive
    content = TextField()
    speaker = CharField(null=True)  # 多人對話的說話者，送給模型時標在原話前
    background = TextField(null=True)  # 送給模型時附在原話前的背景資料，不屬於對話內容
    input_tokens = IntegerField(null=True)  # assistant 訊息的 LLM input token 數（整輪加總）
    output_tokens = IntegerField(null=True)  # assistant 訊息的 LLM output token 數
    context_tokens = IntegerField(null=True)  # assistant 訊息該輪最後一次呼叫的 last_input（上下文大小）
    summarized_until_id = CharField(null=True)  # kind="summary" 時記錄取代到此訊息 ID（含）為止
    created_at = DateTimeField(default=datetime.utcnow)

    class Meta:
        table_name = "messages"


class MessageAttachment(BaseModel):
    id = CharField(primary_key=True, default=lambda: str(uuid.uuid4()))
    message = ForeignKeyField(Message, backref="attachments", on_delete="CASCADE", column_name="message_id")
    conversation_id = CharField()  # 冗餘欄位，方便依 conversation 整批清檔
    filename = CharField()
    content_type = CharField()
    size_bytes = IntegerField(default=0)
    storage_path = CharField(null=True)  # 相對 attachments_dir 的路徑；與 url 至少一個
    url = CharField(null=True)  # 遠端 CDN（Discord/Telegram）；與 storage_path 至少一個
    created_at = DateTimeField(default=datetime.utcnow)

    class Meta:
        table_name = "message_attachments"


class DailyTokenUsage(BaseModel):
    """每日 token 使用量彙總（UTC date）"""

    id = CharField(primary_key=True, default=lambda: str(uuid.uuid4()))
    date = DateField()  # UTC date, e.g. 2026-04-23
    conversation_id = CharField(null=True)  # None = 全域彙總
    input_tokens = IntegerField(default=0)
    output_tokens = IntegerField(default=0)
    total_tokens = IntegerField(default=0)
    updated_at = DateTimeField(default=datetime.utcnow)

    class Meta:
        table_name = "daily_token_usage"
        indexes = ((("date", "conversation_id"), True),)  # unique together


class ToolCallAudit(BaseModel):
    id = AutoField()
    request_id = CharField()
    conversation_id = CharField(index=True)
    tool = CharField()
    args_sha256 = CharField()
    decision = CharField()
    approval_id = CharField(null=True)
    latency_ms = IntegerField()
    error = BooleanField()
    created_at = DateTimeField(default=datetime.utcnow)

    class Meta:
        table_name = "tool_call_audit"


class CronJob(BaseModel):
    id = CharField(primary_key=True, default=lambda: str(uuid.uuid4()))
    name = CharField(unique=True)
    type = CharField()  # at | every | cron
    schedule = CharField()
    command = TextField()
    kind = CharField(default="reminder")  # reminder | llm | shell
    target_conversation_id = CharField(null=True)
    sender_user_id = CharField(null=True)
    sender_display_name = CharField(null=True)
    source = CharField(null=True)
    mode = CharField(null=True)
    timezone = CharField(null=True)
    next_run_at = CharField(null=True)
    features_json = TextField(null=True)
    is_owner = BooleanField(default=False)  # 建立者是否為主人
    enabled = BooleanField(default=True)
    created_at = DateTimeField(default=datetime.utcnow)

    class Meta:
        table_name = "cron_jobs"


class CronRun(BaseModel):
    id = CharField(primary_key=True, default=lambda: str(uuid.uuid4()))
    job = ForeignKeyField(CronJob, backref="runs", on_delete="CASCADE")
    started_at = DateTimeField(default=datetime.utcnow)
    finished_at = DateTimeField(null=True)
    status = CharField()  # running | pending | success | error | unconfirmed | superseded | missed
    output = TextField(null=True)

    class Meta:
        table_name = "cron_runs"


class CronDelivery(BaseModel):
    id = CharField(primary_key=True, default=lambda: str(uuid.uuid4()))
    job = ForeignKeyField(CronJob, backref="deliveries", on_delete="CASCADE", null=True)
    run = ForeignKeyField(CronRun, backref="deliveries", on_delete="SET NULL", null=True)
    conversation_id = CharField(index=True)
    source = CharField()
    mode = CharField(default="direct")
    sender_user_id = CharField()
    sender_display_name = CharField(default="Scheduler")
    features_json = TextField(default="[]")
    content = TextField()
    scheduled_at = CharField()  # timezone-aware UTC ISO-8601
    timezone = CharField(null=True)
    is_one_shot = BooleanField(default=False)
    is_owner = BooleanField(default=False)
    maybe_delivered = BooleanField(default=False)  # 曾有一次送出結果不明（可能已送達）
    status = CharField(default="pending")  # pending | delivered | failed | unconfirmed | superseded
    attempts = IntegerField(default=0)
    next_retry_at = CharField(null=True)  # timezone-aware UTC ISO-8601
    last_error = TextField(null=True)
    created_at = DateTimeField(default=datetime.utcnow)
    delivered_at = CharField(null=True)

    class Meta:
        table_name = "cron_deliveries"


class PluginConfig(BaseModel):
    id = CharField(primary_key=True, default=lambda: str(uuid.uuid4()))
    name = CharField(unique=True)  # 來自 metadata.json["name"]
    plugin_name = CharField()  # plugins_dir 下的資料夾名稱
    enabled = BooleanField(default=True)
    config_json = TextField(default="{}")  # JSON dict，傳給 on_load
    installed_at = DateTimeField(default=datetime.utcnow)

    class Meta:
        table_name = "plugin_configs"


class MCPServer(BaseModel):
    id = CharField(primary_key=True, default=lambda: str(uuid.uuid4()))
    name = CharField(unique=True)
    type = CharField()  # "stdio" | "sse"
    command = TextField(null=True)  # stdio: JSON array, e.g. '["npx","mcp-fs"]'
    url = CharField(null=True)  # sse: http://...
    enabled = BooleanField(default=True)
    config_json = TextField(default="{}")

    class Meta:
        table_name = "mcp_servers"


class AppConfig(BaseModel):
    key = CharField(primary_key=True)  # e.g. "provider.model"
    value = TextField()  # JSON-encoded value
    updated_at = DateTimeField(default=datetime.utcnow)

    class Meta:
        table_name = "app_config"

    def save(self, *args, **kwargs):
        self.updated_at = datetime.utcnow()
        return super().save(*args, **kwargs)


class Character(BaseModel):
    id = CharField(primary_key=True, default=lambda: str(uuid.uuid4()))
    name = CharField(unique=True)
    memory_mode = CharField(default="companion")
    soul_path = CharField()  # 絕對路徑，指向 soul.md
    avatar_path = CharField(null=True)  # 絕對路徑，指向 avatar 圖檔
    live2d_dir = CharField(null=True)  # 絕對路徑，指向 live2d/ 資料夾
    active = BooleanField(default=False)  # 同時只有一個 active
    created_at = DateTimeField(default=datetime.utcnow)

    class Meta:
        table_name = "characters"


class Relationship(BaseModel):
    id = CharField(primary_key=True, default=lambda: str(uuid.uuid4()))
    character = ForeignKeyField(Character, backref="relationships", on_delete="CASCADE", column_name="character_id")
    user_id = CharField()  # e.g. "discord:user:123456"
    display_name = CharField()
    notes = TextField(default="")  # markdown 格式，記住的事
    memory_path = CharField(null=True)  # 指向 ~/.waifu/memory/{char}/direct/{user_id}.md
    updated_at = DateTimeField(default=datetime.utcnow)

    class Meta:
        table_name = "relationships"
        indexes = ((("character_id", "user_id"), True),)  # unique together

    def save(self, *args, **kwargs):
        self.updated_at = datetime.utcnow()
        return super().save(*args, **kwargs)


class ConversationLore(BaseModel):
    conversation = ForeignKeyField(Conversation, on_delete="CASCADE", column_name="conversation_id")
    character = CharField()
    greeting = IntegerField(default=0)
    effects_json = TextField(default="{}")

    class Meta:
        table_name = "conversation_lore"
        primary_key = CompositeKey("conversation", "character")


class ConversationPlan(BaseModel):
    conversation = ForeignKeyField(
        Conversation, primary_key=True, backref="plan", on_delete="CASCADE", column_name="conversation_id"
    )
    items_json = TextField(default="[]")
    updated_at = DateTimeField(default=datetime.utcnow)

    class Meta:
        table_name = "conversation_plans"


class WorkerTask(BaseModel):
    id = CharField(primary_key=True, default=lambda: str(uuid.uuid4()))
    conversation_id = CharField(index=True)
    worker = CharField()
    task = TextField()
    cwd = CharField()
    status = CharField()  # running | succeeded | failed | cancelled | interrupted
    started_at = DateTimeField(default=datetime.utcnow)
    finished_at = DateTimeField(null=True)
    result = TextField(null=True)
    error = TextField(null=True)

    class Meta:
        table_name = "worker_tasks"


_TABLES = [
    Conversation,
    ConversationLore,
    ConversationPlan,
    Message,
    MessageAttachment,
    DailyTokenUsage,
    ToolCallAudit,
    CronJob,
    CronRun,
    CronDelivery,
    PluginConfig,
    MCPServer,
    AppConfig,
    Character,
    Relationship,
    WorkerTask,
]


def _migrate() -> None:
    from playhouse.migrate import SqliteMigrator, migrate

    migrator = SqliteMigrator(_db)
    columns = {c.name for c in _db.get_columns("conversations")}
    if "character" not in columns:
        migrate(migrator.add_column("conversations", "character", Conversation.character))
    if "memory_mode" not in {c.name for c in _db.get_columns("characters")}:
        # Peewee 為 NOT NULL 重建表格會觸發 relationships 的 ON DELETE CASCADE。
        _db.execute_sql("ALTER TABLE characters ADD COLUMN memory_mode VARCHAR(255) NOT NULL DEFAULT 'companion'")
    if "title_status" not in columns:
        with _db.atomic():
            migrate(migrator.add_column("conversations", "title_status", Conversation.title_status))
            Conversation.update(title_status=TitleStatus.PENDING).where(Conversation.title == Conversation.id).execute()

    msg_columns = {c.name for c in _db.get_columns("messages")}
    msg_ops = []
    if "kind" not in msg_columns:
        msg_ops.append(migrator.add_column("messages", "kind", Message.kind))
    if "context_tokens" not in msg_columns:
        msg_ops.append(migrator.add_column("messages", "context_tokens", Message.context_tokens))
    if "summarized_until_id" not in msg_columns:
        msg_ops.append(migrator.add_column("messages", "summarized_until_id", Message.summarized_until_id))
    if "speaker" not in msg_columns:
        msg_ops.append(migrator.add_column("messages", "speaker", Message.speaker))
    if "background" not in msg_columns:
        msg_ops.append(migrator.add_column("messages", "background", Message.background))
    if msg_ops:
        with _db.atomic():
            migrate(*msg_ops)

    _migrate_cron_jobs(migrator)
    _migrate_cron_deliveries(migrator)


def _migrate_cron_jobs(migrator) -> None:
    from playhouse.migrate import migrate

    existing = {c.name for c in _db.get_columns("cron_jobs")}
    columns = (
        ("source", CronJob.source),
        ("mode", CronJob.mode),
        ("timezone", CronJob.timezone),
        ("next_run_at", CronJob.next_run_at),
        ("features_json", CronJob.features_json),
    )
    ops = [migrator.add_column("cron_jobs", col, field) for col, field in columns if col not in existing]
    if ops:
        with _db.atomic():
            migrate(*ops)
    if "is_owner" not in existing:
        # 同 memory_mode：避免 Peewee 重建表格時 ON DELETE CASCADE 刪掉 cron_runs。
        with _db.atomic():
            _db.execute_sql("ALTER TABLE cron_jobs ADD COLUMN is_owner INTEGER NOT NULL DEFAULT 0")
            # 舊版從不記錄建立者，且一律以主人權限執行；cron 預設只有主人能用，因此視為主人的工作。
            CronJob.update(is_owner=True).where(cast(CharField, CronJob.sender_user_id).is_null()).execute()


def _migrate_cron_deliveries(migrator) -> None:
    from playhouse.migrate import migrate

    existing = {c.name for c in _db.get_columns("cron_deliveries")}
    if "next_retry_at" not in existing:
        with _db.atomic():
            migrate(migrator.add_column("cron_deliveries", "next_retry_at", CronDelivery.next_retry_at))
    for column in ("is_owner", "maybe_delivered"):
        if column not in existing:
            _db.execute_sql(f"ALTER TABLE cron_deliveries ADD COLUMN {column} INTEGER NOT NULL DEFAULT 0")


class Database:
    """Injectable wrapper around the peewee SqliteDatabase proxy."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def init(self) -> None:
        """Connect and run migrations (create tables if not exist)."""
        _db.init(
            str(self._path),
            pragmas={
                "journal_mode": "wal",
                "foreign_keys": 1,
            },
        )
        _db.connect(reuse_if_open=True)
        _db.create_tables(_TABLES, safe=True)
        _migrate()

    def close(self) -> None:
        if not _db.is_closed():
            _db.close()

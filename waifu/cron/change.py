from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional

from waifu.cron.schedule import default_user_timezone, format_utc, normalize_schedule, parse_timestamp, resolve_timezone
from waifu_types import ConversationMode, IncomingRequest

if TYPE_CHECKING:
    from waifu.store.cron import CronStore
    from waifu.store.models import CronJob

JOB_ACTIONS = ("update", "delete", "enable", "disable")
_CONFIRMED_ACTIONS = ("create", "update", "enable")
_VALID_TYPES = ("at", "every", "cron")
_VALID_KINDS = ("reminder", "llm", "shell")


def can_access_job(job: "CronJob", request: Optional[IncomingRequest], *, is_owner: bool) -> bool:
    """主人可操作全部工作；其他人只能看到與操作自己建立的工作。"""
    if is_owner:
        return True
    if request is None or job.is_owner:
        return False
    if (job.source, job.sender_user_id) != (request.source, request.sender.user_id):
        return False
    # SESSION 沒有穩定身分（例如 HTTP 訪客共用預設 user_id），只認建立工作的那個對話
    return request.mode != ConversationMode.session or job.target_conversation_id == request.conversation_id


@dataclass(frozen=True)
class CronChange:
    """一次 cron 工具呼叫的解析結果；是否要確認、給主人看的內容、實際寫入的欄位都出自這裡。"""

    action: str
    job: Optional["CronJob"]  # create 時為 None
    fields: dict[str, Any]  # 要寫入資料庫的欄位
    content: dict[str, Any]  # 套用後的完整內容

    @property
    def requires_confirmation(self) -> bool:
        return self.action in _CONFIRMED_ACTIONS and self.content["kind"] == "shell"


def resolve_change(
    store: "CronStore",
    arguments: Mapping[str, Any],
    *,
    can_access: Callable[["CronJob"], bool],
    now: datetime,
    default_tz: Optional[str] = None,
) -> CronChange:
    """解析會變更工作的 cron 呼叫；參數無效、找不到工作或無權操作時拋出 ValueError。"""
    # 模型常以空字串表示「沒有填」
    args = {key: value for key, value in arguments.items() if value is not None and value != ""}
    action = str(args.get("action"))
    job = None if action == "create" else _find_job(store, action, args, can_access)

    current = _new_job_content(args, default_tz) if job is None else _job_content(job, default_tz)
    given = {
        key: args[key]
        for key in ("kind", "command", "schedule_type", "schedule", "timezone")
        if key in args and action in ("create", "update")
    }
    if action == "update" and not given:
        raise ValueError("update requires at least one field to change")
    content = {**current, **given}
    if given:
        _validate(content)

    fields = {key: content[key] for key in ("kind", "command") if key in given or action == "create"}
    if action in ("create", "enable") or given.keys() & {"schedule_type", "schedule", "timezone"}:
        schedule, next_run, tz_name = normalize_schedule(
            content["schedule_type"], content["schedule"], content["timezone"], now=now
        )
        content.update(schedule=schedule, timezone=tz_name)
        fields.update(
            type=content["schedule_type"], schedule=schedule, timezone=tz_name, next_run_at=format_utc(next_run)
        )
    if action == "enable":
        fields["enabled"] = True

    content["action"] = action
    if job is not None:
        content["id"] = str(job.id)
    change = CronChange(action=action, job=job, fields=fields, content=content)
    if change.requires_confirmation and content["schedule_type"] == "at":
        tz = resolve_timezone(content["timezone"])
        content["schedule"] = parse_timestamp(content["schedule"], tz).astimezone(tz).isoformat()
    return change


def _new_job_content(args: Mapping[str, Any], default_tz: Optional[str]) -> dict[str, Any]:
    if any(key not in args for key in ("name", "schedule_type", "schedule", "command")):
        raise ValueError("create requires: name, schedule_type, schedule, command")
    return {"name": args["name"], "kind": "reminder", "timezone": default_tz or default_user_timezone()}


def _job_content(job: "CronJob", default_tz: Optional[str]) -> dict[str, Any]:
    return {
        "name": str(job.name),
        "kind": str(job.kind),
        "command": str(job.command),
        "schedule_type": str(job.type),
        "schedule": str(job.schedule),
        "timezone": str(job.timezone) if job.timezone else default_tz or default_user_timezone(),
    }


def _validate(content: Mapping[str, Any]) -> None:
    if content["schedule_type"] not in _VALID_TYPES:
        raise ValueError(f"schedule_type must be one of {_VALID_TYPES}")
    if content["kind"] not in _VALID_KINDS:
        raise ValueError(f"kind must be one of {_VALID_KINDS}")


def _find_job(
    store: "CronStore", action: str, args: Mapping[str, Any], can_access: Callable[["CronJob"], bool]
) -> "CronJob":
    if action not in JOB_ACTIONS:
        raise ValueError(f"unknown action {action!r}. use: list, create, update, delete, enable, disable")
    if "id" in args:
        job = store.get(str(args["id"]))
    elif "name" in args:
        job = store.get_by_name(str(args["name"]))
    else:
        raise ValueError(f"{action} requires id or name")
    if job is None or not can_access(job):
        raise ValueError("cron job not found")
    return job

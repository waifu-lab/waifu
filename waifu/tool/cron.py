import json
from datetime import datetime
from typing import TYPE_CHECKING, Callable, Optional

from hai.tool import Tool
from peewee import IntegrityError

from waifu.cron.change import CronChange, can_access_job, resolve_change
from waifu.cron.schedule import utc_now
from waifu_types import IncomingRequest

if TYPE_CHECKING:
    from waifu.store.cron import CronStore
    from waifu.store.models import CronJob


def _cron_list(jobs: list["CronJob"]) -> str:
    if not jobs:
        return "[no cron jobs]"
    return "\n".join(
        f"id={j.id} name={j.name!r} type={j.type} schedule={j.schedule!r} "
        f"tz={j.timezone or 'default'} next_run={j.next_run_at or '-'} "
        f"kind={j.kind} source={j.source or '-'} enabled={j.enabled}"
        for j in jobs
    )


def _cron_create(store: "CronStore", request: Optional[IncomingRequest], change: CronChange, *, is_owner: bool) -> str:
    name = change.content["name"]
    try:
        job = store.create(
            name=name,
            target_conversation_id=request.conversation_id if request else None,
            sender_user_id=request.sender.user_id if request else None,
            sender_display_name=request.sender.display_name if request else None,
            source=request.source if request else None,
            mode=request.mode.value if request else None,
            features_json=json.dumps(sorted(request.features)) if request else "[]",
            is_owner=is_owner,
            **change.fields,
        )
    except IntegrityError:
        return f"[error] cron job name {name!r} already exists"
    return f"[ok] created cron job id={job.id} name={job.name!r} kind={job.kind} next_run={job.next_run_at}"


def _cron_apply(store: "CronStore", change: CronChange) -> str:
    job_id = change.content["id"]
    if change.action == "delete":
        store.remove(job_id)
        return f"[ok] deleted cron job {job_id}"
    if change.action == "disable":
        store.disable(job_id)
        return f"[ok] disabled cron job {job_id}"
    store.update(job_id, **change.fields)
    if change.action == "enable":
        return f"[ok] enabled cron job {job_id}"
    return f"[ok] updated cron job id={job_id} name={change.content['name']!r} kind={change.content['kind']}"


def make_cron_tool(
    store: "CronStore",
    request: Optional[IncomingRequest] = None,
    *,
    is_owner: bool = False,
    on_change: Optional[Callable[[], None]] = None,
    default_timezone: Optional[str] = None,
    now_fn: Callable[[], datetime] = utc_now,
) -> Tool:
    """Build the cron management tool bound to a CronStore and current IncomingRequest."""

    def _cron(
        action: str,
        name: Optional[str] = None,
        schedule_type: Optional[str] = None,
        schedule: Optional[str] = None,
        command: Optional[str] = None,
        kind: Optional[str] = None,
        timezone: Optional[str] = None,
        id: Optional[str] = None,
    ) -> str:
        def can_access(job: "CronJob") -> bool:
            return can_access_job(job, request, is_owner=is_owner)

        if action == "list":
            return _cron_list([job for job in store.list() if can_access(job)])
        try:
            change = resolve_change(
                store,
                {
                    "action": action,
                    "name": name,
                    "schedule_type": schedule_type,
                    "schedule": schedule,
                    "command": command,
                    "kind": kind,
                    "timezone": timezone,
                    "id": id,
                },
                can_access=can_access,
                now=now_fn(),
                default_tz=default_timezone,
            )
        except ValueError as exc:
            return f"[error] {exc}"
        if change.action == "create":
            result = _cron_create(store, request, change, is_owner=is_owner)
        else:
            result = _cron_apply(store, change)
        if on_change is not None:
            on_change()
        return result

    return Tool(
        name="cron",
        description=(
            "Manage scheduled reminders and cron jobs. "
            "Actions: list, create, update, delete, enable, disable. "
            "schedule_type: 'at' (ISO datetime), 'every' (e.g. '30m','2h'), 'cron' (cron expression). "
            "kind: 'reminder' (default; remind the user in this conversation), 'llm' (prompt the agent), "
            "or 'shell' (run a shell command; requires owner confirmation). "
            "Conversation, user, platform source, and timezone are automatically filled from the current chat."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list", "create", "update", "delete", "enable", "disable"],
                    "description": "Operation to perform.",
                },
                "name": {
                    "type": "string",
                    "description": "Job name. Required for create; used to look up for other actions.",
                },
                "schedule_type": {
                    "type": "string",
                    "enum": ["at", "every", "cron"],
                    "description": "Scheduling type. Required for create.",
                },
                "schedule": {
                    "type": "string",
                    "description": "Schedule value (ISO datetime / interval / cron expr). Required for create.",
                },
                "command": {
                    "type": "string",
                    "description": "Reminder message, LLM prompt, or shell command. Required for create.",
                },
                "kind": {
                    "type": "string",
                    "enum": ["reminder", "llm", "shell"],
                    "description": "Execution kind (default: reminder).",
                    "default": "reminder",
                },
                "timezone": {
                    "type": "string",
                    "description": "Optional IANA timezone (e.g. 'Asia/Taipei'). Defaults to the user's timezone.",
                },
                "id": {
                    "type": "string",
                    "description": "Job ID. Use for update/delete/enable/disable when name is ambiguous.",
                },
            },
            "required": ["action"],
        },
        func=_cron,
    )

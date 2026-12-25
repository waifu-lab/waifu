import json
from datetime import datetime
from typing import TYPE_CHECKING, Callable, Optional

from hai.tool import Tool
from peewee import IntegrityError

from waifu.cron.schedule import default_user_timezone, format_utc, normalize_schedule, utc_now
from waifu_types import IncomingRequest

if TYPE_CHECKING:
    from waifu.store.cron import CronStore

_VALID_TYPES = ("at", "every", "cron")
_VALID_KINDS = ("reminder", "llm", "shell")


def _cron_list(store: "CronStore") -> str:
    jobs = store.list()
    if not jobs:
        return "[no cron jobs]"
    return "\n".join(
        f"id={j.id} name={j.name!r} type={j.type} schedule={j.schedule!r} "
        f"tz={j.timezone or 'default'} next_run={j.next_run_at or '-'} "
        f"kind={j.kind} source={j.source or '-'} enabled={j.enabled}"
        for j in jobs
    )


def _cron_create(
    store: "CronStore",
    request: Optional[IncomingRequest],
    *,
    is_owner: bool,
    name: Optional[str],
    schedule_type: Optional[str],
    schedule: Optional[str],
    command: Optional[str],
    kind: Optional[str],
    tz_name: Optional[str],
    default_tz: Optional[str],
    now: datetime,
    on_change: Optional[Callable[[], None]],
) -> str:
    if not name or not schedule_type or not schedule or not command:
        return "[error] create requires: name, schedule_type, schedule, command"
    if schedule_type not in _VALID_TYPES:
        return f"[error] schedule_type must be one of {_VALID_TYPES}"
    job_kind = kind or "reminder"
    if job_kind not in _VALID_KINDS:
        return f"[error] kind must be one of {_VALID_KINDS}"

    effective_tz = tz_name or default_tz or default_user_timezone()
    try:
        stored_schedule, next_run_utc, resolved_tz = normalize_schedule(schedule_type, schedule, effective_tz, now=now)
    except ValueError as exc:
        return f"[error] {exc}"

    try:
        job = store.create(
            name=name,
            type=schedule_type,
            schedule=stored_schedule,
            command=command,
            kind=job_kind,
            target_conversation_id=request.conversation_id if request else None,
            sender_user_id=request.sender.user_id if request else None,
            sender_display_name=request.sender.display_name if request else None,
            source=request.source if request else None,
            mode=request.mode.value if request else None,
            timezone=resolved_tz,
            next_run_at=format_utc(next_run_utc),
            features_json=json.dumps(sorted(request.features)) if request else "[]",
            is_owner=is_owner,
        )
    except IntegrityError:
        return f"[error] cron job name {name!r} already exists"

    if on_change is not None:
        on_change()
    return f"[ok] created cron job id={job.id} name={job.name!r} kind={job.kind} next_run={job.next_run_at}"


def _build_update_fields(
    job,
    *,
    schedule_type: Optional[str],
    schedule: Optional[str],
    command: Optional[str],
    kind: Optional[str],
    tz_name: Optional[str],
    default_tz: Optional[str],
    now: datetime,
) -> dict[str, object]:
    new_type = schedule_type or str(job.type)
    if new_type not in _VALID_TYPES:
        raise ValueError(f"schedule_type must be one of {_VALID_TYPES}")
    new_kind = kind or str(job.kind)
    if new_kind not in _VALID_KINDS:
        raise ValueError(f"kind must be one of {_VALID_KINDS}")

    updates: dict[str, object] = {}
    if command is not None:
        updates["command"] = command
    if kind is not None:
        updates["kind"] = new_kind
    if schedule_type is not None or schedule is not None or tz_name is not None:
        new_schedule = schedule if schedule is not None else str(job.schedule)
        new_tz = tz_name if tz_name is not None else (str(job.timezone) if job.timezone else default_tz)
        stored_schedule, next_run_utc, resolved_tz = normalize_schedule(new_type, new_schedule, new_tz, now=now)
        updates.update(
            type=new_type,
            schedule=stored_schedule,
            timezone=resolved_tz,
            next_run_at=format_utc(next_run_utc),
        )
    return updates


def _cron_update(
    store: "CronStore",
    *,
    is_owner: bool,
    job_id: Optional[str],
    name: Optional[str],
    schedule_type: Optional[str],
    schedule: Optional[str],
    command: Optional[str],
    kind: Optional[str],
    tz_name: Optional[str],
    default_tz: Optional[str],
    now: datetime,
    on_change: Optional[Callable[[], None]],
) -> str:
    if not job_id and not name:
        return "[error] update requires id or name"
    job = store.get(job_id) if job_id else store.get_by_name(name or "")
    if job is None:
        return "[error] cron job not found"
    if job.is_owner and not is_owner:
        return "[error] only the owner can update this job"

    try:
        updates = _build_update_fields(
            job,
            schedule_type=schedule_type,
            schedule=schedule,
            command=command,
            kind=kind,
            tz_name=tz_name,
            default_tz=default_tz,
            now=now,
        )
    except ValueError as exc:
        return f"[error] {exc}"

    if not updates:
        return "[error] update requires at least one field to change"

    updated = store.update(str(job.id), **updates)
    if on_change is not None:
        on_change()
    assert updated is not None
    return f"[ok] updated cron job id={updated.id} name={updated.name!r} kind={updated.kind}"


def _cron_mutate(
    store: "CronStore",
    action: str,
    job_id: Optional[str],
    name: Optional[str],
    *,
    default_tz: Optional[str],
    now: datetime,
    on_change: Optional[Callable[[], None]],
) -> str:
    if not job_id and not name:
        return f"[error] {action} requires id or name"
    job = store.get(job_id) if job_id else store.get_by_name(name or "")
    if job is None:
        return "[error] cron job not found"
    jid = str(job.id)
    if action == "delete":
        store.remove(jid)
        if on_change is not None:
            on_change()
        return f"[ok] deleted cron job {jid}"
    if action == "enable":
        tz_name = str(job.timezone) if job.timezone else default_tz
        try:
            stored_schedule, next_run_utc, resolved_tz = normalize_schedule(
                str(job.type), str(job.schedule), tz_name, now=now
            )
        except ValueError as exc:
            return f"[error] {exc}"
        store.update(
            jid,
            enabled=True,
            schedule=stored_schedule,
            timezone=resolved_tz,
            next_run_at=format_utc(next_run_utc),
        )
        if on_change is not None:
            on_change()
        return f"[ok] enabled cron job {jid}"
    store.disable(jid)
    if on_change is not None:
        on_change()
    return f"[ok] disabled cron job {jid}"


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
        now = now_fn()
        if action == "list":
            return _cron_list(store)
        if action == "create":
            return _cron_create(
                store,
                request,
                is_owner=is_owner,
                name=name,
                schedule_type=schedule_type,
                schedule=schedule,
                command=command,
                kind=kind,
                tz_name=timezone,
                default_tz=default_timezone,
                now=now,
                on_change=on_change,
            )
        if action == "update":
            return _cron_update(
                store,
                is_owner=is_owner,
                job_id=id,
                name=name,
                schedule_type=schedule_type,
                schedule=schedule,
                command=command,
                kind=kind,
                tz_name=timezone,
                default_tz=default_timezone,
                now=now,
                on_change=on_change,
            )
        if action in ("delete", "enable", "disable"):
            return _cron_mutate(
                store,
                action,
                id,
                name,
                default_tz=default_timezone,
                now=now,
                on_change=on_change,
            )
        return f"[error] unknown action {action!r}. use: list, create, update, delete, enable, disable"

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

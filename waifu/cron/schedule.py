import os
import re
import sys
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import TYPE_CHECKING, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from croniter import croniter
from dateutil import tz as dateutil_tz

if TYPE_CHECKING:
    from waifu.store.models import CronJob

_OFFSET_RE = re.compile(r"^(?:UTC)?([+-])(\d{2}):?(\d{2})$", re.IGNORECASE)

# Common Windows TimeZoneKeyName -> IANA mapping (CLDR windowsZones)
_WINDOWS_TZ_MAP: dict[str, str] = {
    "UTC": "UTC",
    "GMT Standard Time": "Europe/London",
    "Greenwich Standard Time": "Atlantic/Reykjavik",
    "W. Europe Standard Time": "Europe/Berlin",
    "Central Europe Standard Time": "Europe/Budapest",
    "Romance Standard Time": "Europe/Paris",
    "Central European Standard Time": "Europe/Warsaw",
    "E. Europe Standard Time": "Europe/Chisinau",
    "FLE Standard Time": "Europe/Kyiv",
    "GTB Standard Time": "Europe/Bucharest",
    "Russian Standard Time": "Europe/Moscow",
    "Turkey Standard Time": "Europe/Istanbul",
    "Israel Standard Time": "Asia/Jerusalem",
    "Arabian Standard Time": "Asia/Dubai",
    "India Standard Time": "Asia/Kolkata",
    "SE Asia Standard Time": "Asia/Bangkok",
    "Singapore Standard Time": "Asia/Singapore",
    "China Standard Time": "Asia/Shanghai",
    "Taipei Standard Time": "Asia/Taipei",
    "Tokyo Standard Time": "Asia/Tokyo",
    "Korea Standard Time": "Asia/Seoul",
    "AUS Eastern Standard Time": "Australia/Sydney",
    "New Zealand Standard Time": "Pacific/Auckland",
    "Hawaiian Standard Time": "Pacific/Honolulu",
    "Alaskan Standard Time": "America/Anchorage",
    "Pacific Standard Time": "America/Los_Angeles",
    "Mountain Standard Time": "America/Denver",
    "Central Standard Time": "America/Chicago",
    "Eastern Standard Time": "America/New_York",
    "Atlantic Standard Time": "America/Halifax",
    "E. South America Standard Time": "America/Sao_Paulo",
}


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def format_utc(dt: datetime) -> str:
    if dt.tzinfo is None:
        raise ValueError("datetime must be timezone-aware")
    return dt.astimezone(timezone.utc).isoformat()


def _format_offset(offset: Optional[timedelta]) -> str:
    if offset is None or offset == timedelta(0):
        return "UTC"
    total_seconds = int(offset.total_seconds())
    sign = "+" if total_seconds >= 0 else "-"
    total_seconds = abs(total_seconds)
    hours, remainder = divmod(total_seconds, 3600)
    minutes = remainder // 60
    return f"{sign}{hours:02d}:{minutes:02d}"


def _windows_iana_timezone() -> Optional[str]:
    if sys.platform != "win32":
        return None
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\TimeZoneInformation",
        ) as key:
            win_name, _ = winreg.QueryValueEx(key, "TimeZoneKeyName")
        return _WINDOWS_TZ_MAP.get(str(win_name))
    except OSError:
        return None


def _posix_iana_timezone() -> Optional[str]:
    localtime = Path("/etc/localtime")
    if not localtime.is_symlink():
        return None
    target = str(localtime.resolve())
    marker = "zoneinfo/"
    idx = target.find(marker)
    if idx != -1:
        return target[idx + len(marker) :]
    return None


def default_user_timezone() -> str:
    env_tz = os.environ.get("TZ", "").strip()
    if env_tz:
        try:
            resolve_timezone(env_tz)
            return env_tz
        except ValueError:
            pass

    detected = _windows_iana_timezone() or _posix_iana_timezone()
    if detected:
        return detected

    local_tz = datetime.now().astimezone().tzinfo
    key = getattr(local_tz, "key", None)
    if isinstance(key, str) and key:
        return key
    return _format_offset(datetime.now().astimezone().utcoffset())


def resolve_timezone(tz_name: Optional[str]) -> tzinfo:
    name = (tz_name or "").strip()
    if not name:
        name = default_user_timezone()
    if name.upper() in ("UTC", "Z"):
        return timezone.utc

    match = _OFFSET_RE.fullmatch(name)
    if match:
        sign = 1 if match.group(1) == "+" else -1
        hours = int(match.group(2))
        minutes = int(match.group(3))
        if hours > 23 or minutes > 59:
            raise ValueError(f"Invalid timezone offset: {tz_name!r}")
        return timezone(timedelta(hours=hours, minutes=minutes) * sign)

    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, KeyError, ModuleNotFoundError):
        pass

    candidate = dateutil_tz.gettz(name)
    if isinstance(candidate, (dateutil_tz.tzfile, dateutil_tz.tzutc)):
        return candidate

    raise ValueError(f"Unknown timezone: {tz_name!r}")


def parse_interval(s: str) -> timedelta:
    """解析 '30s' / '5m' / '2h' / '1d' / '1h30m' / '2d4h' → timedelta。"""
    cleaned = s.strip().lower()
    if not cleaned:
        raise ValueError(f"Empty interval: {s!r}")

    matches = list(re.finditer(r"(\d+)([smhd])", cleaned))
    if not matches or "".join(m.group(0) for m in matches) != cleaned:
        raise ValueError(f"Invalid interval: {s!r}")

    units = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days"}
    total = timedelta()
    try:
        for m in matches:
            total += timedelta(**{units[m.group(2)]: int(m.group(1))})
    except OverflowError:
        raise ValueError(f"Interval too large: {s[:50]!r}") from None

    if total <= timedelta(0):
        raise ValueError(f"Interval must be positive: {s!r}")
    return total


def _after_interval(current: datetime, schedule: str) -> datetime:
    try:
        return current + parse_interval(schedule)
    except OverflowError:
        raise ValueError(f"Interval too large: {schedule[:50]!r}") from None


def parse_timestamp(raw: str, default_tz: tzinfo) -> datetime:
    text = raw.strip()
    if not text:
        raise ValueError("Empty timestamp")
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=default_tz)
    try:
        return dt.astimezone(timezone.utc)
    except OverflowError:
        raise ValueError(f"Timestamp out of range: {raw!r}") from None


def normalize_schedule(
    schedule_type: str,
    schedule: str,
    tz_name: Optional[str],
    now: Optional[datetime] = None,
) -> tuple[str, datetime, str]:
    """Validate schedule and return (stored_schedule, next_run_utc, resolved_tz_name)."""
    resolved_tz_name = (tz_name or "").strip() or default_user_timezone()
    tz = resolve_timezone(resolved_tz_name)
    current = (now or utc_now()).astimezone(timezone.utc)

    if schedule_type == "at":
        target = parse_timestamp(schedule, tz)
        return format_utc(target), target, resolved_tz_name

    if schedule_type == "every":
        return schedule.strip().lower(), _after_interval(current, schedule), resolved_tz_name

    if schedule_type == "cron":
        expr = schedule.strip()
        try:
            next_local = croniter(expr, current.astimezone(tz)).get_next(datetime)
        except Exception as exc:
            raise ValueError(f"Invalid cron expression {schedule!r}: {exc}") from exc
        if next_local.tzinfo is None:
            next_local = next_local.replace(tzinfo=tz)
        return expr, next_local.astimezone(timezone.utc), resolved_tz_name

    raise ValueError(f"Unknown schedule type: {schedule_type!r}")


def compute_next_run(
    job: "CronJob",
    after: datetime,
    default_tz_name: Optional[str] = None,
) -> datetime:
    """Compute the next run time (timezone-aware UTC) for a job after `after`."""
    job_type = str(job.type)
    schedule = str(job.schedule)
    tz_name = str(job.timezone) if job.timezone else default_tz_name
    tz = resolve_timezone(tz_name)
    after_utc = after.astimezone(timezone.utc)

    if job_type == "at":
        return parse_timestamp(schedule, tz)

    if job_type == "every":
        return _after_interval(after_utc, schedule)

    if job_type == "cron":
        try:
            next_local = croniter(schedule.strip(), after_utc.astimezone(tz)).get_next(datetime)
        except Exception as exc:
            raise ValueError(f"Invalid cron expression {schedule!r}: {exc}") from exc
        if next_local.tzinfo is None:
            next_local = next_local.replace(tzinfo=tz)
        return next_local.astimezone(timezone.utc)

    raise ValueError(f"Unknown schedule type: {job_type!r}")


def due_time_for_job(
    job: "CronJob",
    now: datetime,
    default_tz_name: Optional[str] = None,
) -> datetime:
    """Validate job and return its persisted or freshly computed due time (timezone-aware UTC)."""
    # Always validate timezone and schedule so corrupted rows are detected immediately.
    computed = compute_next_run(job, now, default_tz_name=default_tz_name)
    stored_next = job.next_run_at
    if stored_next:
        return parse_timestamp(str(stored_next), timezone.utc)
    return computed


def advance_next_run(
    job: "CronJob",
    now: datetime,
    default_tz_name: Optional[str] = None,
) -> Optional[datetime]:
    """Compute the next run time after a job fires. Returns None for one-shot 'at' jobs."""
    if str(job.type) == "at":
        return None
    return compute_next_run(job, now, default_tz_name=default_tz_name)


def format_local_time(dt_utc: datetime, tz_name: Optional[str]) -> str:
    try:
        tz = resolve_timezone(tz_name)
    except ValueError:
        tz = timezone.utc
    return dt_utc.astimezone(tz).strftime("%Y-%m-%d %H:%M")

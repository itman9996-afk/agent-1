"""Deterministic scheduling tools for the personal planning agent."""

from __future__ import annotations

from datetime import date as Date, datetime, time, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

try:
    TEHRAN_TZ = ZoneInfo("Asia/Tehran")
except ZoneInfoNotFoundError:  # Windows may not have an OS timezone database.
    # Iran currently uses UTC+03:30 year-round. Install `tzdata` for the
    # historical IANA timezone database when working with past dates.
    TEHRAN_TZ = timezone(timedelta(hours=3, minutes=30), name="Asia/Tehran")

DEFAULT_DAY_START = "09:00"
DEFAULT_DAY_END = "18:00"
DEFAULT_FIXED_DURATION_MINUTES = 60


def get_tehran_now() -> datetime:
    """Return the current time in Iran."""
    return datetime.now(TEHRAN_TZ)


def _parse_date(value: Any) -> Date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, Date):
        return value
    if value is None or str(value).strip() == "":
        raise ValueError("تاریخ مشخص نشده است.")
    return Date.fromisoformat(str(value).strip()[:10])


def _to_tehran_naive(value: datetime) -> datetime:
    if value.tzinfo is not None:
        value = value.astimezone(TEHRAN_TZ).replace(tzinfo=None)
    return value


def _parse_datetime(value: Any, reference_date: Any = None) -> datetime | None:
    """Parse ISO datetime or a time string (HH:MM / HH:MM:SS)."""
    if value is None or str(value).strip() == "":
        return None
    if isinstance(value, datetime):
        return _to_tehran_naive(value)

    text = str(value).strip()
    if "T" in text or (len(text) > 10 and " " in text and text[4:5] == "-"):
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return _to_tehran_naive(parsed)

    parsed_time = None
    for fmt in ("%H:%M", "%H:%M:%S"):
        try:
            parsed_time = datetime.strptime(text, fmt).time()
            break
        except ValueError:
            pass
    if parsed_time is None:
        raise ValueError(f"فرمت زمان نامعتبر است: {text}")
    if reference_date is None:
        raise ValueError("برای تفسیر ساعت، تاریخ مرجع لازم است.")
    return datetime.combine(_parse_date(reference_date), parsed_time)


def _date_from_task(task: dict[str, Any]) -> Date | None:
    """Find a scheduling date from date or a full start/end datetime."""
    value = task.get("date")
    if value:
        return _parse_date(value)
    for key in ("start_time", "end_time"):
        value = task.get(key)
        if value:
            parsed = _parse_datetime(value)
            if parsed is not None:
                return parsed.date()
    return None


def _parse_boundary(value: Any, default: str, day: Date) -> time:
    if value is None or str(value).strip() == "":
        return datetime.strptime(default, "%H:%M").time()
    parsed = _parse_datetime(value, day)
    if parsed is None or parsed.date() != day:
        raise ValueError("تاریخ ساعت کاری باید با تاریخ برنامه یکسان باشد.")
    return parsed.time()


def _is_full_day_placeholder(day_start: Any, day_end: Any, day: Date) -> bool:
    """Recognize model-generated 00:00..23:59:59 as a placeholder."""
    if not day_start or not day_end:
        return False
    try:
        start = _parse_datetime(day_start, day)
        end = _parse_datetime(day_end, day)
        return bool(
            start
            and end
            and start.date() == day
            and end.date() == day
            and start.time() == time(0, 0)
            and end.time() >= time(23, 59)
        )
    except (TypeError, ValueError):
        return False


def _parse_conflict_time(value: Any) -> datetime:
    if value is None or str(value).strip() == "":
        raise ValueError("زمان خالی است.")
    text = str(value).strip()
    if "T" in text or (len(text) > 10 and " " in text and text[4:5] == "-"):
        parsed = _parse_datetime(text)
        if parsed is None:
            raise ValueError("زمان معتبر نیست.")
        return parsed
    for fmt in ("%H:%M", "%H:%M:%S"):
        try:
            parsed_time = datetime.strptime(text, fmt).time()
            return datetime.combine(Date(2000, 1, 1), parsed_time)
        except ValueError:
            pass
    raise ValueError(f"فرمت زمان نامعتبر است: {text}")


def check_conflicts(
    start_time_1: str,
    end_time_1: str,
    start_time_2: str,
    end_time_2: str,
) -> dict[str, Any]:
    """Check whether two half-open time ranges overlap."""
    start_1 = _parse_conflict_time(start_time_1)
    end_1 = _parse_conflict_time(end_time_1)
    start_2 = _parse_conflict_time(start_time_2)
    end_2 = _parse_conflict_time(end_time_2)

    if end_1 <= start_1:
        raise ValueError("پایان بازه اول باید بعد از شروع آن باشد.")
    if end_2 <= start_2:
        raise ValueError("پایان بازه دوم باید بعد از شروع آن باشد.")

    conflict = start_1 < end_2 and start_2 < end_1
    return {
        "has_conflict": conflict,
        "message": "تداخل زمانی وجود دارد." if conflict else "تداخل زمانی وجود ندارد.",
    }


def _positive_duration(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = int(value)
    except (TypeError, ValueError):
        return None
    return result if result > 0 else None


def _duration_between(start: datetime, end: datetime) -> int | None:
    seconds = (end - start).total_seconds()
    if seconds <= 0 or seconds % 60 != 0:
        return None
    return int(seconds // 60)


def _priority_rank(task: dict[str, Any]) -> int:
    return {"high": 0, "medium": 1, "low": 2}.get(
        str(task.get("priority", "medium")).lower(), 1
    )


def _schedule_item(
    task: dict[str, Any],
    start: datetime,
    end: datetime,
    is_fixed: bool,
    duration_estimated: bool = False,
) -> dict[str, Any]:
    item = {
        "id": task.get("id"),
        "title": task.get("title", "وظیفه بدون عنوان"),
        "start_time": start.isoformat(),
        "end_time": end.isoformat(),
        "is_fixed": is_fixed,
        "priority": task.get("priority", "medium"),
    }
    if duration_estimated:
        item["duration_estimated"] = True
    return item


def _first_available_start(
    candidate: datetime,
    duration: int,
    events: list[dict[str, Any]],
    work_end: datetime,
) -> datetime | None:
    """Find the earliest slot that fits without overlapping scheduled events."""
    for event in sorted(events, key=lambda x: x["start_time"]):
        event_start = datetime.fromisoformat(event["start_time"])
        event_end = datetime.fromisoformat(event["end_time"])
        candidate_end = candidate + timedelta(minutes=duration)

        if candidate_end <= event_start:
            return candidate
        if candidate < event_end and candidate_end > event_start:
            candidate = event_end

    return candidate if candidate + timedelta(minutes=duration) <= work_end else None


def create_schedule(
    tasks: list[dict[str, Any]],
    day_start: str = DEFAULT_DAY_START,
    day_end: str = DEFAULT_DAY_END,
    default_fixed_duration_minutes: int = DEFAULT_FIXED_DURATION_MINUTES,
) -> dict[str, Any]:
    """Create a one-day schedule while preserving fixed-event start times.

    A fixed event with a known start but no end/duration reserves a provisional
    60-minute block by default. The task itself remains unknown-duration; the
    schedule item is marked ``duration_estimated`` so this is not represented
    as a confirmed user-provided duration.
    """
    if not isinstance(tasks, (list, tuple)):
        raise TypeError("tasks باید فهرستی از وظایف باشد.")
    if not tasks:
        return {"schedule": [], "unscheduled": [], "tasks": [], "error": None}

    normalized = [dict(task) for task in tasks]
    try:
        program_day = next(
            (_date_from_task(task) for task in normalized if _date_from_task(task) is not None),
            None,
        )
    except (TypeError, ValueError) as exc:
        return {
            "schedule": [], "unscheduled": [], "tasks": normalized,
            "error": f"تاریخ یکی از وظایف معتبر نیست: {exc}",
        }

    if program_day is None:
        return {
            "schedule": [], "unscheduled": [], "tasks": normalized,
            "error": "تاریخ برنامه مشخص نشده است.",
        }

    day_text = program_day.isoformat()
    for task in normalized:
        try:
            task_day = _date_from_task(task)
        except (TypeError, ValueError) as exc:
            return {
                "schedule": [], "unscheduled": [], "tasks": normalized,
                "error": f"تاریخ وظیفه «{task.get('title', '')}» معتبر نیست: {exc}",
            }
        if task_day is not None and task_day != program_day:
            return {
                "schedule": [], "unscheduled": [], "tasks": normalized,
                "error": "تمام وظایف ارسالی به create_schedule باید مربوط به یک روز باشند.",
            }
        task["date"] = day_text

    if _is_full_day_placeholder(day_start, day_end, program_day):
        day_start, day_end = DEFAULT_DAY_START, DEFAULT_DAY_END

    try:
        start_boundary = _parse_boundary(day_start, DEFAULT_DAY_START, program_day)
        end_boundary = _parse_boundary(day_end, DEFAULT_DAY_END, program_day)
    except ValueError as exc:
        return {"schedule": [], "unscheduled": [], "tasks": normalized, "error": str(exc)}

    work_start = datetime.combine(program_day, start_boundary)
    work_end = datetime.combine(program_day, end_boundary)
    if work_end <= work_start:
        return {
            "schedule": [], "unscheduled": [], "tasks": normalized,
            "error": "پایان ساعت کاری باید بعد از شروع آن باشد.",
        }

    schedule: list[dict[str, Any]] = []
    unscheduled: list[dict[str, str]] = []
    fixed_tasks = [task for task in normalized if task.get("is_fixed") is True]
    flexible_tasks = [task for task in normalized if task.get("is_fixed") is not True]

    # First reserve fixed events at their requested times.
    for task in fixed_tasks:
        title = task.get("title", "وظیفه بدون عنوان")
        try:
            start = _parse_datetime(task.get("start_time"), program_day)
            explicit_end = _parse_datetime(task.get("end_time"), program_day)
        except ValueError as exc:
            unscheduled.append({"task": title, "reason": f"زمان رویداد معتبر نیست: {exc}"})
            continue

        if start is None:
            unscheduled.append({"task": title, "reason": "زمان شروع رویداد ثابت مشخص نیست."})
            continue
        if start.date() != program_day:
            unscheduled.append({"task": title, "reason": "تاریخ شروع رویداد با تاریخ برنامه متفاوت است."})
            continue

        estimated = False
        if explicit_end is not None:
            if explicit_end.date() != program_day:
                unscheduled.append({"task": title, "reason": "تاریخ پایان رویداد با تاریخ برنامه متفاوت است."})
                continue
            duration = _duration_between(start, explicit_end)
            if duration is None:
                unscheduled.append({"task": title, "reason": "زمان پایان رویداد باید بعد از شروع و با دقت دقیقه باشد."})
                continue
            end = explicit_end
        else:
            duration = _positive_duration(task.get("duration_minutes"))
            if duration is None:
                duration = _positive_duration(default_fixed_duration_minutes)
                if duration is None:
                    unscheduled.append({"task": title, "reason": "مدت زمان رویداد مشخص نیست."})
                    continue
                estimated = True
            end = start + timedelta(minutes=duration)

        if start < work_start or end > work_end:
            unscheduled.append({"task": title, "reason": "رویداد ثابت خارج از ساعات کاری است."})
            continue

        schedule.append(_schedule_item(task, start, end, True, estimated))

    schedule.sort(key=lambda item: item["start_time"])

    # Fixed commitments may never overlap. Return a clear tool error instead
    # of silently moving either commitment.
    for previous, current in zip(schedule, schedule[1:]):
        previous_end = datetime.fromisoformat(previous["end_time"])
        current_start = datetime.fromisoformat(current["start_time"])
        if previous_end > current_start:
            return {
                "schedule": schedule,
                "unscheduled": unscheduled,
                "tasks": normalized,
                "error": f"رویدادهای ثابت «{previous['title']}» و «{current['title']}» تداخل دارند.",
            }

    # Flexible tasks are placed by priority, preserving original order for ties.
    flexible_tasks = sorted(enumerate(flexible_tasks), key=lambda pair: (_priority_rank(pair[1]), pair[0]))
    for _, task in flexible_tasks:
        title = task.get("title", "وظیفه بدون عنوان")
        duration = _positive_duration(task.get("duration_minutes"))
        if duration is None:
            unscheduled.append({"task": title, "reason": "مدت وظیفه مشخص نیست یا معتبر نیست."})
            continue

        try:
            preferred_start = _parse_datetime(task.get("start_time"), program_day)
        except ValueError as exc:
            unscheduled.append({"task": title, "reason": f"ساعت ترجیحی معتبر نیست: {exc}"})
            continue
        if preferred_start and preferred_start.date() != program_day:
            unscheduled.append({"task": title, "reason": "تاریخ ساعت ترجیحی با تاریخ برنامه متفاوت است."})
            continue

        candidate = max(work_start, preferred_start) if preferred_start else work_start
        start = _first_available_start(candidate, duration, schedule, work_end)
        if start is None:
            unscheduled.append({"task": title, "reason": "زمان آزاد کافی در ساعات کاری وجود ندارد."})
            continue
        end = start + timedelta(minutes=duration)
        schedule.append(_schedule_item(task, start, end, False))
        schedule.sort(key=lambda item: item["start_time"])

    # Final invariant: no scheduled blocks overlap.
    schedule.sort(key=lambda item: item["start_time"])
    for previous, current in zip(schedule, schedule[1:]):
        previous_end = datetime.fromisoformat(previous["end_time"])
        current_start = datetime.fromisoformat(current["start_time"])
        if previous_end > current_start:
            raise RuntimeError("خطای داخلی: برنامه نهایی دارای تداخل زمانی است.")

    return {
        "schedule": schedule,
        "unscheduled": unscheduled,
        "tasks": normalized,
        "error": None,
    }


def reschedule_tasks(
    tasks: list[dict[str, Any]] | None = None,
    updates: list[dict[str, Any]] | None = None,
    additions: list[dict[str, Any]] | None = None,
    remove_ids: list[str] | None = None,
    day_start: str = DEFAULT_DAY_START,
    day_end: str = DEFAULT_DAY_END,
) -> dict[str, Any]:
    """Apply task additions/updates/removals and rebuild the schedule."""
    if tasks is None:
        return {
            "schedule": [], "unscheduled": [], "tasks": [],
            "error": "وظایف قبلی برای باززمان‌بندی ارسال نشده‌اند.",
        }
    if not isinstance(tasks, (list, tuple)):
        raise TypeError("tasks باید فهرستی از وظایف باشد.")

    updated = [dict(task) for task in tasks]
    updates = updates or []
    additions = additions or []
    remove_ids = set(remove_ids or [])

    updated = [task for task in updated if task.get("id") not in remove_ids]
    default_day = next((_date_from_task(task) for task in updated if _date_from_task(task)), None)

    for change in updates:
        task_id = change.get("id")
        if not task_id:
            raise ValueError("هر تغییر باید شناسه وظیفه داشته باشد.")
        target = next((task for task in updated if task.get("id") == task_id), None)
        if target is None:
            raise ValueError(f"وظیفه با شناسه {task_id} پیدا نشد.")
        target.update({key: value for key, value in change.items() if key != "id"})

    existing_ids = {task.get("id") for task in updated if task.get("id")}
    for addition in additions:
        new_task = dict(addition)
        task_id = new_task.get("id")
        if not task_id:
            raise ValueError("هر وظیفه جدید باید شناسه داشته باشد.")
        if task_id in existing_ids:
            raise ValueError(f"شناسه وظیفه تکراری است: {task_id}")
        if not new_task.get("date") and default_day:
            new_task["date"] = default_day.isoformat()
        updated.append(new_task)
        existing_ids.add(task_id)

    result = create_schedule(updated, day_start=day_start, day_end=day_end)
    result["tasks"] = updated
    return result

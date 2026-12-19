"""Conversational orchestration for the personal planning agent.

The LLM extracts candidate tasks. Python owns task identity, pending
clarifications, deterministic short-answer parsing, scheduling and persistence.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from copy import deepcopy
from datetime import date, datetime, timedelta
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from app.extraction import (
    normalize_extraction,
    normalize_text as normalize_extraction_text,
    resolve_reference_date,
)
from app.memory import AgentMemory
from app.prompts import SYSTEM_PROMPT
from app.tools import (
    DEFAULT_DAY_END,
    DEFAULT_DAY_START,
    TEHRAN_TZ,
    check_conflicts,
    create_schedule,
    get_tehran_now,
    reschedule_tasks,
)

load_dotenv()
MODEL = os.getenv("AVALAI_MODEL")


def _make_client() -> OpenAI | None:
    api_key = os.getenv("AVALAI_API_KEY")
    base_url = os.getenv("AVALAI_BASE_URL")
    if not api_key:
        return None
    return OpenAI(api_key=api_key, base_url=base_url or None)


client = _make_client()

EXTRACT_TASKS_TOOL = {
    "type": "function",
    "function": {
        "name": "extract_tasks",
        "description": "استخراج وظایف و اطلاعات زمانی از پیام کاربر در قالب ساختاریافته",
        "parameters": {
            "type": "object",
            "properties": {
                "tasks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "title": {"type": "string"},
                            "date": {"type": ["string", "null"]},
                            "duration_minutes": {"type": ["integer", "null"]},
                            "priority": {"type": "string", "enum": ["low", "medium", "high"]},
                            "deadline": {"type": ["string", "null"]},
                            "start_time": {"type": ["string", "null"]},
                            "end_time": {"type": ["string", "null"]},
                            "is_fixed": {"type": "boolean"},
                            "status": {"type": "string", "enum": ["todo", "in_progress", "done"]},
                        },
                        "required": ["title"],
                        "additionalProperties": True,
                    },
                },
                "questions": {"type": "array", "items": {"type": "string"}},
                "needs_clarification": {"type": "boolean"},
            },
            "required": ["tasks", "questions", "needs_clarification"],
            "additionalProperties": False,
        },
    },
}

# Kept for compatibility with the earlier project structure.
TOOLS = [EXTRACT_TASKS_TOOL]


_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_NUMBER_WORDS = {
    "یک": 1, "یه": 1, "اول": 1,
    "دو": 2, "سه": 3, "چهار": 4, "پنج": 5,
    "شش": 6, "شیش": 6, "هفت": 7, "هشت": 8,
    "نه": 9, "ده": 10,
}
_WEEKDAYS = {
    "شنبه": 5,
    "یکشنبه": 6,
    "دوشنبه": 0,
    "سه شنبه": 1,
    "چهارشنبه": 2,
    "پنجشنبه": 3,
    "جمعه": 4,
}
_ORDINARY_CUES = (
    "ورزش", "گزارش", "مطالعه", "ایمیل", "نوشتن", "تمرین", "خرید",
    "طراحی", "برنامه نویسی", "پروژه", "کار روی",
)
_EVENT_CUES = ("جلسه", "قرار", "کلاس", "مصاحبه", "پرواز", "ویزیت", "ملاقات")


def normalize_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = text.translate(_DIGITS).replace("ي", "ی").replace("ك", "ک")
    text = text.replace("‌", " ").casefold().strip()
    return re.sub(r"\s+", " ", text)


def _title_key(task: dict[str, Any]) -> str:
    return normalize_text(task.get("title"))


def _task_date(task: dict[str, Any]) -> str | None:
    value = task.get("date")
    if value:
        return str(value)[:10]
    for key in ("start_time", "end_time"):
        raw = task.get(key)
        if raw:
            raw = str(raw).strip()
            if len(raw) >= 10 and raw[4:5] == "-":
                return raw[:10]
    return None


def task_identity(task: dict[str, Any]) -> tuple[str, str]:
    return (_title_key(task), _task_date(task) or "")


def _next_task_id(tasks: list[dict[str, Any]]) -> str:
    used = {str(task.get("id", "")) for task in tasks}
    index = 1
    while f"task_{index:03d}" in used:
        index += 1
    return f"task_{index:03d}"


def _same_task_title(left: str, right: str) -> bool:
    """Conservative title match for model echoes and small Persian inflections."""
    a = normalize_text(left)
    b = normalize_text(right)
    if not a or not b:
        return False
    if a == b or a in b or b in a:
        return True
    stop = {"کردن", "انجام", "نوشتن", "روی", "برای", "کار", "یک"}
    a_words = {word for word in a.split() if len(word) > 2 and word not in stop}
    b_words = {word for word in b.split() if len(word) > 2 and word not in stop}
    return bool(a_words and b_words and (a_words <= b_words or b_words <= a_words))


def merge_tasks(
    previous_tasks: list[dict[str, Any]],
    incoming_tasks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge extraction into memory, preserving established facts and IDs."""
    merged = [deepcopy(task) for task in previous_tasks]
    known_dates = {day for task in merged if (day := _task_date(task))}
    default_date = next(iter(known_dates)) if len(known_dates) == 1 else None

    for raw in incoming_tasks:
        incoming = deepcopy(raw)
        if not incoming.get("date") and default_date:
            incoming["date"] = default_date

        incoming_id = str(incoming.get("id") or "")
        existing = next(
            (
                task for task in merged
                if incoming_id
                and str(task.get("id") or "") == incoming_id
                and _same_task_title(str(task.get("title", "")), str(incoming.get("title", "")))
            ),
            None,
        )
        if existing is None:
            incoming_date = _task_date(incoming)
            for task in merged:
                same_date = not incoming_date or not _task_date(task) or _task_date(task) == incoming_date
                if same_date and _same_task_title(str(task.get("title", "")), str(incoming.get("title", ""))):
                    existing = task
                    break

        if existing is not None:
            # Only fill facts that are absent. User-confirmed values are not
            # overwritten by a model echo of the old conversation.
            for field, value in incoming.items():
                if field in {"id", "title"}:
                    continue
                if existing.get(field) in (None, "") and value not in (None, ""):
                    existing[field] = value
            continue

        collision = bool(incoming_id) and any(
            str(task.get("id") or "") == incoming_id for task in merged
        )
        if not incoming_id or collision:
            incoming["id"] = _next_task_id(merged)
        merged.append(incoming)

    seen: set[str] = set()
    for task in merged:
        task_id = str(task.get("id") or "")
        if not task_id or task_id in seen:
            task["id"] = _next_task_id(merged)
            task_id = task["id"]
        seen.add(task_id)
    return merged


def is_add_request(user_message: str) -> bool:
    text = normalize_text(user_message)
    return any(phrase in text for phrase in (
        "اضافه کن", "اضافه اش کن", "به برنامه اضافه", "هم اضافه",
        "قرار بده", "در برنامه بگذار", "بذار تو برنامه", "بذار توی برنامه",
        "ثبت کن",
    ))


def _extract_json_object(text: str) -> dict[str, Any]:
    if not text:
        raise ValueError("مدل خروجی خالی برگرداند.")
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    if start < 0:
        raise ValueError("در پاسخ مدل JSON پیدا نشد.")
    data, _ = json.JSONDecoder().raw_decode(cleaned[start:])
    if not isinstance(data, dict):
        raise ValueError("ساختار خروجی مدل باید یک شیء JSON باشد.")
    return data


def _parse_extraction_response(response: Any) -> dict[str, Any]:
    message = response.choices[0].message
    for call in getattr(message, "tool_calls", None) or []:
        function = getattr(call, "function", None)
        if function and function.name == "extract_tasks":
            parsed = json.loads(function.arguments)
            if isinstance(parsed, dict):
                return parsed
    return _extract_json_object(getattr(message, "content", None) or "")


def _reference_date(user_message: str, reference_now: datetime | None) -> date:
    fallback = reference_now or get_tehran_now()
    return resolve_reference_date(user_message, fallback)


def _build_system_message(
    previous_tasks: list[dict[str, Any]],
    previous_schedule: list[dict[str, Any]],
    pending: dict[str, Any] | None,
    reference_date: date,
    reference_now: datetime | None,
) -> str:
    now = reference_now or get_tehran_now()
    if now.tzinfo is None:
        now = now.replace(tzinfo=TEHRAN_TZ)
    else:
        now = now.astimezone(TEHRAN_TZ)
    # Use the same explicit reference date as the deterministic normalizer.
    now = datetime.combine(reference_date, now.timetz())

    memory_context = f"""

اطلاعات ذخیره‌شده قبلی:
وظایف:
{json.dumps(previous_tasks, ensure_ascii=False, indent=2)}

برنامه قبلی:
{json.dumps(previous_schedule, ensure_ascii=False, indent=2)}

سؤال تکمیلیِ در انتظار پاسخ:
{json.dumps(pending, ensure_ascii=False, indent=2) if pending else "هیچ سؤال بازی وجود ندارد."}

قوانین مکالمه چندمرحله‌ای:
- اگر کاربر در حال پاسخ دادن به سؤال تکمیلی است، همان وظیفه را با همان id به‌روزرسانی کن.
- پاسخ کوتاه مانند «۹۰ دقیقه»، «یک ساعت و نیم»، «ساعت ۱۱» یا «شنبه» را وظیفه جدید تلقی نکن.
- اطلاعاتی را که قبلاً ثبت شده‌اند دوباره سؤال نکن.
- وظایف قبلی را در خروجی tasks تکرار نکن، مگر برای به‌روزرسانی همان وظیفه.
- وقتی کاربر اطلاعات یک وظیفه را تکمیل می‌کند، عنوان و شناسه قبلی آن را حفظ کن.
- سؤال‌های ضروری را کوتاه و فقط درباره اولین اطلاعات ناقص مطرح کن.

منطقه زمانی: Asia/Tehran
تاریخ فعلی ایران: {now.strftime('%Y-%m-%d')}
ساعت فعلی ایران: {now.strftime('%H:%M:%S')}
"""
    return SYSTEM_PROMPT + "\n\n" + memory_context


def _call_extraction_model(messages: list[dict[str, str]]) -> Any:
    global client
    if client is None:
        client = _make_client()
    if client is None:
        raise RuntimeError("کلید AVALAI_API_KEY در فایل .env تنظیم نشده است.")
    if not MODEL:
        raise RuntimeError("AVALAI_MODEL در فایل .env تنظیم نشده است.")

    try:
        return client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=[EXTRACT_TASKS_TOOL],
            tool_choice={"type": "function", "function": {"name": "extract_tasks"}},
            temperature=0,
        )
    except Exception as tool_error:
        try:
            fallback_messages = messages + [{
                "role": "user",
                "content": "خروجی را فقط به‌صورت JSON معتبر مطابق ساختار تعریف‌شده برگردان.",
            }]
            return client.chat.completions.create(
                model=MODEL,
                messages=fallback_messages,
                temperature=0,
            )
        except Exception as fallback_error:
            raise RuntimeError(
                f"درخواست استخراج ناموفق بود. خطای ابزار: {tool_error}; خطای JSON: {fallback_error}"
            ) from fallback_error


def _task_kind(title: str) -> str:
    name = normalize_text(title)
    if any(cue in name for cue in _EVENT_CUES):
        return "event"
    if any(cue in name for cue in _ORDINARY_CUES):
        return "ordinary"
    return "other"


def _parse_number_token(token: str) -> float | None:
    token = normalize_text(token)
    try:
        return float(token.replace(",", "."))
    except ValueError:
        return float(_NUMBER_WORDS[token]) if token in _NUMBER_WORDS else None


def _parse_duration_answer(message: str) -> int | None:
    """Parse common Persian duration answers (e.g. 90 minutes, 1.5 hours)."""
    text = normalize_text(message)

    # Parse a compound hour expression first, so "یک ساعت و ۳۰ دقیقه"
    # becomes 90 rather than being truncated to the trailing 30 minutes.
    hour_match = re.search(
        r"(?P<hour>\d+(?:\.\d+)?|یک|یه|دو|سه|چهار|پنج|شش|شیش|هفت|هشت|نه|ده)\s*ساعت"
        r"(?:\s*و\s*(?P<extra>نیم|\d+(?:\.\d+)?\s*دقیقه))?",
        text,
    )
    if hour_match:
        hours = _parse_number_token(hour_match.group("hour"))
        if hours is None:
            return None
        minutes = hours * 60
        extra = hour_match.group("extra")
        if extra == "نیم":
            minutes += 30
        elif extra:
            extra_number = re.search(r"\d+(?:\.\d+)?", extra)
            if extra_number:
                minutes += float(extra_number.group(0))
        return int(round(minutes)) if minutes > 0 else None

    if "نیم ساعت" in text or "نصف ساعت" in text:
        return 30

    minute_match = re.search(r"(\d+(?:\.\d+)?)\s*دقیقه", text)
    if minute_match:
        value = float(minute_match.group(1))
        return int(round(value)) if value > 0 else None

    return None


def _parse_clock_answer(message: str) -> str | None:
    """Parse a short time answer when the pending question asks for a time."""
    text = normalize_text(message)
    match = re.search(
        r"(?<!\d)(?:ساعت\s*)?(\d{1,2})(?::(\d{2}))?\s*(صبح|قبل از ظهر|ظهر|بعدازظهر|بعد از ظهر|عصر|شب)?(?!\d)",
        text,
    )
    if not match:
        word_hours = {"یازده": 11, "دوازده": 12, "ده": 10, "نه": 9, "هشت": 8, "هفت": 7, "شش": 6}
        word_match = re.search(r"(?:ساعت\s*)?(یازده|دوازده|ده|نه|هشت|هفت|شش)\s*(صبح|ظهر|بعدازظهر|عصر|شب)?", text)
        if not word_match:
            return None
        hour = word_hours[word_match.group(1)]
        minute = 0
        period = word_match.group(2) or ""
    else:
        hour = int(match.group(1))
        minute = int(match.group(2) or 0)
        period = match.group(3) or ""

    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    period = normalize_text(period)
    if period in {"بعدازظهر", "بعد از ظهر", "ظهر", "عصر", "شب"} and 1 <= hour < 12:
        hour += 12
    elif period in {"صبح", "قبل از ظهر"} and hour == 12:
        hour = 0
    return f"{hour:02d}:{minute:02d}:00"


def _parse_date_answer(message: str, reference: date) -> date | None:
    text = normalize_text(message)
    iso_match = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", text)
    if iso_match:
        try:
            return date.fromisoformat(iso_match.group(1))
        except ValueError:
            return None
    if "پس فردا" in text:
        return reference + timedelta(days=2)
    if "فردا" in text:
        return reference + timedelta(days=1)
    if "امروز" in text:
        return reference
    for name in sorted(_WEEKDAYS, key=len, reverse=True):
        if name in text:
            delta = (_WEEKDAYS[name] - reference.weekday()) % 7
            if delta == 0:
                delta = 7
            return reference + timedelta(days=delta)
    return None


def _apply_pending_answer(
    message: str,
    pending: dict[str, Any] | None,
    tasks: list[dict[str, Any]],
    reference: date,
) -> tuple[bool, list[dict[str, Any]], str | None]:
    """Apply a directly parseable clarification answer to its exact task ID."""
    if not pending:
        return False, tasks, None

    # Do not consume a new-task command as the answer to an older question.
    normalized_message = normalize_text(message)
    if any(phrase in normalized_message for phrase in (
        "اضافه کن", "به برنامه اضافه", "ثبت کن", "قرار بده",
        "بذار تو برنامه", "بذار توی برنامه",
    )):
        return False, tasks, None

    pending_title = normalize_text(pending.get("task_title"))
    mentioned_cues = [cue for cue in (*_ORDINARY_CUES, *_EVENT_CUES) if normalize_text(cue) in normalized_message]
    if any(normalize_text(cue) not in pending_title for cue in mentioned_cues):
        # A different named activity in the same message is more likely a new
        # task than an answer to the pending field. Let the extractor inspect it.
        return False, tasks, None

    task_id = str(pending.get("task_id") or "")
    field = pending.get("field")
    target = next((task for task in tasks if str(task.get("id")) == task_id), None)
    if target is None:
        return False, tasks, None

    value: Any = None
    if field == "duration_minutes":
        value = _parse_duration_answer(message)
    elif field == "date":
        parsed = _parse_date_answer(message, reference)
        value = parsed.isoformat() if parsed else None
        if parsed:
            clock = _parse_clock_answer(message)
            if clock:
                target["start_time"] = f"{parsed.isoformat()}T{clock}"
    elif field == "start_time":
        clock = _parse_clock_answer(message)
        task_day = _task_date(target)
        value = f"{task_day}T{clock}" if clock and task_day else None
    elif field == "event_datetime":
        parsed_day = _parse_date_answer(message, reference) or (
            date.fromisoformat(_task_date(target)) if _task_date(target) else None
        )
        clock = _parse_clock_answer(message)
        if parsed_day and clock:
            target["date"] = parsed_day.isoformat()
            value = f"{parsed_day.isoformat()}T{clock}"
    else:
        return False, tasks, None

    if value is None:
        return False, tasks, None

    target[field if field != "event_datetime" else "start_time"] = value
    if field in {"date", "event_datetime"}:
        target["date"] = value if field == "date" else target["date"]
    return True, tasks, f"اطلاعات «{target.get('title', 'وظیفه')}» ثبت شد."


def _field_missing(task: dict[str, Any], field: str) -> bool:
    if field == "duration_minutes":
        return task.get("duration_minutes") is None
    if field == "date":
        return _task_date(task) is None
    if field == "start_time":
        return task.get("start_time") is None
    if field == "event_datetime":
        return task.get("start_time") is None
    return False


def _make_pending(task: dict[str, Any], field: str) -> dict[str, Any]:
    title = str(task.get("title") or "این وظیفه")
    questions = {
        "date": f"چه روزی می‌خواهید «{title}» را انجام دهید؟",
        "duration_minutes": f"مدت زمان «{title}» چقدر است؟ (مثلاً ۹۰ دقیقه)",
        "start_time": f"ساعت شروع «{title}» چه زمانی است؟",
        "event_datetime": f"تاریخ و ساعت شروع «{title}» چه زمانی است؟",
    }
    return {
        "task_id": str(task.get("id") or ""),
        "task_title": title,
        "field": field,
        "question": questions[field],
    }


def _select_pending_clarification(
    tasks: list[dict[str, Any]],
    current: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Keep an unanswered question; otherwise ask only the first essential one."""
    if current:
        if current.get("field") == "task_list":
            if not tasks:
                return current
            current = None
        else:
            current_task = next(
                (task for task in tasks if str(task.get("id")) == str(current.get("task_id"))),
                None,
            )
            if current_task and _field_missing(current_task, str(current.get("field"))):
                return current

    for task in tasks:
        if task.get("status") == "done":
            continue
        kind = _task_kind(str(task.get("title") or ""))
        if not _task_date(task):
            return _make_pending(task, "date")
        if kind == "event":
            if not task.get("start_time"):
                return _make_pending(task, "start_time")
            # A fixed event with no duration can use the planner's clearly
            # marked provisional reservation; do not ask the same thing twice.
            continue
        if task.get("duration_minutes") is None:
            return _make_pending(task, "duration_minutes")
    return None


def _group_tasks_by_date(
    tasks: list[dict[str, Any]],
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    undated: list[dict[str, Any]] = []
    for task in tasks:
        day = _task_date(task)
        if day:
            task["date"] = day
            groups.setdefault(day, []).append(task)
        else:
            undated.append(task)
    return groups, undated


def build_schedule(
    tasks: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Build per-day schedules; keep undated tasks in memory."""
    groups, undated = _group_tasks_by_date(deepcopy(tasks))
    all_schedule: list[dict[str, Any]] = []
    all_unscheduled: list[dict[str, Any]] = []
    updated_tasks: list[dict[str, Any]] = []
    errors: list[str] = []

    for day, day_tasks in sorted(groups.items()):
        result = create_schedule(
            day_tasks,
            day_start=DEFAULT_DAY_START,
            day_end=DEFAULT_DAY_END,
        )
        updated_tasks.extend(result.get("tasks", day_tasks))
        all_schedule.extend(result.get("schedule", []))
        all_unscheduled.extend(result.get("unscheduled", []))
        if result.get("error"):
            errors.append(f"{day}: {result['error']}")

    updated_tasks.extend(undated)
    all_unscheduled.extend(
        {"task": task.get("title", "وظیفه بدون عنوان"), "reason": "تاریخ انجام این وظیفه مشخص نشده است."}
        for task in undated
    )
    all_schedule.sort(key=lambda item: item["start_time"])
    return all_schedule, all_unscheduled, updated_tasks, errors


def format_schedule_result(
    schedule: list[dict[str, Any]],
    unscheduled: list[dict[str, Any]],
    questions: list[str] | None = None,
    errors: list[str] | None = None,
    acknowledgement: str | None = None,
) -> str:
    lines = ["برنامه پیشنهادی شما:"]
    if acknowledgement:
        lines.append(acknowledgement)
    if schedule:
        for item in schedule:
            start = item["start_time"].split("T")[-1][:5]
            end = item["end_time"].split("T")[-1][:5]
            fixed = " (ثابت)" if item.get("is_fixed") else ""
            estimated = " (مدت تخمینی؛ نیازمند تأیید)" if item.get("duration_estimated") else ""
            lines.append(f"- {start} تا {end}: {item['title']}{fixed}{estimated}")
    else:
        lines.append("هنوز هیچ وظیفه‌ای با اطلاعات فعلی قابل زمان‌بندی نیست.")

    if unscheduled:
        lines.append("\nوظایف زمان‌بندی‌نشده:")
        for item in unscheduled:
            lines.append(f"- {item['task']}: {item['reason']}")
    if errors:
        lines.append("\nخطاهای برنامه‌ریزی:")
        lines.extend(f"- {error}" for error in errors)
    if questions:
        lines.append("\nبرای تکمیل برنامه:")
        lines.extend(f"- {question}" for question in questions)
    return "\n".join(lines)


def _commit_and_respond(
    memory: AgentMemory,
    tasks: list[dict[str, Any]],
    current_pending: dict[str, Any] | None,
    acknowledgement: str | None = None,
    fallback_questions: list[str] | None = None,
) -> str:
    schedule, unscheduled, normalized_tasks, errors = build_schedule(tasks)
    next_pending = _select_pending_clarification(normalized_tasks, current_pending)
    if next_pending is None and not normalized_tasks and fallback_questions:
        next_pending = {
            "task_id": None,
            "task_title": None,
            "field": "task_list",
            "question": str(fallback_questions[0]),
        }
    questions = [next_pending["question"]] if next_pending else []

    if hasattr(memory, "update_state"):
        memory.update_state(
            tasks=normalized_tasks,
            schedule=schedule,
            pending_clarification=next_pending,
        )
    else:
        memory.set_tasks(normalized_tasks)
        memory.set_schedule(schedule)

    answer = format_schedule_result(
        schedule,
        unscheduled,
        questions,
        errors,
        acknowledgement=acknowledgement,
    )
    memory.add_message("assistant", answer)
    return answer


def _is_greeting(message: str) -> bool:
    text = normalize_text(message)

    greetings = {
        "سلام",
        "سلام علیکم",
        "درود",
        "صبح بخیر",
        "عصر بخیر",
        "شب بخیر",
        "خوبی",
        "چطوری",
        "چه خبر",
        "خسته نباشی",
    }

    return text in greetings

def run_agent(
    user_message: str,
    memory: AgentMemory,
    reference_now: datetime | None = None,
) -> str:
    """Run one turn, answer pending clarification when possible, then schedule."""
    if not isinstance(user_message, str) or not user_message.strip():
        return "لطفاً پیام یا وظیفه‌ای را برای برنامه‌ریزی وارد کنید."

    message = user_message.strip()
    previous_tasks = memory.get_tasks()
    previous_schedule = memory.get_schedule()
    pending = memory.get_pending_clarification() if hasattr(memory, "get_pending_clarification") else None
    memory.add_message("user", message)
    # پاسخ مستقل به احوال‌پرسی؛ بدون تغییر برنامه قبلی
    
def _is_greeting(message: str) -> bool:
    text = normalize_text(message)
    text = re.sub(r"[؟?!.,،؛:]+", "", text).strip()

    greetings = {
        "سلام",
        "سلام علیکم",
        "درود",
        "صبح بخیر",
        "عصر بخیر",
        "شب بخیر",
        "خوبی",
        "چطوری",
        "چه خبر",
        "خسته نباشی",
        "سلام خوبی",
        "سلام چطوری",
        "سلام چه خبر",
        "سلام حالت چطوره",
    }

    return text in greetings


def run_agent(
    user_message: str,
    memory: AgentMemory,
    reference_now: datetime | None = None,
) -> str:
    """Run one turn, answer pending clarification when possible, then schedule."""
    if not isinstance(user_message, str) or not user_message.strip():
        return "لطفاً پیام یا وظیفه‌ای را برای برنامه‌ریزی وارد کنید."

    message = user_message.strip()
    previous_tasks = memory.get_tasks()
    previous_schedule = memory.get_schedule()
    pending = (
        memory.get_pending_clarification()
        if hasattr(memory, "get_pending_clarification")
        else None
    )

    memory.add_message("user", message)

    # پاسخ مستقل به احوال‌پرسی؛ بدون تغییر برنامه قبلی
    
def _is_greeting(message: str) -> bool:
    text = normalize_text(message)
    text = re.sub(r"[؟?!.,،؛:]+", "", text).strip()

    greetings = {
        "سلام", "سلام علیکم", "درود",
        "صبح بخیر", "عصر بخیر", "شب بخیر",
        "خوبی", "چطوری", "چه خبر", "خسته نباشی",
        "سلام خوبی", "سلام چطوری", "سلام چه خبر",
        "سلام حالت چطوره",
    }
    return text in greetings


def _is_planning_request(
    message: str,
    tasks: list[dict[str, Any]],
) -> bool:
    """تشخیص درخواست واقعی مدیریت وظایف، نه سؤال عمومی."""
    text = normalize_text(message)

    action_markers = (
        "اضافه کن", "ثبت کن", "برنامه ریزی کن",
        "برنامه ریزی", "برنامه بچین", "زمان بندی کن",
        "زمان بندی", "تغییر بده", "عوض کن",
        "جابجا کن", "جا به جا کن", "منتقل کن",
        "حذف کن", "لغو کن", "کنسل کن",
        "انجام شد", "تموم شد", "تمام شد",
        "بذار", "بگذار", "قرار بده",
        "تنظیم کن", "یادآوری کن",
    )

    if any(marker in text for marker in action_markers):
        return True

    time_or_date_markers = (
        "امروز", "فردا", "پس فردا", "شنبه", "یکشنبه",
        "دوشنبه", "سه شنبه", "چهارشنبه", "پنجشنبه", "جمعه",
        "ساعت", "دقیقه", "صبح", "ظهر", "عصر", "شب",
    )

    task_cues = (*_ORDINARY_CUES, *_EVENT_CUES)

    has_task = any(normalize_text(cue) in text for cue in task_cues)
    has_time = any(marker in text for marker in time_or_date_markers)

    if has_task and has_time:
        return True

    # اگر نام یک وظیفه قبلی همراه با زمان جدید آمده باشد،
    # آن را درخواست ویرایش تلقی کن.
    if has_time:
        for task in tasks:
            title = normalize_text(task.get("title"))
            if title and title in text:
                return True

    return False


def _conversation_response(
    message: str,
    memory: AgentMemory,
    tasks: list[dict[str, Any]],
    schedule: list[dict[str, Any]],
    pending: dict[str, Any] | None,
) -> str:
    """پاسخ به سؤال‌ها و گفت‌وگوی عمومی بدون اجرای استخراج وظایف."""
    global client

    if client is None:
        client = _make_client()

    if client is None or not MODEL:
        return (
            "من دستیار برنامه‌ریزی شخصی تو هستم. "
            "می‌تونم وظایفت رو ثبت کنم، زمان‌بندی کنم و برنامه‌ات رو مدیریت کنم."
        )

    system_message = f"""
تو یک دستیار هوشمند برنامه‌ریزی شخصی هستی.
با کاربر به زبان فارسی طبیعی، صمیمی، دقیق و مختصر صحبت کن.

قوانین مهم:
- اگر کاربر پرسید تو چی هستی، خودت را معرفی کن.
- اگر کاربر انتقاد کرد، ابتدا حرفش را بفهم و محترمانه پاسخ بده.
- اگر کاربر پرسید چرا برنامه ثابت است، مشکل را توضیح بده و برای اصلاح آن سؤال مناسب بپرس.
- اگر کاربر تشکر کرد، کوتاه پاسخ بده.
- برای پیام‌های عمومی، برنامه قبلی را دوباره چاپ نکن.
- هیچ وظیفه، زمان یا اطلاعاتی را جعل نکن.
- اگر کاربر درخواست تغییر برنامه نکرده، برنامه را تغییر نده.
- اگر درباره برنامه فعلی سؤال شد، فقط از اطلاعات ذخیره‌شده زیر استفاده کن.
- اگر اطلاعات کافی نداری، صادقانه سؤال بپرس.
- خروجی فقط متن طبیعی فارسی باشد، نه JSON.

وظایف فعلی:
{json.dumps(tasks, ensure_ascii=False, indent=2)}

برنامه فعلی:
{json.dumps(schedule, ensure_ascii=False, indent=2)}

سؤال تکمیلی در انتظار پاسخ:
{json.dumps(pending, ensure_ascii=False, indent=2) if pending else "وجود ندارد"}
"""

    try:
        history = memory.get_messages()
        history = history[-12:] if history else []

        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_message},
                *history,
            ],
            temperature=0.4,
        )

        reply = response.choices[0].message.content

        if not reply or not reply.strip():
            return "متوجه شدم. می‌تونی کمی بیشتر توضیح بدی؟"

        return reply.strip()

    except Exception:
        return (
            "متوجه منظورت شدم، اما در پاسخ‌گویی مشکلی پیش اومد. "
            "می‌تونی یک بار دیگه پیامت رو بفرستی؟"
        )


def _try_apply_direct_edit(
    message: str,
    tasks: list[dict[str, Any]],
) -> tuple[bool, list[dict[str, Any]], str | None]:
    """اعمال تغییرات ساده و صریح روی وظیفه موجود."""
    text = normalize_text(message)

    edit_markers = (
        "تغییر بده",
        "عوض کن",
        "جابجا کن",
        "جا به جا کن",
        "منتقل کن",
        "بذار",
        "بگذار",
        "تنظیم کن",
        "قرار بده",
    )

    add_markers = (
        "اضافه کن",
        "اضافه کنم",
        "اضافه کردن",
        "به برنامه اضافه",
        "وارد برنامه کن",
    )

    preserve_markers = (
        "جابه‌جا نکن",
        "جابه جا نکن",
        "جابجا نکن",
        "تغییر نده",
        "دست نزن",
        "جابه‌جا نشود",
        "جابه جا نشود",
        "ثابت بماند",
        "ثابت بمونه",
    )

    has_edit_intent = any(marker in text for marker in edit_markers)
    has_add_intent = any(marker in text for marker in add_markers)
    has_preserve_intent = any(marker in text for marker in preserve_markers)

    # درخواست افزودن وظیفه یا حفظ رویداد ثابت،
    # نباید به‌عنوان ویرایش مستقیم وظیفه قبلی تفسیر شود.
    if has_add_intent or has_preserve_intent:
        return False, tasks, None

    # تغییر مستقیم فقط با دستور صریح ویرایش انجام شود.
    if not has_edit_intent:
        return False, tasks, None

    # پیام‌هایی مانند «ورزش را ساعت ۸ کن» نیز ویرایش محسوب شوند.
    has_clock = _parse_clock_answer(message) is not None
    if not has_edit_intent and not has_clock:
        return False, tasks, None

    ignored_words = {
        "کردن", "انجام", "برای", "روی", "یک",
        "زمان", "ساعت", "برنامه", "را", "رو",
        "به", "صبح", "عصر", "ظهر",
    }

    message_words = {
        word for word in text.split()
        if len(word) > 1 and word not in ignored_words
    }

    candidates = []

    for task in tasks:
        title_words = {
            word for word in normalize_text(task.get("title")).split()
            if len(word) > 1 and word not in ignored_words
        }

        overlap = title_words & message_words

        if not overlap:
            continue

        score = len(overlap) / max(len(title_words), 1)
        candidates.append((score, task))

    if not candidates:
        return False, tasks, None

    candidates.sort(key=lambda item: item[0], reverse=True)

    # اگر چند وظیفه به یک اندازه با پیام تطبیق داشتند،
    # حدس نزن و اجازه بده مسیر مدل بررسی کند.
    if len(candidates) > 1 and candidates[0][0] == candidates[1][0]:
        return False, tasks, None

    target = candidates[0][1]
    changed = False
    acknowledgement = None

    clock = _parse_clock_answer(message)

    if clock:
        task_day = _task_date(target)

        if task_day:
            target["start_time"] = f"{task_day}T{clock}"
            target["date"] = task_day
            changed = True
            acknowledgement = (
                f"زمان شروع «{target.get('title')}» "
                f"به {clock[:5]} تغییر کرد."
            )

    # تغییر مدت زمان
    duration = _parse_duration_answer(message)

    if duration and any(word in text for word in (
        "مدت", "زمان انجام", "طول میکشه", "طول می کشه",
    )):
        target["duration_minutes"] = duration
        changed = True
        acknowledgement = (
            f"مدت زمان «{target.get('title')}» "
            f"به {duration} دقیقه تغییر کرد."
        )

    if changed:
        return True, tasks, acknowledgement

    return False, tasks, None


def run_agent(
    user_message: str,
    memory: AgentMemory,
    reference_now: datetime | None = None,
) -> str:
    """مدیریت مکالمه، پاسخ به سؤال‌ها و برنامه‌ریزی وظایف."""

    if not isinstance(user_message, str) or not user_message.strip():
        return "لطفاً پیام یا وظیفه‌ای را برای برنامه‌ریزی وارد کنید."

    message = user_message.strip()

    previous_tasks = deepcopy(memory.get_tasks())
    previous_schedule = deepcopy(memory.get_schedule())

    pending = (
        memory.get_pending_clarification()
        if hasattr(memory, "get_pending_clarification")
        else None
    )

    memory.add_message("user", message)

    # ۱. احوال‌پرسی
    if _is_greeting(message):
        if pending and pending.get("question"):
            reply = (
                "سلام! خوش اومدی 🌱\n"
                "برای ادامه برنامه‌ریزی، این سؤال هنوز باقی مونده:\n"
                f"{pending['question']}"
            )
        else:
            reply = (
                "سلام! خوش اومدی 🌱\n"
                "من دستیار برنامه‌ریزی شخصی تو هستم. "
                "می‌تونم کارهات رو ثبت و زمان‌بندی کنم."
            )

        memory.add_message("assistant", reply)
        return reply

    reference = _reference_date(message, reference_now)

    # ۲. پاسخ به سؤال تکمیلی قبلی
    answered, updated_tasks, acknowledgement = _apply_pending_answer(
        message,
        pending,
        deepcopy(previous_tasks),
        reference,
    )

    if answered:
        return _commit_and_respond(
            memory,
            updated_tasks,
            None,
            acknowledgement=acknowledgement,
        )

    # ۳. ویرایش مستقیم و قابل تشخیص وظایف موجود
    edited, edited_tasks, edit_reply = _try_apply_direct_edit(
        message,
        deepcopy(previous_tasks),
    )

    if edited:
        return _commit_and_respond(
            memory,
            edited_tasks,
            pending,
            acknowledgement=edit_reply,
        )

    # ۴. اگر پیام درخواست برنامه‌ریزی نیست، گفت‌وگوی طبیعی انجام بده.
    if not _is_planning_request(message, previous_tasks):
        reply = _conversation_response(
            message,
            memory,
            previous_tasks,
            previous_schedule,
            pending,
        )

        memory.add_message("assistant", reply)
        return reply

    # ۵. درخواست واقعی برنامه‌ریزی: استفاده از مدل استخراج وظایف
    system_message = _build_system_message(
        previous_tasks,
        previous_schedule,
        pending,
        reference,
        reference_now,
    )

    messages = [{"role": "system", "content": system_message}]
    messages.extend(memory.get_messages())

    try:
        response = _call_extraction_model(messages)
        extraction = _parse_extraction_response(response)

        normalized = normalize_extraction(
            extraction,
            message,
            reference,
        )

        incoming_tasks = normalized["tasks"]

        all_tasks = (
            merge_tasks(previous_tasks, incoming_tasks)
            if incoming_tasks
            else deepcopy(previous_tasks)
        )

        answer_note = None

        if pending and not incoming_tasks:
            answer_note = (
                "پاسخ شما را به اطلاعات قبلی مرتبط نکردم؛ "
                "لطفاً به سؤال زیر پاسخ دهید."
            )

        model_questions = normalized.get("questions", [])

        if not isinstance(model_questions, list):
            model_questions = []

        model_questions = [
            str(question).strip()
            for question in model_questions
            if str(question).strip()
        ]

        return _commit_and_respond(
            memory,
            all_tasks,
            pending,
            acknowledgement=answer_note,
            fallback_questions=model_questions,
        )

    except Exception as error:
        error_message = f"در اجرای دستیار خطا رخ داد: {error}"
        memory.add_message("assistant", error_message)
        return error_message


def execute_tool(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if tool_name == "check_conflicts":
        return check_conflicts(**arguments)
    if tool_name == "create_schedule":
        return create_schedule(**arguments)
    if tool_name == "reschedule_tasks":
        return reschedule_tasks(**arguments)
    raise ValueError(f"ابزار ناشناخته است: {tool_name}")

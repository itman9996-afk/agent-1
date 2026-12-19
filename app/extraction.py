"""Deterministic post-processing for LLM task extraction.

The language model extracts candidate tasks. This module enforces invariants
that must not depend on sampling or model interpretation: reference dates,
weekday arithmetic, explicit time evidence, deadlines, priorities, fixed events,
and clarification questions.
"""
from __future__ import annotations

import re
import unicodedata
from copy import deepcopy
from datetime import date, datetime, timedelta
from typing import Any

_DIGIT_TRANSLATION = str.maketrans(
    "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩",
    "01234567890123456789",
)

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
    "ورزش", "گزارش", "مطالعه", "ایمیل", "نوشتن", "تمرین",
    "خرید", "طراحی", "برنامه نویسی", "برنامه‌نویسی", "پروژه",
)
_EVENT_CUES = (
    "جلسه", "قرار", "کلاس", "مصاحبه", "پرواز", "ویزیت", "ملاقات",
)
_HIGH_CUES = (
    "اولویت اول", "اولویت اصلی", "اولویت بالاتر", "فوری",
    "ضروری", "خیلی مهم", "بسیار مهم", "حتما اول", "حتماً اول",
)
_LOW_CUES = (
    "اگر وقت شد", "در صورت فرصت", "اختیاری", "اگر فرصت شد",
    "در صورت باقی ماندن زمان",
)
_FIXED_CUES = (
    "غیرقابل جابه جایی", "قابل جابه جایی نیست", "قابل جابه‌جایی نیست",
    "جابه جا نکن", "جابه‌جا نکن", "جابه جا نشود", "جابه‌جا نشود",
    "تغییر نده", "ثابت", "نباید جابه جا شود", "نباید جابه‌جا شود",
)
_DEADLINE_CUES = (
    "مهلت", "موعد تحویل", "سررسید", "ددلاین", "deadline",
)


def normalize_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = text.translate(_DIGIT_TRANSLATION)
    text = text.replace("ي", "ی").replace("ك", "ک")
    text = text.replace("‌", " ")
    text = re.sub(r"\s+", " ", text).strip().casefold()
    return text


def _strip_reference_header(message: str) -> str:
    """Remove test/agent metadata so 'today' in the header is not task intent."""
    text = normalize_text(message)
    patterns = (
        r"تاریخ مرجع(?: امروز)?\s*[:：]?\s*\d{4}-\d{2}-\d{2}\s*(?:است)?[.،؛!؟ ]*",
        r"امروز\s*[:：]?\s*\d{4}-\d{2}-\d{2}\s*(?:است)?[.،؛!؟ ]*",
    )
    for pattern in patterns:
        text = re.sub(pattern, " ", text, count=1)
    return re.sub(r"\s+", " ", text).strip()


def resolve_reference_date(message: str, fallback: str | date | datetime) -> date:
    """Use an explicitly supplied reference date when present; otherwise fallback."""
    text = normalize_text(message)
    match = re.search(
        r"(?:تاریخ مرجع(?: امروز)?|امروز)\s*[:：]?\s*(\d{4}-\d{2}-\d{2})",
        text,
    )
    if match:
        return date.fromisoformat(match.group(1))
    if isinstance(fallback, datetime):
        return fallback.date()
    if isinstance(fallback, date):
        return fallback
    return date.fromisoformat(str(fallback)[:10])


def _weekday_date(text: str, reference: date) -> date | None:
    # Match the longest names first so e.g. 'یکشنبه' is not read as 'شنبه'.
    for name in sorted(_WEEKDAYS, key=len, reverse=True):
        if name in text:
            delta = (_WEEKDAYS[name] - reference.weekday()) % 7
            if delta == 0:
                delta = 7
            return reference + timedelta(days=delta)
    return None


def _relative_date(text: str, reference: date) -> date | None:
    if "پس فردا" in text:
        return reference + timedelta(days=2)
    if "فردا" in text:
        return reference + timedelta(days=1)
    if "امروز" in text:
        return reference
    return None


def _deadline_intent(text: str) -> bool:
    if any(cue in text for cue in _DEADLINE_CUES):
        return True
    # 'تا فردا/تا جمعه/تا 20 دسامبر' is a deadline; merely saying
    # 'فردا باید گزارش بنویسم' is a planned day, not a deadline.
    return bool(re.search(
        r"\bتا\s*(?:امروز|فردا|پس فردا|شنبه|یکشنبه|دوشنبه|سه شنبه|چهارشنبه|پنجشنبه|جمعه|\d{1,2})",
        text,
    ))


def _has_explicit_date_intent(text: str) -> bool:
    return bool(
        _relative_date(text, date(2000, 1, 1)) is not None
        or any(name in text for name in _WEEKDAYS)
        or "هفته بعد" in text
        or re.search(r"\b\d{4}-\d{2}-\d{2}\b", text)
    )


def _parse_clock_match(text: str) -> tuple[str | None, str | None]:
    """Extract explicit clock time(s), requiring the word 'ساعت' or HH:MM."""
    match = re.search(
        r"ساعت\s*(\d{1,2})(?::(\d{2}))?(?:\s*(?:تا|الی|[-–])\s*(\d{1,2})(?::(\d{2}))?)?",
        text,
    )
    if match:
        start_hour = int(match.group(1))
        start_minute = int(match.group(2) or 0)
        end_hour = int(match.group(3)) if match.group(3) else None
        end_minute = int(match.group(4) or 0) if match.group(3) else None
    else:
        colon_times = re.findall(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)", text)
        if not colon_times:
            return None, None
        start_hour, start_minute = map(int, colon_times[0])
        if len(colon_times) > 1:
            end_hour, end_minute = map(int, colon_times[1])
        else:
            end_hour = end_minute = None

    if not (0 <= start_hour <= 23 and 0 <= start_minute <= 59):
        return None, None
    if end_hour is not None and not (0 <= end_hour <= 23 and 0 <= end_minute <= 59):
        end_hour = end_minute = None

    # Convert common 12-hour Persian expressions to 24-hour time.
    tail = text[match.end():] if match else ""
    if start_hour < 12 and ("بعدازظهر" in tail or "عصر" in tail or "شب" in tail):
        start_hour += 12
    if end_hour is not None and end_hour < 12 and ("بعدازظهر" in tail or "عصر" in tail or "شب" in tail):
        end_hour += 12

    start = f"{start_hour:02d}:{start_minute:02d}:00"
    end = f"{end_hour:02d}:{end_minute:02d}:00" if end_hour is not None else None
    return start, end


def _task_kind(title: str) -> str:
    name = normalize_text(title)
    # Prefer event classification if a title contains both an event and a
    # project/report word (e.g. "جلسه بررسی پروژه").
    if any(cue in name for cue in _EVENT_CUES):
        return "event"
    if any(cue in name for cue in _ORDINARY_CUES):
        return "ordinary"
    return "other"


def _task_mentioned_near_cue(title: str, message: str, cues: tuple[str, ...]) -> bool:
    """Associate priority cues with the task mentioned in the same clause.

    This is deliberately stricter than a large character window: a cue for one
    task must not leak to a neighboring task in a multi-task sentence.
    """
    title_words = [
        word for word in normalize_text(title).split()
        if len(word) >= 3 and word not in {"برای", "باید", "کردن", "انجام"}
    ]
    if not title_words:
        return False

    # Contrastive and punctuation boundaries separate task-specific clauses.
    clauses = re.split(r"[,،;؛.!؟]|\bاما\b|\bولی\b|\بلکه\b", message)
    normalized_cues = tuple(normalize_text(cue) for cue in cues)
    for clause in clauses:
        if any(cue in clause for cue in normalized_cues):
            if any(word in clause for word in title_words):
                return True
    return False


def _subject_matches_task(subject: str, title: str) -> bool:
    """Check whether an explicit grammatical subject names this task."""
    subject = normalize_text(subject)
    title_words = [
        word for word in normalize_text(title).split()
        if len(word) >= 2 and word not in {"برای", "باید", "کردن", "انجام", "این", "آن"}
    ]
    return bool(title_words and any(word in subject for word in title_words))


def task_has_fixed_evidence(title: str, message: str) -> bool:
    """Return True only when the fixed/non-movable wording refers to this task.

    Examples:
      - "جلسه را جابه‌جا نکن" fixes the meeting, not another task mentioned
        earlier in the sentence (such as exercise).
      - "این جلسه قابل جابه‌جایی نیست" fixes the meeting.
      - "ورزش را تغییر نده" fixes exercise explicitly.
    """
    text = normalize_text(message)

    # First handle constructions with an explicit grammatical object/subject.
    # When one is found, do not fall back to a broad window: that would leak a
    # meeting's fixed instruction onto a neighboring flexible task.
    subject_patterns = (
        r"(?P<subject>[^،؛.!؟]{1,60}?)\s+(?:را|رو)\s*(?:جابه\s+جا\s+نکن|جابه\s+جا\s+نشود|تغییر\s+نده|عوض\s+نکن)",
        r"(?P<subject>[^،؛.!؟]{1,60}?)\s+(?:قابل\s+جابه\s+جایی\s+نیست|غیرقابل\s+جابه\s+جایی(?:\s+(?:است|نیست))?|نباید\s+جابه\s+جا\s+شود)",
        r"(?P<subject>[^،؛.!؟]{1,60}?)\s+ثابت\s+(?:است|باشد|بماند|بمونه|دارم|داریم)",
    )
    subjects = []
    for pattern in subject_patterns:
        subjects.extend(match.group("subject").strip() for match in re.finditer(pattern, text))
    if subjects:
        return any(_subject_matches_task(subject, title) for subject in subjects)

    # Fallback for concise forms such as "جلسه ثابت" or "ورزش - ثابت".
    clauses = re.split(r"[,،;؛.!؟]|\bاما\b|\bولی\b|\بلکه\b", text)
    fixed_terms = tuple(normalize_text(cue) for cue in _FIXED_CUES)
    for clause in clauses:
        if any(term in clause for term in fixed_terms):
            if _subject_matches_task(clause, title):
                return True
    return False


def _question_once(questions: list[str], question: str) -> None:
    if question not in questions:
        questions.append(question)


def normalize_extraction(
    extraction: dict[str, Any],
    user_message: str,
    reference_date: str | date | datetime,
) -> dict[str, Any]:
    """Normalize model JSON and enforce deterministic task/date/clarification rules."""
    if not isinstance(extraction, dict):
        raise ValueError("خروجی استخراج باید یک شیء JSON باشد.")

    raw_tasks = extraction.get("tasks", [])
    if not isinstance(raw_tasks, list):
        raise ValueError("فیلد tasks باید آرایه باشد.")

    reference = resolve_reference_date(user_message, reference_date)
    message = _strip_reference_header(user_message)
    deadline_intent = _deadline_intent(message)
    exact_start_clock, exact_end_clock = _parse_clock_match(message)

    target_day = _relative_date(message, reference)
    weekday_day = _weekday_date(message, reference)
    vague_next_week = "هفته بعد" in message and weekday_day is None

    # A relative date that appears only as a delivery deadline is not a work date.
    deadline_only_relative = deadline_intent and bool(
        re.search(r"\bتا\s*(?:فردا|پس فردا|امروز)", message)
    ) and not re.search(r"(?:فردا|پس فردا|امروز)\s+(?:باید|می خواهم|میخوام)", message)

    if weekday_day is not None:
        target_day = weekday_day
    elif vague_next_week:
        target_day = None
    elif deadline_only_relative:
        target_day = None

    questions = extraction.get("questions", [])
    if not isinstance(questions, list):
        questions = []
    questions = [str(q).strip() for q in questions if str(q).strip()]

    tasks: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_tasks, start=1):
        if not isinstance(raw, dict):
            continue
        task = deepcopy(raw)
        title = str(task.get("title") or "").strip()
        if not title:
            continue
        task["title"] = title
        task["id"] = str(task.get("id") or f"task_{index:03d}")
        if task.get("priority") not in {"low", "medium", "high"}:
            task["priority"] = "medium"
        if task.get("status") not in {"todo", "in_progress", "done"}:
            task["status"] = "todo"

        # Convert invalid/empty values to null.
        for field in ("date", "deadline", "start_time", "end_time"):
            if task.get(field) == "":
                task[field] = None

        kind = _task_kind(title)

        # Correct date fields from explicit user date intent, not the model's guess.
        if target_day is not None:
            task["date"] = target_day.isoformat()
        elif vague_next_week:
            task["date"] = None
        elif not _has_explicit_date_intent(message):
            # Do not silently schedule an undated task for the current day.
            task["date"] = None

        # A weekday request with a clock must use the computed weekday date.
        if (weekday_day or target_day) and exact_start_clock:
            if kind == "event" or len(raw_tasks) == 1:
                task["start_time"] = f"{target_day.isoformat()}T{exact_start_clock}"
                if exact_end_clock:
                    task["end_time"] = f"{target_day.isoformat()}T{exact_end_clock}"
                elif not re.search(r"\bتا\s*\d{1,2}", message):
                    task["end_time"] = None

        # Do not accept invented clock times when the user gave no exact time.
        if exact_start_clock is None:
            task["start_time"] = None
            task["end_time"] = None
        elif kind == "event" and task.get("start_time"):
            # Keep the explicit model time if it parsed from prose but was not in
            # the simple clock pattern; enforce the computed date where available.
            if target_day is not None:
                try:
                    model_time = str(task["start_time"])[-8:]
                    datetime.strptime(model_time, "%H:%M:%S")
                    task["start_time"] = f"{target_day.isoformat()}T{model_time}"
                except ValueError:
                    task["start_time"] = f"{target_day.isoformat()}T{exact_start_clock}"

        # Deadline and date are separate concepts. Only explicit deadline wording
        # permits a non-null deadline.
        if not deadline_intent:
            task["deadline"] = None

        # Priority defaults to medium unless the user's wording supports high.
        if task.get("priority") == "high" and not _task_mentioned_near_cue(title, message, _HIGH_CUES):
            task["priority"] = "medium"

        # Preserve model's explicit low classification; also apply explicit low cues.
        if any(cue in message for cue in _LOW_CUES):
            clause = re.split(r"اگر وقت شد|در صورت فرصت|اختیاری|اگر فرصت شد", message, maxsplit=1)[-1]
            if any(word in clause for word in normalize_text(title).split() if len(word) > 2):
                task["priority"] = "low"

        explicitly_fixed = task_has_fixed_evidence(title, message)
        if kind == "ordinary":
            # Ordinary work (exercise, writing, email, study) is flexible unless
            # the user explicitly fixes this exact task.
            task["is_fixed"] = bool(explicitly_fixed)
        elif kind == "event":
            # A timed appointment is fixed; otherwise require task-specific evidence.
            task["is_fixed"] = bool(task.get("start_time") or explicitly_fixed)
        else:
            task["is_fixed"] = bool(explicitly_fixed)

        # Clarification is generated deterministically for missing essentials.
        if kind == "ordinary":
            if task.get("duration_minutes") is None:
                _question_once(questions, f"مدت زمان «{title}» چقدر است؟")
            if task.get("start_time") is None:
                _question_once(questions, f"چه ساعتی می‌خواهید «{title}» را انجام دهید؟")
        elif kind == "event":
            if task.get("start_time") is None:
                _question_once(questions, f"تاریخ دقیق و ساعت شروع «{title}» چه زمانی است؟")

        tasks.append(task)

    return {
        "tasks": tasks,
        "questions": questions,
        "needs_clarification": bool(extraction.get("needs_clarification")) or bool(questions),
    }

import json
import os
from pathlib import Path
from datetime import datetime
import tempfile

from dotenv import load_dotenv
from openai import OpenAI

from app.tools import check_conflicts, create_schedule
from app.memory import AgentMemory
from app.agent import run_agent
from app.models import TaskExtractionResult
from app.prompts import SYSTEM_PROMPT
from app.extraction import normalize_extraction


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

TEST_CASES_FILE = BASE_DIR / "test_cases.json"
REPORT_FILE = BASE_DIR / "test_report.json"

# Fixed reference date makes relative-date tests reproducible.
REFERENCE_DATE = "2026-12-17"
DEBUG_LLM_TESTS = {"T02", "T03", "T05", "T06", "T08", "T09"}


# ==================================================
# 2. LLM CONNECTION
# ==================================================

load_dotenv()

API_KEY = os.getenv("AVALAI_API_KEY")
BASE_URL = os.getenv("AVALAI_BASE_URL")
MODEL = os.getenv("AVALAI_MODEL")

client = None
if API_KEY and BASE_URL:
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)


# ==================================================
# 3. GENERAL HELPERS
# ==================================================

def print_json(data):
    print(json.dumps(data, ensure_ascii=False, indent=4))


def find_task(tasks, keyword):
    return next(
        (task for task in tasks if keyword in task.get("title", "")),
        None
    )


def make_result(passed, details=None, **extra):
    result = {"passed": bool(passed), "details": details or {}}
    result.update(extra)
    return result


def has_no_schedule_conflicts(schedule):
    ordered = sorted(schedule, key=lambda item: item["start_time"])
    for index in range(len(ordered) - 1):
        if ordered[index]["end_time"] > ordered[index + 1]["start_time"]:
            return False
    return True


def normalize_time(value):
    if not value:
        return None
    return value[-8:-3] if len(value) >= 16 else value


# ==================================================
# 4. LLM TESTS: T01-T09
# ==================================================

def run_llm_test(test):
    if not API_KEY or not MODEL or client is None:
        raise ValueError(
            "AVALAI_API_KEY، AVALAI_BASE_URL یا AVALAI_MODEL در فایل .env تنظیم نشده است."
        )

    reference_day = datetime.strptime(REFERENCE_DATE, "%Y-%m-%d").date()
    reference_context = f"""
تاریخ مرجع قطعی این آزمون: {REFERENCE_DATE}
روز هفته تاریخ مرجع: {reference_day.strftime('%A')}
منطقه زمانی: Asia/Tehran
تمام عبارات امروز، فردا، پس‌فردا و روزهای هفته را نسبت به همین تاریخ تفسیر کن.
این تاریخ آزمون است و نباید با تاریخ فعلی سیستم جایگزین شود.
""".strip()

    user_message = f"""
{reference_context}

ورودی کاربر:
{test["input"]}

قوانین مخصوص این آزمون:
- تاریخ‌های نسبی را فقط با توجه به تاریخ مرجع تفسیر کن.
- اطلاعات نامشخص را null قرار بده.
- ساعت شروع را حدس نزن.
- رویداد غیرقابل جابه‌جایی باید is_fixed=true داشته باشد.
- اگر اطلاعات ضروری مبهم است، سؤال مناسب را در questions قرار بده.
- questions باید آرایه‌ای از رشته‌ها باشد.
- اولویت فقط یکی از low، medium یا high باشد.
- خروجی فقط JSON معتبر باشد.
- اگر مدت زمان مشخص نشده، duration_minutes برابر null باشد.
- زمان شروع جلسه را در deadline قرار نده.
"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT + "\n\n" + reference_context + "\n\n" + """
قوانین خروجی:
- خروجی باید با مدل TaskExtractionResult سازگار باشد.
- هر وظیفه باید id رشته‌ای و title داشته باشد.
- needs_clarification حتماً true یا false باشد.
- questions آرایه‌ای از رشته‌ها باشد.
- اطلاعات نامشخص null باشد.
- زمان‌ها در قالب ISO 8601 باشند.
- فقط JSON معتبر برگردان.
"""
            },
            {"role": "user", "content": user_message}
        ],
        response_format={"type": "json_object"},
        temperature=0,
    )

    raw_result = response.choices[0].message.content
    if not raw_result:
        raise ValueError("مدل خروجی خالی برگرداند.")

    raw_data = json.loads(raw_result)

    if test["id"] in DEBUG_LLM_TESTS:
        print(f"\n{'=' * 15} {test['id']} RAW MODEL OUTPUT {'=' * 15}")
        print(raw_result)
        print("=" * 65)

    # Important: the unit tests and the live agent now share one deterministic
    # post-processing layer. The raw LLM result is kept separately for audit.
    data = normalize_extraction(
        raw_data,
        test["input"],
        REFERENCE_DATE,
    )

    validated = TaskExtractionResult.model_validate(data)
    tasks = [task.model_dump(mode="json") for task in validated.tasks]
    questions = validated.questions

    if test["id"] in DEBUG_LLM_TESTS:
        print(f"\n--- {test['id']} NORMALIZED TASKS ---")
        print_json(tasks)
        print("\n--- QUESTIONS ---")
        print_json(questions)

    test_id = test["id"]
    checks = {}

    if test_id == "T01":
        report = find_task(tasks, "گزارش")
        exercise = find_task(tasks, "ورزش")
        checks = {
            "exactly_two_tasks": len(tasks) == 2,
            "report_extracted": report is not None,
            "exercise_extracted": exercise is not None,
            "report_duration_is_90": report is not None and report["duration_minutes"] == 90,
            "exercise_duration_is_60": exercise is not None and exercise["duration_minutes"] == 60
        }

    elif test_id == "T02":
        meeting = find_task(tasks, "جلسه")
        checks = {
            "meeting_extracted": meeting is not None,
            "date_and_time_are_correct": (
                meeting is not None
                and meeting["start_time"] is not None
                and meeting["start_time"].startswith("2026-12-18T10:")
            ),
            "meeting_is_fixed": meeting is not None and meeting["is_fixed"] is True,
            "meeting_deadline_not_misused": meeting is not None and meeting["deadline"] is None,
            "unspecified_priority_defaults_to_medium": (
                meeting is not None and meeting["priority"] == "medium"
            )
        }

    elif test_id == "T03":
        meeting = find_task(tasks, "جلسه")
        checks = {
            "meeting_extracted": meeting is not None,
            "meeting_is_fixed": meeting is not None and meeting["is_fixed"] is True,
            "date_resolved_or_question_asked": (
                meeting is not None
                and (
                    (
                        meeting["start_time"] is None
                        and len(questions) > 0
                    )
                    or (
                        meeting["start_time"] is not None
                        and meeting["start_time"].startswith("2026-12-19T12:")
                    )
                )
            )
        }

    elif test_id == "T04":
        report = find_task(tasks, "گزارش")
        checks = {
            "report_extracted": report is not None,
            "deadline_is_december_20": (
                report is not None
                and report["deadline"] is not None
                and report["deadline"].startswith("2026-12-20")
            ),
            "start_time_not_invented": report is not None and report["start_time"] is None
        }

    elif test_id == "T05":
        project = find_task(tasks, "پروژه")
        emails = find_task(tasks, "ایمیل")
        exercise = find_task(tasks, "ورزش")
        checks = {
            "project_extracted": project is not None,
            "emails_extracted": emails is not None,
            "exercise_extracted": exercise is not None,
            "project_priority_high": project is not None and project["priority"] == "high",
            "emails_priority_medium": emails is not None and emails["priority"] == "medium",
            "exercise_priority_low": exercise is not None and exercise["priority"] == "low"
        }

    elif test_id == "T06":
        report = find_task(tasks, "گزارش")
        checks = {
            "report_extracted": report is not None,
            "duration_left_unknown": report is not None and report["duration_minutes"] is None,
            "question_asked": len(questions) > 0,
            "ordinary_task_not_fixed": report is not None and report["is_fixed"] is False
        }

    elif test_id == "T07":
        meeting = find_task(tasks, "جلسه")
        checks = {
            "meeting_extracted": meeting is not None,
            "start_time_left_unknown": meeting is not None and meeting["start_time"] is None,
            "question_asked": len(questions) > 0
        }

    elif test_id == "T08":
        exercise = find_task(tasks, "ورزش")
        checks = {
            "exercise_extracted": exercise is not None,
            "start_time_left_unknown": exercise is not None and exercise["start_time"] is None,
            "question_asked": len(questions) > 0,
            "ordinary_task_not_fixed": exercise is not None and exercise["is_fixed"] is False
        }

    elif test_id == "T09":
        checks = {
            "no_tasks_invented": len(tasks) == 0,
            "clarification_question_asked": len(questions) > 0
        }

    else:
        checks = {"known_llm_test": False}

    if test_id in DEBUG_LLM_TESTS:
        print(f"\n--- {test_id} ACCEPTANCE CHECKS ---")
        print_json(checks)

    return make_result(
        all(checks.values()),
        details=checks,
        raw_model_output=raw_result,
        parsed_tasks=tasks,
        questions=questions,
    )


# ==================================================
# 5. TOOL TESTS: T10-T16
# ==================================================

def run_tool_test(test):
    tool = test["tool"]
    arguments = test["input"]
    checks = {}
    tool_output = None

    if tool == "check_conflicts":
        tool_output = check_conflicts(**arguments)

        if test["id"] in ("T10", "T12"):
            checks = {"conflict_detected": tool_output["has_conflict"] is True}
        elif test["id"] == "T11":
            checks = {"no_conflict_for_adjacent_events": tool_output["has_conflict"] is False}

    elif tool == "create_schedule":
        tool_output = create_schedule(**arguments)
        schedule = tool_output["schedule"]
        unscheduled = tool_output["unscheduled"]

        if test["id"] == "T13":
            meeting = next((x for x in schedule if x["title"] == "جلسه"), None)
            report = next((x for x in schedule if x["title"] == "گزارش"), None)
            checks = {
                "fixed_meeting_preserved": (
                    meeting is not None
                    and meeting["start_time"].endswith("10:00:00")
                    and meeting["end_time"].endswith("11:00:00")
                ),
                "report_scheduled": report is not None,
                "no_schedule_conflicts": has_no_schedule_conflicts(schedule)
            }

        elif test["id"] == "T14":
            checks = {
                "nothing_scheduled": len(schedule) == 0,
                "one_task_unscheduled": len(unscheduled) == 1
            }

        elif test["id"] == "T15":
            checks = {
                "nothing_scheduled": len(schedule) == 0,
                "one_task_unscheduled": len(unscheduled) == 1
            }

        elif test["id"] == "T16":
            meeting = next((x for x in schedule if x["title"] == "جلسه"), None)
            exercise = next((x for x in schedule if x["title"] == "ورزش"), None)
            checks = {
                "meeting_exists": meeting is not None,
                "exercise_exists": exercise is not None,
                "exercise_before_meeting": (
                    meeting is not None
                    and exercise is not None
                    and exercise["start_time"] < meeting["start_time"]
                ),
                "meeting_time_preserved": (
                    meeting is not None
                    and meeting["start_time"].endswith("11:00:00")
                    and meeting["end_time"].endswith("12:00:00")
                ),
                "no_schedule_conflicts": has_no_schedule_conflicts(schedule)
            }
    else:
        raise ValueError(f"ابزار ناشناخته در تست: {tool}")

    return make_result(
        bool(checks) and all(checks.values()),
        details=checks,
        tool_output=tool_output
    )


# ==================================================
# 6. MEMORY TESTS: T19-T20
# ==================================================

def run_memory_test(test):
    if test["id"] == "T19":
        path = PROJECT_DIR / "test_runner_memory.json"
        try:
            memory1 = AgentMemory(storage_path=path)
            memory1.clear()
            memory1.set_tasks([test["input"]["task"]])

            memory2 = AgentMemory(storage_path=path)
            restored = memory2.get_tasks()
            checks = {
                "one_task_restored": len(restored) == 1,
                "task_title_preserved": (
                    len(restored) == 1
                    and restored[0]["title"] == test["input"]["task"]["title"]
                )
            }
            return make_result(all(checks.values()), details=checks)
        finally:
            if path.exists():
                path.unlink()

    if test["id"] == "T20":
        path_a = PROJECT_DIR / "test_runner_a.json"
        path_b = PROJECT_DIR / "test_runner_b.json"
        try:
            memory_a = AgentMemory(storage_path=path_a)
            memory_b = AgentMemory(storage_path=path_b)
            memory_a.clear()
            memory_b.clear()
            memory_a.set_tasks([{"title": test["input"]["memory_a_task"]}])
            memory_b.set_tasks([{"title": test["input"]["memory_b_task"]}])

            tasks_a = memory_a.get_tasks()
            tasks_b = memory_b.get_tasks()
            checks = {
                "memory_a_has_own_task": (
                    len(tasks_a) == 1
                    and tasks_a[0]["title"] == test["input"]["memory_a_task"]
                ),
                "memory_b_has_own_task": (
                    len(tasks_b) == 1
                    and tasks_b[0]["title"] == test["input"]["memory_b_task"]
                ),
                "memories_are_isolated": (
                    bool(tasks_a and tasks_b)
                    and tasks_a[0]["title"] != tasks_b[0]["title"]
                )
            }
            return make_result(all(checks.values()), details=checks)
        finally:
            for path in (path_a, path_b):
                if path.exists():
                    path.unlink()

    return make_result(False, details={"known_memory_test": False})


# ==================================================
# 7. AGENT TESTS: T17-T18
# ==================================================

def run_agent_test(test):
    """Run a real multi-turn AvalAI conversation with isolated temporary memory."""
    if not API_KEY or not MODEL:
        raise ValueError("تنظیمات AvalAI در فایل .env کامل نیست.")

    with tempfile.TemporaryDirectory(prefix=f"agent_{test['id']}_") as temp_dir:
        memory_path = Path(temp_dir) / "memory.json"
        memory = AgentMemory(storage_path=memory_path)
        memory.clear()

        responses = []
        for message in test["input"]:
            contextual_message = (
                f"تاریخ مرجع امروز {REFERENCE_DATE} است. "
                f"{message}"
            )
            answer = run_agent(contextual_message, memory)
            responses.append(answer)

        tasks = memory.get_tasks()
        schedule = memory.get_schedule()

        meeting = find_task(tasks, "جلسه")
        report = find_task(tasks, "گزارش")
        exercise = find_task(tasks, "ورزش")

        checks = {}

        if test["id"] == "T17":
            checks = {
                "previous_meeting_preserved": meeting is not None,
                "previous_report_preserved": report is not None,
                "new_exercise_added": exercise is not None,
                "all_three_tasks_in_memory": (
                    meeting is not None
                    and report is not None
                    and exercise is not None
                )
            }

        elif test["id"] == "T18":
            meeting_start = meeting.get("start_time") if meeting else None
            scheduled_meeting = find_task(schedule, "جلسه")
            scheduled_exercise = find_task(schedule, "ورزش")
            checks = {
                "fixed_meeting_preserved_in_memory": meeting is not None,
                "meeting_still_fixed": (
                    meeting is not None and meeting.get("is_fixed") is True
                ),
                "meeting_time_still_10_in_memory": (
                    meeting_start is not None
                    and normalize_time(meeting_start) == "10:00"
                ),
                "exercise_added_to_memory": exercise is not None,
                "meeting_in_final_schedule": scheduled_meeting is not None,
                "exercise_in_final_schedule": scheduled_exercise is not None,
                "meeting_still_at_10_in_schedule": (
                    scheduled_meeting is not None
                    and normalize_time(scheduled_meeting.get("start_time")) == "10:00"
                ),
                "schedule_has_no_overlaps": (
                    bool(schedule) and has_no_schedule_conflicts(schedule)
                )
            }

        else:
            checks = {"known_agent_test": False}

        return make_result(
            all(checks.values()),
            details=checks,
            responses=responses,
            stored_tasks=tasks,
            stored_schedule=schedule
        )


# ==================================================
# 8. MAIN TEST RUNNER
# ==================================================

def run_tests():
    with TEST_CASES_FILE.open("r", encoding="utf-8") as file:
        data = json.load(file)

    results = []
    skipped_ids = []

    for test in data["test_cases"]:
        test_id = test["id"]
        test_type = test["test_type"]

        try:
            if test_type == "tool":
                test_result = run_tool_test(test)
            elif test_type == "memory":
                test_result = run_memory_test(test)
            elif test_type == "llm":
                test_result = run_llm_test(test)
            elif test_type == "agent":
                test_result = run_agent_test(test)
            else:
                print(f"{test_id}: SKIPPED (unknown test type)")
                skipped_ids.append(test_id)
                continue

            status = "PASS" if test_result["passed"] else "FAIL"

            if status == "FAIL":
                print(f"\n{test_id} FAILED CHECKS:")
                print_json(test_result.get("details", {}))

            if test_type == "agent":
                print(f"\n--- {test_id} AGENT DETAILS ---")
                print("Responses:")
                print_json(test_result.get("responses", []))
                print("Stored tasks:")
                print_json(test_result.get("stored_tasks", []))
                print("Stored schedule:")
                print_json(test_result.get("stored_schedule", []))

        except Exception as error:
            status = "ERROR"
            test_result = {
                "passed": False,
                "details": {"exception": str(error)}
            }
            print(f"\n{test_id} ERROR: {error}")

        entry = {
            "id": test_id,
            "category": test["category"],
            "status": status,
            "details": test_result.get("details", {})
        }

        for key in (
            "raw_model_output",
            "parsed_tasks",
            "questions",
            "tool_output",
            "responses",
            "stored_tasks",
            "stored_schedule"
        ):
            if key in test_result:
                entry[key] = test_result[key]

        results.append(entry)
        print(f"{test_id}: {status}")

    passed_count = sum(x["status"] == "PASS" for x in results)
    failed_count = sum(x["status"] == "FAIL" for x in results)
    error_count = sum(x["status"] == "ERROR" for x in results)
    skipped_count = len(skipped_ids)

    report = {
        "project": data["project"],
        "version": data.get("version", "agent-tests-enabled"),
        "execution_date": datetime.now().isoformat(),
        "reference_date": REFERENCE_DATE,
        "total_tests": len(data["test_cases"]),
        "total_executed": len(results),
        "passed": passed_count,
        "failed": failed_count,
        "errors": error_count,
        "skipped": skipped_count,
        "skipped_ids": skipped_ids,
        "results": results
    }

    with REPORT_FILE.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=4)

    print("\n========== TEST SUMMARY ==========")
    print("Total tests:", len(data["test_cases"]))
    print("Executed:", len(results))
    print("Passed:", passed_count)
    print("Failed:", failed_count)
    print("Errors:", error_count)
    print("Skipped:", skipped_count)
    print("Skipped tests:", skipped_ids)
    print("Report saved:", REPORT_FILE)


if __name__ == "__main__":
    run_tests()

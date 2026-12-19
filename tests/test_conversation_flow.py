from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace, ModuleType
from unittest.mock import patch
import sys

# The unit tests mock the model call. Provide a tiny import shim when the local
# test environment does not install the OpenAI SDK; the real project still uses it.
try:
    import openai  # noqa: F401
except ImportError:
    openai_shim = ModuleType("openai")
    openai_shim.OpenAI = object
    sys.modules["openai"] = openai_shim

from app import agent
from app.memory import AgentMemory
from app.tools import TEHRAN_TZ

REFERENCE_NOW = datetime(2026, 12, 17, 9, 0, tzinfo=TEHRAN_TZ)


def fake_response(payload: dict):
    message = SimpleNamespace(tool_calls=[], content=json.dumps(payload, ensure_ascii=False))
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class ConversationalClarificationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.memory_path = Path(self.temp_dir.name) / "memory.json"
        self.memory = AgentMemory(self.memory_path)
        self.memory.clear()

    def tearDown(self):
        self.temp_dir.cleanup()

    @staticmethod
    def report_extraction():
        return {
            "tasks": [{
                "id": "task_001",
                "title": "نوشتن گزارش پروژه",
                "date": "2026-12-18",
                "duration_minutes": None,
                "priority": "medium",
                "deadline": None,
                "start_time": None,
                "end_time": None,
                "is_fixed": False,
                "status": "todo",
            }],
            "questions": [],
            "needs_clarification": False,
        }

    def test_duration_answer_updates_same_task_without_reasking(self):
        with patch.object(agent, "_call_extraction_model", return_value=fake_response(self.report_extraction())) as model:
            first = agent.run_agent(
                "تاریخ مرجع امروز 2026-12-17 است. فردا باید گزارش پروژه را بنویسم.",
                self.memory,
                reference_now=REFERENCE_NOW,
            )
            self.assertIn("مدت زمان", first)
            pending = self.memory.get_pending_clarification()
            self.assertEqual(pending["task_id"], "task_001")
            self.assertEqual(pending["field"], "duration_minutes")

            second = agent.run_agent("۹۰ دقیقه", self.memory, reference_now=REFERENCE_NOW)

        tasks = self.memory.get_tasks()
        schedule = self.memory.get_schedule()
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0]["id"], "task_001")
        self.assertEqual(tasks[0]["duration_minutes"], 90)
        self.assertIsNone(self.memory.get_pending_clarification())
        self.assertNotIn("مدت زمان", second)
        self.assertEqual(len(schedule), 1)
        self.assertEqual(schedule[0]["title"], "نوشتن گزارش پروژه")
        self.assertEqual(schedule[0]["start_time"], "2026-12-18T09:00:00")
        self.assertEqual(model.call_count, 1, "A short duration answer should not require another LLM call.")

    def test_written_duration_answer_is_parsed(self):
        with patch.object(agent, "_call_extraction_model", return_value=fake_response(self.report_extraction())):
            agent.run_agent(
                "تاریخ مرجع امروز 2026-12-17 است. فردا باید گزارش پروژه را بنویسم.",
                self.memory,
                reference_now=REFERENCE_NOW,
            )
        answer = agent.run_agent("یک ساعت و نیم", self.memory, reference_now=REFERENCE_NOW)
        self.assertEqual(self.memory.get_tasks()[0]["duration_minutes"], 90)
        self.assertIsNone(self.memory.get_pending_clarification())
        self.assertNotIn("مدت زمان", answer)


    def test_compound_numeric_duration_answer_is_summed(self):
        with patch.object(agent, "_call_extraction_model", return_value=fake_response(self.report_extraction())):
            agent.run_agent(
                "تاریخ مرجع امروز 2026-12-17 است. فردا باید گزارش پروژه را بنویسم.",
                self.memory, reference_now=REFERENCE_NOW,
            )
        agent.run_agent("یک ساعت و ۳۰ دقیقه", self.memory, reference_now=REFERENCE_NOW)
        self.assertEqual(self.memory.get_tasks()[0]["duration_minutes"], 90)
        self.assertIsNone(self.memory.get_pending_clarification())


    def test_empty_plan_question_is_remembered_until_user_lists_tasks(self):
        empty_response = {
            "tasks": [],
            "questions": ["چه کارهایی را می‌خواهید در برنامه قرار بدهم؟"],
            "needs_clarification": True,
        }
        task_response = {
            "tasks": [{
                "id": "task_001", "title": "نوشتن گزارش", "date": "2026-12-18",
                "duration_minutes": None, "priority": "medium", "deadline": None,
                "start_time": None, "end_time": None, "is_fixed": False, "status": "todo",
            }],
            "questions": [], "needs_clarification": False,
        }
        with patch.object(agent, "_call_extraction_model", side_effect=[
            fake_response(empty_response), fake_response(task_response)
        ]):
            first = agent.run_agent("یه برنامه خوب برام بچین", self.memory, reference_now=REFERENCE_NOW)
            self.assertIn("چه کارهایی", first)
            self.assertEqual(self.memory.get_pending_clarification()["field"], "task_list")
            second = agent.run_agent("فردا باید گزارش بنویسم", self.memory, reference_now=REFERENCE_NOW)

        self.assertEqual(len(self.memory.get_tasks()), 1)
        self.assertEqual(self.memory.get_tasks()[0]["title"], "نوشتن گزارش")
        self.assertEqual(self.memory.get_pending_clarification()["field"], "duration_minutes")
        self.assertIn("مدت زمان", second)

    def test_pending_question_survives_memory_reload(self):
        with patch.object(agent, "_call_extraction_model", return_value=fake_response(self.report_extraction())):
            agent.run_agent(
                "تاریخ مرجع امروز 2026-12-17 است. فردا باید گزارش پروژه را بنویسم.",
                self.memory,
                reference_now=REFERENCE_NOW,
            )
        reloaded = AgentMemory(self.memory_path)
        pending = reloaded.get_pending_clarification()
        self.assertIsNotNone(pending)
        self.assertEqual(pending["field"], "duration_minutes")
        self.assertEqual(pending["task_id"], "task_001")


    def test_t17_adds_task_without_dropping_existing_tasks_on_id_collision(self):
        first_payload = {
            "tasks": [
                {"id": "task_001", "title": "جلسه", "date": "2026-12-18",
                 "duration_minutes": 60, "priority": "medium", "deadline": None,
                 "start_time": "2026-12-18T10:00:00", "end_time": "2026-12-18T11:00:00",
                 "is_fixed": True, "status": "todo"},
                {"id": "task_002", "title": "نوشتن گزارش", "date": "2026-12-18",
                 "duration_minutes": 90, "priority": "medium", "deadline": None,
                 "start_time": None, "end_time": None, "is_fixed": False, "status": "todo"},
            ],
            "questions": [], "needs_clarification": False,
        }
        # Deliberately reuse task_001 to verify that a different title is not
        # mistaken for the existing meeting.
        second_payload = {
            "tasks": [{"id": "task_001", "title": "ورزش", "date": "2026-12-18",
                       "duration_minutes": 60, "priority": "medium", "deadline": None,
                       "start_time": None, "end_time": None, "is_fixed": False, "status": "todo"}],
            "questions": [], "needs_clarification": False,
        }
        with patch.object(agent, "_call_extraction_model", side_effect=[
            fake_response(first_payload), fake_response(second_payload)
        ]):
            agent.run_agent(
                "تاریخ مرجع امروز 2026-12-17 است. فردا جلسه ساعت ۱۰ تا ۱۱ دارم و ۹۰ دقیقه هم گزارش باید بنویسم.",
                self.memory, reference_now=REFERENCE_NOW,
            )
            answer = agent.run_agent(
                "تاریخ مرجع امروز 2026-12-17 است. یک ساعت ورزش هم به برنامه فردا اضافه کن.",
                self.memory, reference_now=REFERENCE_NOW,
            )

        tasks = self.memory.get_tasks()
        self.assertEqual(len(tasks), 3)
        self.assertEqual({task["title"] for task in tasks}, {"جلسه", "نوشتن گزارش", "ورزش"})
        self.assertEqual(len({task["id"] for task in tasks}), 3)
        self.assertIn("ورزش", answer)
        self.assertEqual(len(self.memory.get_schedule()), 3)

    def test_t18_keeps_meeting_fixed_but_schedules_flexible_exercise(self):
        meeting_payload = {
            "tasks": [{"id": "task_001", "title": "جلسه ثابت", "date": "2026-12-18",
                       "duration_minutes": None, "priority": "medium", "deadline": None,
                       "start_time": "2026-12-18T10:00:00", "end_time": None,
                       "is_fixed": True, "status": "todo"}],
            "questions": [], "needs_clarification": False,
        }
        exercise_payload = {
            "tasks": [{"id": "task_001", "title": "ورزش", "date": None,
                       "duration_minutes": 60, "priority": "medium", "deadline": None,
                       "start_time": None, "end_time": None, "is_fixed": False, "status": "todo"}],
            "questions": [], "needs_clarification": False,
        }
        with patch.object(agent, "_call_extraction_model", side_effect=[
            fake_response(meeting_payload), fake_response(exercise_payload)
        ]):
            agent.run_agent(
                "تاریخ مرجع امروز 2026-12-17 است. فردا ساعت ۱۰ جلسه ثابت دارم.",
                self.memory, reference_now=REFERENCE_NOW,
            )
            answer = agent.run_agent(
                "برنامه را تغییر بده و یک ساعت ورزش اضافه کن، اما جلسه را جابه‌جا نکن.",
                self.memory, reference_now=REFERENCE_NOW,
            )

        tasks = self.memory.get_tasks()
        schedule = self.memory.get_schedule()
        meeting = next(task for task in tasks if "جلسه" in task["title"])
        exercise = next(task for task in tasks if "ورزش" in task["title"])
        meeting_slot = next(item for item in schedule if "جلسه" in item["title"])
        exercise_slot = next(item for item in schedule if "ورزش" in item["title"])
        self.assertTrue(meeting["is_fixed"])
        self.assertFalse(exercise["is_fixed"])
        self.assertEqual(meeting_slot["start_time"], "2026-12-18T10:00:00")
        self.assertEqual(exercise_slot["end_time"], "2026-12-18T10:00:00")
        self.assertIn("ورزش", answer)


    def test_date_and_time_answer_fills_existing_task_together(self):
        self.memory.update_state(
            tasks=[{
                "id": "task_010", "title": "ورزش", "date": None,
                "duration_minutes": 60, "priority": "medium", "deadline": None,
                "start_time": None, "end_time": None, "is_fixed": False, "status": "todo",
            }],
            schedule=[],
            pending_clarification={
                "task_id": "task_010", "task_title": "ورزش", "field": "date",
                "question": "چه روزی می‌خواهید ورزش را انجام دهید؟",
            },
        )
        answer = agent.run_agent("شنبه ساعت ۱۲", self.memory, reference_now=REFERENCE_NOW)
        task = self.memory.get_tasks()[0]
        self.assertEqual(task["date"], "2026-12-19")
        self.assertEqual(task["start_time"], "2026-12-19T12:00:00")
        self.assertEqual(self.memory.get_schedule()[0]["start_time"], "2026-12-19T12:00:00")
        self.assertIsNone(self.memory.get_pending_clarification())
        self.assertIn("12:00", answer)

    def test_unparseable_answer_keeps_the_same_pending_question(self):
        with patch.object(agent, "_call_extraction_model", return_value=fake_response(self.report_extraction())):
            first = agent.run_agent(
                "تاریخ مرجع امروز 2026-12-17 است. فردا باید گزارش پروژه را بنویسم.",
                self.memory, reference_now=REFERENCE_NOW,
            )
        pending_before = self.memory.get_pending_clarification()
        with patch.object(agent, "_call_extraction_model", return_value=fake_response({
            "tasks": [], "questions": [], "needs_clarification": True,
        })):
            second = agent.run_agent("زیاد", self.memory, reference_now=REFERENCE_NOW)
        pending_after = self.memory.get_pending_clarification()
        self.assertEqual(pending_before, pending_after)
        self.assertEqual(pending_after["field"], "duration_minutes")
        self.assertIn(pending_after["question"], second)
        self.assertIn(pending_before["question"], first)

    def test_new_task_command_is_not_consumed_as_duration_answer(self):
        with patch.object(agent, "_call_extraction_model", return_value=fake_response(self.report_extraction())):
            agent.run_agent(
                "تاریخ مرجع امروز 2026-12-17 است. فردا باید گزارش پروژه را بنویسم.",
                self.memory,
                reference_now=REFERENCE_NOW,
            )

        exercise_payload = {
            "tasks": [{
                "id": "task_002", "title": "ورزش", "date": "2026-12-18",
                "duration_minutes": 60, "priority": "medium", "deadline": None,
                "start_time": None, "end_time": None, "is_fixed": False, "status": "todo",
            }],
            "questions": [], "needs_clarification": False,
        }
        with patch.object(agent, "_call_extraction_model", return_value=fake_response(exercise_payload)):
            agent.run_agent("یک ساعت ورزش هم به برنامه اضافه کن", self.memory, reference_now=REFERENCE_NOW)

        tasks = self.memory.get_tasks()
        self.assertEqual(len(tasks), 2)
        report = next(task for task in tasks if "گزارش" in task["title"])
        exercise = next(task for task in tasks if "ورزش" in task["title"])
        self.assertIsNone(report["duration_minutes"], "The new-task phrase must not answer the report's pending duration question.")
        self.assertEqual(exercise["duration_minutes"], 60)
        self.assertEqual(self.memory.get_pending_clarification()["task_id"], report["id"])


if __name__ == "__main__":
    unittest.main()

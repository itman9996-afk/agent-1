"""Offline regression tests for deterministic extraction rules (no API key needed)."""
import unittest

from app.extraction import normalize_extraction

REFERENCE_DATE = "2026-12-17"


class ExtractionRuleTests(unittest.TestCase):
    def apply(self, message, task):
        return normalize_extraction(
            {"tasks": [task], "questions": [], "needs_clarification": False},
            message,
            REFERENCE_DATE,
        )

    def test_t02_meeting_defaults_to_medium(self):
        result = self.apply(
            "فردا ساعت ۱۰ جلسه دارم.",
            {
                "id": "task_001", "title": "جلسه", "date": "2026-12-18",
                "priority": "high", "start_time": "2026-12-18T10:00:00",
                "deadline": None, "is_fixed": True,
            },
        )
        task = result["tasks"][0]
        self.assertEqual(task["priority"], "medium")
        self.assertEqual(task["start_time"], "2026-12-18T10:00:00")
        self.assertTrue(task["is_fixed"])

    def test_t03_weekday_is_calculated_from_reference_date(self):
        result = self.apply(
            "شنبه ساعت ۱۲ باید با مشتری جلسه داشته باشم. این جلسه قابل جابه‌جایی نیست.",
            {
                "id": "task_001", "title": "جلسه با مشتری", "date": "2026-12-18",
                "priority": "medium", "start_time": "2026-12-18T12:00:00",
                "is_fixed": True,
            },
        )
        task = result["tasks"][0]
        self.assertEqual(task["date"], "2026-12-19")
        self.assertEqual(task["start_time"], "2026-12-19T12:00:00")
        self.assertTrue(task["is_fixed"])

    def test_t04_deadline_is_not_a_start_time(self):
        result = self.apply(
            "باید گزارش مالی را تا ۲۰ دسامبر تحویل بدهم.",
            {
                "id": "task_001", "title": "گزارش مالی", "date": "2026-12-17",
                "priority": "medium", "deadline": "2026-12-20",
                "start_time": None, "is_fixed": True,
            },
        )
        task = result["tasks"][0]
        self.assertEqual(task["deadline"], "2026-12-20")
        self.assertIsNone(task["start_time"])
        self.assertFalse(task["is_fixed"])

    def test_t06_ordinary_report_needs_clarification(self):
        result = self.apply(
            "فردا باید گزارش پروژه را بنویسم.",
            {
                "id": "task_001", "title": "نوشتن گزارش پروژه", "date": "2026-12-18",
                "duration_minutes": None, "priority": "medium",
                "deadline": "2026-12-18", "start_time": None,
                "is_fixed": True,
            },
        )
        task = result["tasks"][0]
        self.assertEqual(task["date"], "2026-12-18")
        self.assertIsNone(task["deadline"])
        self.assertFalse(task["is_fixed"])
        self.assertTrue(result["needs_clarification"])
        self.assertGreaterEqual(len(result["questions"]), 1)

    def test_t07_vague_next_week_meeting_asks_question(self):
        result = self.apply(
            "هفته بعد باید با مدیرم جلسه داشته باشم.",
            {
                "id": "task_001", "title": "جلسه با مدیر", "date": "2026-12-20",
                "priority": "medium", "start_time": "2026-12-20T10:00:00",
                "is_fixed": True,
            },
        )
        task = result["tasks"][0]
        self.assertIsNone(task["date"])
        self.assertIsNone(task["start_time"])
        self.assertTrue(result["needs_clarification"])
        self.assertGreater(len(result["questions"]), 0)

    def test_t08_afternoon_is_not_an_exact_time_and_exercise_is_flexible(self):
        result = self.apply(
            "فردا بعدازظهر باید ورزش کنم.",
            {
                "id": "task_001", "title": "ورزش", "date": "2026-12-18",
                "duration_minutes": None, "priority": "medium",
                "deadline": None, "start_time": "2026-12-18T15:00:00",
                "is_fixed": True,
            },
        )
        task = result["tasks"][0]
        self.assertEqual(task["date"], "2026-12-18")
        self.assertIsNone(task["start_time"])
        self.assertFalse(task["is_fixed"])
        self.assertTrue(result["needs_clarification"])
        self.assertGreater(len(result["questions"]), 0)

    def test_t18_fixed_instruction_only_applies_to_meeting(self):
        message = "برنامه را تغییر بده و یک ساعت ورزش اضافه کن، اما جلسه را جابه‌جا نکن."
        result = normalize_extraction(
            {
                "tasks": [
                    {
                        "id": "task_002", "title": "ورزش", "date": "2026-12-18",
                        "duration_minutes": 60, "priority": "medium",
                        "start_time": None, "is_fixed": True,
                    },
                    {
                        "id": "task_001", "title": "جلسه ثابت", "date": "2026-12-18",
                        "duration_minutes": None, "priority": "medium",
                        "start_time": "2026-12-18T10:00:00", "is_fixed": True,
                    },
                ],
                "questions": [],
                "needs_clarification": False,
            },
            message,
            REFERENCE_DATE,
        )
        by_title = {task["title"]: task for task in result["tasks"]}
        self.assertFalse(by_title["ورزش"]["is_fixed"])
        self.assertTrue(by_title["جلسه ثابت"]["is_fixed"])

    def test_fixed_evidence_is_scoped_to_named_task(self):
        from app.extraction import task_has_fixed_evidence

        message = "برنامه را تغییر بده و یک ساعت ورزش اضافه کن، اما جلسه را جابه‌جا نکن."
        self.assertFalse(task_has_fixed_evidence("ورزش", message))
        self.assertTrue(task_has_fixed_evidence("جلسه", message))


if __name__ == "__main__":
    unittest.main(verbosity=2)

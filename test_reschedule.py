
from app.tools import reschedule_tasks

# برنامه اولیه
tasks = [
    {
        "id": "task_001",
        "title": "جلسه",
        "date": "2026-12-18",
        "start_time": "2026-12-18T10:00:00",
        "duration_minutes": 60,
        "is_fixed": True
    },
    {
        "id": "task_002",
        "title": "نوشتن گزارش",
        "date": "2026-12-18",
        "duration_minutes": 90,
        "is_fixed": False
    }
]

# سناریو: مدت گزارش از ۹۰ به ۱۲۰ دقیقه افزایش پیدا می‌کند
result = reschedule_tasks(
    tasks,
    updates=[
        {
            "id": "task_002",
            "duration_minutes": 120
        }
    ]
)

print("\n--- UPDATED SCHEDULE ---")

for task in result["schedule"]:
    print(
        task["title"],
        "|",
        task["start_time"],
        "to",
        task["end_time"]
    )

# جلسه ثابت باید در ساعت قبلی باقی بماند
meeting = next(
    task for task in result["schedule"]
    if task["title"] == "جلسه"
)

assert meeting["start_time"] == "2026-12-18T10:00:00"

# مدت گزارش باید ۱۲۰ دقیقه شده باشد
report = next(
    task for task in result["schedule"]
    if task["title"] == "نوشتن گزارش"
)

assert report["end_time"] == "2026-12-18T13:00:00"

# برنامه جدید نباید تداخل داشته باشد
for i in range(len(result["schedule"]) - 1):
    current = result["schedule"][i]
    following = result["schedule"][i + 1]

    assert current["end_time"] <= following["start_time"]

print("\nAll rescheduling tests passed!")

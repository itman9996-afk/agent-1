
from app.tools import create_schedule

tasks = [
    {
        "title": "جلسه",
        "date": "2026-12-18",
        "start_time": "2026-12-18T10:00:00",
        "duration_minutes": 60,
        "is_fixed": True
    },
    {
        "title": "نوشتن گزارش",
        "date": "2026-12-18",
        "duration_minutes": 90,
        "is_fixed": False
    },
    {
        "title": "ورزش",
        "date": "2026-12-18",
        "duration_minutes": 60,
        "is_fixed": False
    }
]

result = create_schedule(tasks)

print("\n--- DAILY SCHEDULE ---")

for task in result["schedule"]:
    print(
        task["title"],
        "|",
        task["start_time"],
        "to",
        task["end_time"]
    )

print("\n--- UNSCHEDULED TASKS ---")
print(result["unscheduled"])

# جلسه باید دقیقاً ساعت ۱۰ شروع شود
meeting = next(
    task for task in result["schedule"]
    if task["title"] == "جلسه"
)

assert meeting["start_time"] == "2026-12-18T10:00:00"

# همه وظایف برنامه‌ریزی‌شده باید با هم تداخل نداشته باشند
for i in range(len(result["schedule"]) - 1):
    current = result["schedule"][i]
    following = result["schedule"][i + 1]

    assert current["end_time"] <= following["start_time"]

print("\nAll schedule tests passed!")

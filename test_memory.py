
from app.memory import AgentMemory


# ساخت حافظه جدید
memory = AgentMemory()

# ذخیره پیام‌های مکالمه
memory.add_message(
    "user",
    "فردا ساعت ۱۰ جلسه دارم."
)

memory.add_message(
    "assistant",
    "جلسه شما ثبت شد."
)

# ذخیره وظایف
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

memory.set_tasks(tasks)

# ذخیره برنامه
schedule = [
    {
        "title": "جلسه",
        "start_time": "2026-12-18T10:00:00",
        "end_time": "2026-12-18T11:00:00",
        "is_fixed": True
    }
]

memory.set_schedule(schedule)


# بررسی حافظه
print("\n--- CONVERSATION ---")
print(memory.get_messages())

print("\n--- TASKS ---")
print(memory.get_tasks())

print("\n--- SCHEDULE ---")
print(memory.get_schedule())


# تست صحت اطلاعات
assert len(memory.get_messages()) == 2
assert len(memory.get_tasks()) == 2
assert len(memory.get_schedule()) == 1

# تست اضافه کردن وظیفه
memory.add_task({
    "id": "task_003",
    "title": "ورزش",
    "duration_minutes": 60
})

assert len(memory.get_tasks()) == 3

# تست پاک کردن حافظه
memory.clear()

assert len(memory.get_messages()) == 0
assert len(memory.get_tasks()) == 0
assert len(memory.get_schedule()) == 0

print("\nAll memory tests passed!")

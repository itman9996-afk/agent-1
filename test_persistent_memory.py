
from app.memory import AgentMemory

# ساخت حافظه و ذخیره اطلاعات
memory1 = AgentMemory()

memory1.clear()

memory1.add_message(
    "user",
    "فردا جلسه دارم."
)

memory1.set_tasks([
    {
        "id": "task_001",
        "title": "جلسه",
        "duration_minutes": 60,
        "is_fixed": True
    }
])

memory1.set_schedule([
    {
        "title": "جلسه",
        "start_time": "2026-12-18T10:00:00",
        "end_time": "2026-12-18T11:00:00",
        "is_fixed": True
    }
])

print("Information saved!")

# شبیه‌سازی اجرای مجدد برنامه
memory2 = AgentMemory()

print("\nRecovered messages:")
print(memory2.get_messages())

print("\nRecovered tasks:")
print(memory2.get_tasks())

print("\nRecovered schedule:")
print(memory2.get_schedule())

# بررسی بازیابی اطلاعات
assert len(memory2.get_messages()) == 1
assert len(memory2.get_tasks()) == 1
assert len(memory2.get_schedule()) == 1

assert memory2.get_tasks()[0]["title"] == "جلسه"

print("\nPersistent memory test passed!")

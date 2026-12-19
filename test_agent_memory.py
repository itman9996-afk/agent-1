
from app.agent import run_agent
from app.memory import AgentMemory


# ساخت یک حافظه مشترک برای کل مکالمه
memory = AgentMemory()


# پیام اول کاربر
print("\n========== MESSAGE 1 ==========")

response1 = run_agent(
    """
امروز ۱۷ دسامبر ۲۰۲۶ است.

برای فردا برنامه‌ریزی کن:
- جلسه از ساعت ۱۰ تا ۱۱ دارم. جلسه ثابت است.
- نوشتن گزارش پروژه ۹۰ دقیقه زمان می‌برد.

ساعات برنامه‌ریزی من ۹ تا ۱۸ است.
""",
    memory
)

print("\nAGENT:")
print(response1)


# پیام دوم کاربر؛ بدون تکرار اطلاعات قبلی
print("\n========== MESSAGE 2 ==========")

response2 = run_agent(
    """
یک ساعت ورزش هم به برنامه فردا اضافه کن.
اطلاعات قبلی را حفظ کن.
""",
    memory
)

print("\nAGENT:")
print(response2)


# بررسی حافظه
print("\n========== MEMORY CHECK ==========")

print("Stored tasks:", len(memory.get_tasks()))
print("Stored messages:", len(memory.get_messages()))
print("Stored schedule:", len(memory.get_schedule()))

assert len(memory.get_tasks()) >= 3
assert len(memory.get_schedule()) >= 3
assert len(memory.get_messages()) == 4

print("\nAll agent memory tests passed!")

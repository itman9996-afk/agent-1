
import os
import json

from datetime import date, timedelta
from dotenv import load_dotenv
from openai import OpenAI

from app.prompts import SYSTEM_PROMPT
from app.models import TaskExtractionResult


# 1. خواندن تنظیمات محیطی
load_dotenv()

api_key = os.getenv("AVALAI_API_KEY")
base_url = os.getenv("AVALAI_BASE_URL")
model = os.getenv("AVALAI_MODEL")

if not api_key:
    raise ValueError("AVALAI_API_KEY is missing from .env")

if not model:
    raise ValueError("AVALAI_MODEL is missing from .env")


# 2. اتصال به AvalAI
client = OpenAI(
    api_key=api_key,
    base_url=base_url
)


# 3. تعیین تاریخ مرجع
today = date.today()
tomorrow = today + timedelta(days=1)

print("Today's date:", today.isoformat())
print("Tomorrow's date:", tomorrow.isoformat())


# 4. پیام کاربر
user_message = f"""
تاریخ امروز: {today.isoformat()}
تاریخ فردا: {tomorrow.isoformat()}

فردا ساعت ۱۰ جلسه دارم.
باید گزارش پروژه را بنویسم.
عصر هم می‌خواهم ورزش کنم.
"""


# 5. دستورالعمل تکمیلی برای مدل
additional_instructions = """
You must return ONLY valid JSON.

Use exactly this structure:

{
    "tasks": [
        {
            "id": "task_001",
            "title": "عنوان وظیفه",
            "duration_minutes": null,
            "priority": "medium",
            "deadline": null,
            "start_time": null,
            "end_time": null,
            "is_fixed": false,
            "status": "todo"
        }
    ],
    "questions": [
        "سؤال اول",
        "سؤال دوم"
    ],
    "needs_clarification": true
}

IMPORTANT RULES:

1. Never invent information that the user has not provided.

2. Use null for unknown values.

3. Task titles must be in the user's language.

4. The questions field MUST be an array of plain strings.
   Do not use objects or dictionaries inside questions.

5. A fixed appointment must have is_fixed=true.

6. Do not invent the duration of a meeting.

7. Ask questions about important missing information.

8. Use the reference date provided in the user message.

9. Resolve relative dates such as tomorrow and today
   using the reference dates provided.

10. Never use an unrelated or invented year.

11. Return dates in ISO 8601 format.

12. For a fixed appointment, put its date and time
    in start_time.

13. Do not invent an end_time if the duration is unknown.

14. Return priority as one of:
    low, medium, high

15. Return status as one of:
    todo, in_progress, done
"""


# 6. ارسال درخواست به مدل
response = client.chat.completions.create(
    model=model,
    messages=[
        {
            "role": "system",
            "content": SYSTEM_PROMPT + "\n\n" + additional_instructions
        },
        {
            "role": "user",
            "content": user_message
        }
    ],
    response_format={
        "type": "json_object"
    }
)


# 7. دریافت پاسخ خام مدل
raw_result = response.choices[0].message.content

print("\n--- RAW JSON ---")
print(raw_result)


# 8. تبدیل JSON به داده Python
data = json.loads(raw_result)


# 9. اعتبارسنجی با Pydantic
result = TaskExtractionResult.model_validate(data)


# 10. نمایش خروجی معتبر
print("\n--- VALIDATED RESULT ---")

print(result.model_dump_json(indent=2))


# 11. نمایش خلاصه وظایف استخراج‌شده
print("\n--- TASK SUMMARY ---")

for task in result.tasks:
    print(f"\nTask: {task.title}")
    print(f"Priority: {task.priority.value}")
    print(f"Duration: {task.duration_minutes}")
    print(f"Start: {task.start_time}")
    print(f"Fixed: {task.is_fixed}")


print("\n--- QUESTIONS ---")

for question in result.questions:
    print("-", question)

print("\nNeeds clarification:", result.needs_clarification)

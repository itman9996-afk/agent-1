
from dotenv import load_dotenv
from openai import OpenAI
import os

from app.prompts import SYSTEM_PROMPT

load_dotenv()

client = OpenAI(
    api_key=os.getenv("AVALAI_API_KEY"),
    base_url=os.getenv("AVALAI_BASE_URL")
)

response = client.chat.completions.create(
    model=os.getenv("AVALAI_MODEL"),
    messages=[
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": """
            فردا ساعت ۱۰ جلسه دارم.
            باید گزارش پروژه را بنویسم.
            عصر هم می‌خواهم ورزش کنم.
            """
        }
    ]
)

print(response.choices[0].message.content)


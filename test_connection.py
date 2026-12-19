
import os
from dotenv import load_dotenv
from openai import OpenAI

# 1. Load environment variables
load_dotenv()

# 2. Read API configuration
api_key = os.getenv("AVALAI_API_KEY")
base_url = os.getenv("AVALAI_BASE_URL")
model = os.getenv("AVALAI_MODEL")

# 3. Validate configuration
if not api_key:
    raise ValueError("AVALAI_API_KEY is missing from .env")

if not model:
    raise ValueError("AVALAI_MODEL is missing from .env")

# 4. Create API client
client = OpenAI(
    api_key=api_key,
    base_url=base_url
)

# 5. Send first request
try:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful AI assistant."
            },
            {
                "role": "user",
                "content": "سلام! خودت را در یک جمله معرفی کن."
            }
        ]
    )

    # 6. Display response
    print("\n--- AI RESPONSE ---\n")
    print(response.choices[0].message.content)

    print("\n--- CONNECTION SUCCESSFUL ---")

except Exception as error:
    print("\n--- CONNECTION FAILED ---")
    print(type(error).__name__)
    print(str(error))

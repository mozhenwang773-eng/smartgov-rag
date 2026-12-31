import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # 读取 .env 里的配置

client = OpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
)

resp = client.chat.completions.create(
    model=os.getenv("MODEL_NAME"),
    messages=[
        {"role": "system", "content": "你是一名严谨的政务政策解答助手。"},
        {"role": "user", "content": "用三句话通俗解释什么是 RAG？"},
    ],
    temperature=0.2,
)

print(resp.choices[0].message.content)
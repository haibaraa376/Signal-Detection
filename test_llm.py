import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# 加载项目配置
load_dotenv(Path(__file__).parent / ".env")

# 初始化大模型
llm = ChatOpenAI(
    model=os.environ["LLM_MODEL"],
    api_key=os.environ["LLM_API_KEY"],
    base_url=os.environ["LLM_BASE_URL"],
    temperature=0,
    max_tokens=512,
    timeout=60,
    max_retries=1,
    extra_body={"enable_thinking": False}
)

# 测试模型调用
response = llm.invoke(
    "请简要介绍无线信号中的IQ数据，"
    "回答不超过100字。"
)

print("API连接成功")
print("模型回答：", response.content)
print("Token使用情况：", response.usage_metadata)

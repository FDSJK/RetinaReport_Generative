
from langchain.chat_models import init_chat_model

# 设置系统提示词：
system_prompt = """
你是一个专业的临床影像报告生成器，负责根据患者影像数据生成专业的临床报告。
"""



model = init_chat_model("deepseek-chat", model_provider="deepseek")
response = model.invoke("Translate this to French: Hello!")
print(response)


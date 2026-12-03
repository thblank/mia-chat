"""DeepSeek 对话客户端。

单独成模块，是为了让「用哪个模型、走哪个 base_url」只有一处定义，
routers 里只管调用，不关心连接参数。
"""

from openai import OpenAI

from ..core.config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL

client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)

"""集中读取环境变量。

这个模块必须在任何第三方重负载库（mem0 / torch / huggingface）之前被导入，
因为 HF_ENDPOINT 只在库初始化时读一次，晚了就不生效。
"""

import logging
import os
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

# 目录约定：config.py 在 miachat/core/ 下，往上两级是包目录，再往上一级是项目根
PACKAGE_DIR = Path(__file__).resolve().parent.parent
BASE_DIR = PACKAGE_DIR.parent
WEB_DIR = PACKAGE_DIR / "web"

# 1. 先加载 .env（必须在导入 mem0/torch 之前设置 HF_ENDPOINT）
load_dotenv(BASE_DIR / ".env")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
# mem0 默认把使用统计上报到 PostHog，弱网/断网时会抱慢启动，本机工具不需要它
os.environ.setdefault("MEM0_TELEMETRY", "False")

# 便携包会把向量模型放在 models/ 下一起分发，存在就直接用它，
# 这样对方首次启动不需要联网下载；开发机上没有这个目录则继续用全局缓存。
_LOCAL_MODEL_DIR = BASE_DIR / "models"
if (_LOCAL_MODEL_DIR / "hub").is_dir():
    os.environ.setdefault("HF_HOME", str(_LOCAL_MODEL_DIR))
    # 模型已经随包分发，再联网只会去核对版本（还可能卡在镜像限流上），直接离线模式
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    # 离线模式下 huggingface_hub 会打一条“Could not reach the Hub”警告，对使用者没意义
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

# 2. 所有敏感配置只从环境变量读，代码里不出现任何明文
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
AUTH_TOKEN = os.getenv("AUTH_TOKEN", "").strip()
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-flash").strip()
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "chat_memories").strip()
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "1024"))
# 登录账号（第一期固定账号，账号密码都从环境变量读，默认 mia / 0000）
LOGIN_USERNAME = os.getenv("LOGIN_USERNAME", "mia").strip()
LOGIN_PASSWORD = os.getenv("LOGIN_PASSWORD", "0000")
# 登录会话有效期（秒），默认 12 小时
SESSION_TTL_SECONDS = int(os.getenv("SESSION_TTL_SECONDS", str(12 * 3600)))

# 服务监听：便携包被双击时自动选一个没被占用的端口，所以这里只是起始端口
APP_HOST = os.getenv("APP_HOST", "127.0.0.1").strip() or "127.0.0.1"
APP_PORT = int(os.getenv("APP_PORT", "8000"))
# 启动后自动拉起浏览器（便携包默认 1，开发时用 0 免得每跑一次弹一个窗口）
OPEN_BROWSER = os.getenv("OPEN_BROWSER", "0") == "1"

# ================= 记忆（mem0）配置 =================


def _abs_path(raw: str, default: Path) -> Path:
    """相对路径统一按项目根解析，否则从别处双击启动会读到另一个空库。"""
    raw = (raw or "").strip()
    if not raw:
        return default
    path = Path(raw).expanduser()
    return path if path.is_absolute() else (BASE_DIR / path)


# 记忆库落盘目录：用绝对路径，避免换工作目录启动时写到另一个空库里
QDRANT_PATH = _abs_path(os.getenv("QDRANT_PATH", ""), BASE_DIR / "my_qdrant_db")
# 每个用户检索时注入 prompt 的记忆条数
MEMORY_TOP_K = int(os.getenv("MEMORY_TOP_K", "3"))
# 相似度阈值，低于该分数的记忆不注入 prompt，避免带偏回答
MEMORY_MIN_SCORE = float(os.getenv("MEMORY_MIN_SCORE", "0.35"))
# 记忆是否走 LLM 抽取：0=直接存原文（零额外 LLM 调用，最省钱也最稳）
MEMORY_INFER = os.getenv("MEMORY_INFER", "1") == "1"
# 记忆抽取单独使用的模型，留空则沿用主对话模型
MEM0_LLM_MODEL = os.getenv("MEM0_LLM_MODEL", "").strip()
MEM0_LLM_API_KEY = os.getenv("MEM0_LLM_API_KEY", "").strip() or DEEPSEEK_API_KEY
MEM0_LLM_BASE_URL = os.getenv("MEM0_LLM_BASE_URL", "").strip() or DEEPSEEK_BASE_URL
MEM0_LLM_MAX_TOKENS = int(os.getenv("MEM0_LLM_MAX_TOKENS", "1024"))
# 是否把命中的记忆回传前端，默认关闭（记忆属于服务端内部数据，只留日志）
EXPOSE_MEMORIES = os.getenv("EXPOSE_MEMORIES", "0") == "1"

# 时区：给模型注入“今天几号”，默认东八区
APP_TIMEZONE = os.getenv("APP_TIMEZONE", "Asia/Shanghai").strip()
try:
    APP_TZ = ZoneInfo(APP_TIMEZONE)
except Exception:  # 系统缺时区库时退回本机时间
    APP_TZ = None
# 多轮上下文：每次最多带多少条历史消息
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "12"))

# 小库全量注入：单用户记忆不多时，直接把全部记忆塞进 prompt，
# 不依赖向量相似度（“我是谁”这类问法和记忆措辞差得很远，检索会直接漏掉）
MEMORY_FULL_INJECT = os.getenv("MEMORY_FULL_INJECT", "1") == "1"
MEMORY_INJECT_MAX = int(os.getenv("MEMORY_INJECT_MAX", "30"))
# 抽取时追加的指令：强制中文，避免中文提问去匹配英文记忆（跨语言相似度极低）
MEMORY_EXTRACT_PROMPT = os.getenv("MEMORY_EXTRACT_PROMPT", "").strip() or (
    "所有记忆都必须使用简体中文书写（人名、品牌名等专有名词可保留原文）。"
    "每条记忆都是脱离上下文也能独立读懂的完整事实句，例如：用户的名字是 Mia。"
)

logger = logging.getLogger("miachat")
if not logger.handlers:
    # 自己带一个输出端，保证记忆写入/命中日志真的能看到（否则被 root 的 WARNING 过滤）
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)
logger.propagate = False

# 3. 启动即校验（fail fast），缺配置直接报错，不要带着空 Key 跑起来
if not DEEPSEEK_API_KEY:
    raise RuntimeError("缺少 DEEPSEEK_API_KEY，请在项目根目录 .env 中配置")
if not AUTH_TOKEN:
    raise RuntimeError(
        "缺少 AUTH_TOKEN，请在 .env 中配置，可用 "
        'python -c "import secrets;print(secrets.token_urlsafe(32))" 生成'
    )

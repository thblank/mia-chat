import logging
import os
import re
import secrets
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Literal
from urllib.parse import quote
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

# 1. 先加载 .env（必须在导入 mem0/torch 之前设置 HF_ENDPOINT）
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from starlette.responses import HTMLResponse
from openai import OpenAI
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field
from mem0 import Memory

import ocr
import ocr_cloud
from pdf_compressor import (
    MAX_UPLOAD_BYTES,
    PdfCompressError,
    compress_by_level,
    compress_to_size,
)
from pdf_to_ppt import PdfToPptError, convert_to_ppt
from pdf_to_word import PdfToWordError, convert_to_word
from pdf_split import PdfSplitError, pack_zip, split_pdf
from pdf_merge import PdfMergeError, merge_pdfs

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

# ================= 记忆（mem0）配置 =================
# 记忆库落盘目录：用绝对路径，避免换工作目录启动时写到另一个空库里
QDRANT_PATH = Path(os.getenv("QDRANT_PATH", "").strip() or (BASE_DIR / "my_qdrant_db"))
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

app = FastAPI(title="MiaChat Memory Service")


def verify_token(authorization: str | None = Header(default=None)) -> str:
    """校验 Authorization: Bearer <AUTH_TOKEN 或 登录会话令牌>，返回令牌原文。"""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail="缺少或格式错误的 Authorization 头，应为: Bearer <token>",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = authorization[len("Bearer "):].strip()
    # 用 compare_digest 做常数时间比较，避免时序攻击
    if secrets.compare_digest(token.encode("utf-8"), AUTH_TOKEN.encode("utf-8")):
        return token
    # 不是主令牌，再看是不是登录会话令牌
    if _session_user(token) is not None:
        return token
    raise HTTPException(
        status_code=401,
        detail="Token 无效或登录已过期",
        headers={"WWW-Authenticate": "Bearer"},
    )


# ================= 登录会话（进程内存储，服务重启需重新登录，第一期够用） =================
_sessions: dict[str, dict] = {}
_sessions_lock = threading.Lock()


def _create_session(user_id: str) -> str:
    token = secrets.token_urlsafe(32)
    now = time.time()
    with _sessions_lock:
        # 顺手清理过期会话，避免内存一直涨
        for key in [k for k, v in _sessions.items() if v["expires_at"] <= now]:
            _sessions.pop(key, None)
        _sessions[token] = {"user_id": user_id, "expires_at": now + SESSION_TTL_SECONDS}
    return token


def _session_user(token: str) -> str | None:
    """会话令牌有效则返回用户ID，过期或不存在返回 None。"""
    if not token:
        return None
    now = time.time()
    with _sessions_lock:
        item = _sessions.get(token)
        if item is None:
            return None
        if item["expires_at"] <= now:
            _sessions.pop(token, None)
            return None
        return item["user_id"]


def _drop_session(token: str) -> None:
    with _sessions_lock:
        _sessions.pop(token, None)


config = {
    "llm": {
        "provider": "openai",
        "config": {
            # 记忆抽取可以用更便宜的模型，留空则沿用主对话模型
            "model": MEM0_LLM_MODEL or DEEPSEEK_MODEL,
            "api_key": MEM0_LLM_API_KEY,
            "openai_base_url": MEM0_LLM_BASE_URL,
            "max_tokens": MEM0_LLM_MAX_TOKENS,
            "temperature": 0,
        },
    },
    "embedder": {
        "provider": "huggingface",
        "config": {
            "model": "BAAI/bge-small-zh-v1.5",
            "embedding_dims": 512,
        },
    },
    "vector_store": {
        "provider": "qdrant",
        "config": {
            "embedding_model_dims": 512,
            "collection_name": QDRANT_COLLECTION,
            # 绝对路径：保证任何时候启动都落在同一个库文件上
            "path": str(QDRANT_PATH),
        },
    },
}

print("正在初始化记忆系统...")
m = Memory.from_config(config)


# ================= 记忆读写（每个登录用户一份独立记忆，按 user_id 隔离） =================
def _memory_user_id(user_id: str) -> str:
    """mem0 的隔离键：登录用户是谁，记忆就归谁。统一小写，避免 Mia/mia 被当成两个人。"""
    return (user_id or "").strip().lower() or "anonymous"


def _search_memories(query: str, user_id: str) -> list[str]:
    """只检索该用户自己的记忆；低于阈值的直接丢弃。

    mem0 2.x 的 search/get_all 不接受顶层 user_id，必须写成 filters={'user_id': ...}，
    否则会直接抛 ValueError，表现为“永远检索不到记忆”。
    """
    raw = m.search(
        query,
        filters={"user_id": user_id},
        top_k=MEMORY_TOP_K,
        threshold=MEMORY_MIN_SCORE,
    )

    items = raw.get("results", []) if isinstance(raw, dict) else (raw or [])
    memories: list[str] = []
    for item in items:
        score = item.get("score") if isinstance(item, dict) else None
        if score is not None and score < MEMORY_MIN_SCORE:
            continue
        text = ((item.get("memory") or "") if isinstance(item, dict) else "").strip()
        if text:
            memories.append(text)
    return memories


def _all_memories(user_id: str) -> list[str]:
    """列出该用户全部记忆（新在前）。条数很少时，这比向量检索可靠得多。"""
    try:
        raw = m.get_all(filters={"user_id": user_id}, top_k=MEMORY_INJECT_MAX)
    except Exception:
        logger.exception("memory get_all failed user=%s", user_id)
        return []
    items = raw.get("results", []) if isinstance(raw, dict) else (raw or [])
    memories: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        text = (item.get("memory") or "").strip()
        if text:
            memories.append(text)
    return memories


def add_memory_safe(messages: list[dict], user_id: str) -> None:
    """后台写入记忆：先按配置抽取，失败打日志并降级存原文，保证一定落盘。"""
    try:
        result = m.add(
            messages,
            user_id=user_id,
            infer=MEMORY_INFER,
            prompt=MEMORY_EXTRACT_PROMPT,
        )
        added = result.get("results", []) if isinstance(result, dict) else []
        logger.info("memory saved user=%s events=%s", user_id, len(added))
    except Exception:
        logger.exception("memory add failed user=%s, fallback to raw store", user_id)
        try:
            m.add(messages, user_id=user_id, infer=False)
            logger.info("memory saved by fallback user=%s", user_id)
        except Exception:
            logger.exception("memory fallback failed user=%s", user_id)


client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)


class ChatTurn(BaseModel):
    """一轮历史消息（前端回传的上下文，不含本轮输入）。"""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    # user_id 由调用方（Java 端）传入，做基本格式约束，防止脏数据污染向量库
    user_id: str = Field(
        ...,
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_.\-]+$",
        description="业务侧用户ID，例如 user_1001",
    )
    message: str = Field(..., min_length=1, max_length=4000)
    # 最近几轮对话，前端回传；没有就是单轮（兼容老调用方）
    history: list[ChatTurn] = Field(default_factory=list, max_length=40)


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


# ================= 核心接口：聊天（需鉴权） =================
def _build_system_prompt(memories: list[str]) -> str:
    """把当前时间、记忆和对话规则一起交给模型。

    模型自己拿不到实时时间，不注入就会出现“我无法获取实时日期”。
    """
    now = datetime.now(APP_TZ)
    weekday = "一二三四五六日"[now.weekday()]
    parts = [
        "你是一个聪明、真诚的AI助手，默认用简体中文回答。",
        f"当前时间：{now.year}年{now.month}月{now.day}日 星期{weekday} "
        f"{now.hour:02d}:{now.minute:02d}（{APP_TIMEZONE}）。",
        "凡涉及“今天、现在、最近、今年”的问题，一律以这个当前时间为准；"
        "不要声称你无法获取实时日期，也不要凭训练数据编造日期。",
        "用户在本轮对话中明确说过的事实（日期、姓名、偏好等）优先于记忆。",
    ]
    if memories:
        parts.append(
            "以下是你在以往对话中记住的关于该用户的信息（可能过时，冲突时以当前时间和本轮对话为准）："
        )
        parts.extend(f"- {mem}" for mem in memories)
    return "\n".join(parts)


@app.post("/chat", dependencies=[Depends(verify_token)])
def chat_with_ai(req: ChatRequest, background_tasks: BackgroundTasks):
    # 登录用户即记忆归属人：mia 的记忆只有 mia 能检索到
    memory_user = _memory_user_id(req.user_id)
    memories = _search_memories(req.message, memory_user)
    if MEMORY_FULL_INJECT:
        # 把该用户其余记忆也带上：“我是谁”这类问法靠检索基本命中不了
        for text in _all_memories(memory_user):
            if text not in memories:
                memories.append(text)
        memories = memories[:MEMORY_INJECT_MAX]
    if memories:
        # 记忆内容只记录在服务端日志，不回传前端
        logger.info("memory inject user=%s count=%d", memory_user, len(memories))

    system_prompt = _build_system_prompt(memories)

    # 多轮上下文：只取最近 N 条，且必须以 user 开头（否则部分模型会拒绝这种 messages 顺序）
    history = [{"role": turn.role, "content": turn.content} for turn in req.history]
    history = history[-MAX_HISTORY_MESSAGES:]
    while history and history[0]["role"] != "user":
        history.pop(0)

    response = client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            *history,
            {"role": "user", "content": req.message},
        ],
        max_tokens=MAX_TOKENS,
    )
    reply = response.choices[0].message.content

    messages_to_save = [
        {"role": "user", "content": req.message},
        {"role": "assistant", "content": reply},
    ]
    background_tasks.add_task(add_memory_safe, messages_to_save, memory_user)

    payload = {"reply": reply, "user_id": req.user_id, "memory_used": len(memories)}
    if EXPOSE_MEMORIES:
        payload["used_memories"] = memories
    return payload


# ================= 健康检查（不鉴权，不放任何敏感信息） =================
@app.get("/healthz", include_in_schema=False)
def healthz():
    return {"status": "ok"}


# ================= 记忆调试接口（鉴权后可查看某用户落盘了什么） =================
@app.get("/debug/memories", dependencies=[Depends(verify_token)])
def debug_memories(user_id: str):
    """排查用：某个用户在库里到底存了哪些记忆、存在哪个文件里。"""
    memory_user = _memory_user_id(user_id)
    # get_all 同样只认 filters，顶层 user_id 会报 ValueError
    raw = m.get_all(filters={"user_id": memory_user}, top_k=200)
    items = raw.get("results", []) if isinstance(raw, dict) else (raw or [])
    return {
        "user_id": memory_user,
        "collection": QDRANT_COLLECTION,
        "path": str(QDRANT_PATH),
        "count": len(items),
        "memories": [
            {
                "memory": item.get("memory"),
                "created_at": item.get("created_at"),
                "updated_at": item.get("updated_at"),
            }
            for item in items
            if isinstance(item, dict)
        ],
    }


@app.delete("/debug/memories", dependencies=[Depends(verify_token)])
def delete_memories(user_id: str):
    """清空某个用户的全部记忆（只动他自己那一份，不影响其他用户）。"""
    memory_user = _memory_user_id(user_id)
    m.delete_all(user_id=memory_user)
    logger.info("memory cleared user=%s", memory_user)
    return {"user_id": memory_user, "cleared": True}


# ================= 登录接口（第一期固定账号，后续可换成用户表） =================
@app.post("/api/login")
def login(req: LoginRequest):
    username = req.username.strip()
    ok_user = secrets.compare_digest(username.encode("utf-8"), LOGIN_USERNAME.encode("utf-8"))
    ok_pass = secrets.compare_digest(req.password.encode("utf-8"), LOGIN_PASSWORD.encode("utf-8"))
    if not (ok_user and ok_pass):
        # 不区分“用户不存在”和“密码错误”，避免被枚举账号
        raise HTTPException(status_code=401, detail="用户名或密码错误")

    # 发给浏览器的是会话令牌，不是主 AUTH_TOKEN，泄露了也只影响这一个会话
    token = _create_session(LOGIN_USERNAME)
    return {"user_id": LOGIN_USERNAME, "token": token, "expires_in": SESSION_TTL_SECONDS}


@app.post("/api/logout")
def logout(token: str = Depends(verify_token)):
    _drop_session(token)  # 主令牌本来就不在会话表里，删不到也不影响
    return {"ok": True}


@app.get("/api/me")
def me(token: str = Depends(verify_token)):
    """前端用它判断当前是否还处于登录态。"""
    user_id = _session_user(token)
    return {
        "user_id": user_id or LOGIN_USERNAME,
        "auth": "session" if user_id else "token",
        "logged_in": user_id is not None,
    }


# ================= PDF 压缩工具（页面不鉴权，压缩接口需鉴权） =================
def _compressed_filename(filename: str | None) -> str:
    """original.pdf -> original_compressed.pdf"""
    name = Path(filename or "document.pdf").stem or "document"
    return f"{name}_compressed.pdf"


def _ppt_filename(filename: str | None) -> str:
    """original.pdf -> original.pptx"""
    name = Path(filename or "document.pdf").stem or "document"
    return f"{name}.pptx"


def _word_filename(filename: str | None) -> str:
    """original.pdf -> original.docx"""
    name = Path(filename or "document.pdf").stem or "document"
    return f"{name}.docx"


def _safe_basename(name: str | None, fallback: str) -> str:
    """输出名清洗：去掉路径分隔符和 Windows 非法字符。"""
    raw = (name or "").strip() or fallback
    raw = re.sub(r'[\\/:*?"<>|\r\n\t]', "_", raw)
    return raw[:80] or fallback


@app.post("/api/pdf/compress", dependencies=[Depends(verify_token)])
def compress_pdf(
    file: UploadFile = File(..., description="待压缩的 PDF 文件"),
    mode: Literal["size", "quality"] = Form("size", description="size=按体积，quality=按品质"),
    target_mb: float | None = Form(None, description="目标体积（MB），按体积压缩时必填"),
    level: Literal["high", "medium", "low"] = Form("medium", description="按品质压缩时的档位"),
):
    # 多读 1 字节用于判断是否超限，避免把超大文件整份读进内存
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"文件超过 {MAX_UPLOAD_BYTES // 1024 // 1024}MB 上限",
        )

    try:
        if mode == "size":
            if target_mb is None or target_mb <= 0:
                raise HTTPException(status_code=422, detail="按体积压缩需要提供大于 0 的目标体积")
            result = compress_to_size(data, int(target_mb * 1024 * 1024))
        else:
            result = compress_by_level(data, level)
    except PdfCompressError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # 压缩结果直接以字节流返回，服务端不落盘，压缩率等信息走响应头
    headers = {
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(_compressed_filename(file.filename))}",
        "X-Original-Size": str(len(data)),
        "X-Compressed-Size": str(len(result.data)),
        "X-Compress-Mode": result.mode,
        "X-Compress-Reached": "1" if result.reached else "0",
        "X-Compress-Dpi": str(result.dpi),
        "X-Compress-Quality": str(result.quality),
    }
    return Response(content=result.data, media_type="application/pdf", headers=headers)


@app.post("/api/pdf/to-ppt", dependencies=[Depends(verify_token)])
def pdf_to_ppt(
    file: UploadFile = File(..., description="待转换的 PDF 文件"),
    level: Literal["high", "medium", "low"] = Form("medium", description="图片质量档位"),
    page_from: int | None = Form(None, description="起始页（1 起，含）"),
    page_to: int | None = Form(None, description="结束页（含）"),
):
    # 多读 1 字节用于判断是否超限，避免把超大文件整份读进内存
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"文件超过 {MAX_UPLOAD_BYTES // 1024 // 1024}MB 上限",
        )

    try:
        result = convert_to_ppt(data, level=level, page_from=page_from, page_to=page_to)
    except PdfToPptError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # 结果直接以字节流返回，服务端不落盘；页数/体积走响应头给前端展示
    headers = {
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(_ppt_filename(file.filename))}",
        "X-Ppt-Pages": str(result.pages),
        "X-Ppt-Size": str(len(result.data)),
        "X-Pdf-Size": str(len(data)),
        "X-Ppt-Dpi": str(result.dpi),
        "X-Ppt-Quality": str(result.quality),
    }
    return Response(
        content=result.data,
        media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        headers=headers,
    )


@app.post("/api/pdf/to-word", dependencies=[Depends(verify_token)])
def pdf_to_word(
    file: UploadFile = File(..., description="待转换的 PDF 文件"),
    include_images: bool = Form(True, description="是否把页面里的图片一起带进 Word"),
    ocr_engine: Literal["off", "local", "ai"] = Form(
        "off",
        description="图片文字识别方式：off=不识别，local=本机免费 OCR，ai=DeepSeek 云端识别（按页计费）",
    ),
):
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"文件超过 {MAX_UPLOAD_BYTES // 1024 // 1024}MB 上限",
        )

    try:
        result = convert_to_word(data, include_images=include_images, ocr_engine=ocr_engine)
    except PdfToWordError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    headers = {
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(_word_filename(file.filename))}",
        "X-Word-Pages": str(result.pages),
        "X-Word-Paragraphs": str(result.paragraphs),
        "X-Word-Images": str(result.images),
        "X-Word-Ocr-Pages": str(result.ocr_pages),
        "X-Word-Ocr-Blocks": str(result.ocr_blocks),
        "X-Word-Cloud-Pages": str(result.cloud_pages),
        "X-Word-Size": str(len(result.data)),
        "X-Pdf-Size": str(len(data)),
    }
    return Response(
        content=result.data,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers=headers,
    )


@app.get("/api/pdf/ocr", dependencies=[Depends(verify_token)])
def ocr_status():
    """告诉前端两个识别引擎各自能不能用，不能用时把原因一并带回，避免白转一车。"""
    local_ok, local_reason = ocr.available()
    cloud_ok, cloud_reason = ocr_cloud.available()
    return {
        # 旧字段保留：早期前端只关心本机 OCR
        "available": local_ok,
        "reason": local_reason,
        "local": {"available": local_ok, "reason": local_reason},
        "cloud": {"available": cloud_ok, "reason": cloud_reason},
    }


@app.post("/api/pdf/split", dependencies=[Depends(verify_token)])
def split_pdf_api(
    file: UploadFile = File(..., description="待拆分的 PDF 文件"),
    mode: Literal["fixed", "range", "equal", "bookmark"] = Form("fixed", description="拆分方式"),
    pages_per_file: int = Form(1, description="按固定页数拆分时每份多少页"),
    ranges: str = Form("", description="自定义范围，例如 1-3,5,7-9"),
    parts: int = Form(2, description="均分成几份"),
    page_from: int = Form(0, description="只拆分这个范围内的页，0=从第 1 页"),
    page_to: int = Form(0, description="0=到最后一页"),
):
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"文件超过 {MAX_UPLOAD_BYTES // 1024 // 1024}MB 上限",
        )

    stem = Path(file.filename or "document.pdf").stem or "document"
    try:
        split_parts = split_pdf(
            data,
            stem=stem,
            mode=mode,
            pages_per_file=pages_per_file,
            ranges=ranges,
            parts=parts,
            page_from=page_from or None,
            page_to=page_to or None,
        )
        # 拆出来可能是几十个文件，浏览器只能一次下一个，统一打包 zip
        archive = pack_zip(split_parts)
    except PdfSplitError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    zip_stem = _safe_basename(stem + "_split", "split")
    headers = {
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(zip_stem + '.zip')}",
        "X-Split-Parts": str(len(split_parts)),
        "X-Split-Pages": str(max(part.page_to for part in split_parts)),
        "X-Zip-Size": str(len(archive)),
        "X-Pdf-Size": str(len(data)),
    }
    return Response(content=archive, media_type="application/zip", headers=headers)


@app.post("/api/pdf/merge", dependencies=[Depends(verify_token)])
def merge_pdf_api(
    files: list[UploadFile] = File(..., description="按顺序合并的 PDF 文件"),
    page_from: list[int] = Form(default=[], description="每份的起始页，0=从头"),
    page_to: list[int] = Form(default=[], description="每份的结束页，0=到末尾"),
    filename: str = Form("合并文档", description="输出文件名（不含扩展名）"),
):
    if not files:
        raise HTTPException(status_code=400, detail="请至少上传一份 PDF")

    items: list[tuple[bytes, int | None, int | None]] = []
    for index, item in enumerate(files):
        data = item.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"第 {index + 1} 份文件超过 {MAX_UPLOAD_BYTES // 1024 // 1024}MB 上限",
            )
        start = page_from[index] if index < len(page_from) else 0
        end = page_to[index] if index < len(page_to) else 0
        items.append((data, start or None, end or None))

    try:
        result = merge_pdfs(items)
    except PdfMergeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    stem = _safe_basename(filename, "merged")
    headers = {
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(stem + '.pdf')}",
        "X-Merge-Files": str(result.files),
        "X-Merge-Pages": str(result.pages),
        "X-Merge-Size": str(len(result.data)),
    }
    return Response(content=result.data, media_type="application/pdf", headers=headers)


# ================= 前端页面（页面本身不鉴权，因为要能被浏览器打开） =================
# 站点图标：Mia 让人想到「喵」，画一只猫。
# 浏览器打开任意页面都会自动请求 /favicon.ico，所以两个路径指向同一张图；
# 页面里的 <link> 由 _render_page 统一注入，不必每个 html 各写一份。
FAVICON_SVG = (
    b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    b'<rect width="32" height="32" rx="8" fill="#2f6bff"/>'
    # 两只尖耳，和圆脸同为白色，拼出猫头剪影
    b'<path d="M9.2 15.5V7.4l6.4 4.2zM22.8 15.5V7.4l-6.4 4.2z" fill="#fff"/>'
    b'<circle cx="16" cy="17.5" r="8" fill="#fff"/>'
    b'<circle cx="12.9" cy="16.4" r="1.6" fill="#2f6bff"/>'
    b'<circle cx="19.1" cy="16.4" r="1.6" fill="#2f6bff"/>'
    b'</svg>'
)
FAVICON_LINK = '<link rel="icon" href="/favicon.svg" type="image/svg+xml">'


@app.get("/favicon.svg")
@app.get("/favicon.ico")
def favicon():
    """站点图标。不鉴权，否则浏览器标签页上根本拿不到。"""
    return Response(
        content=FAVICON_SVG,
        media_type="image/svg+xml",
        headers={"Cache-Control": "public, max-age=3600"},
    )


def _render_page(filename: str) -> HTMLResponse:
    """读取并返回静态页面，避免每个路由重复写 open。"""
    with open(BASE_DIR / filename, "r", encoding="utf-8") as f:
        html = f.read()
    # 统一注入图标链接，不用逐页改 html
    if "</head>" in html:
        html = html.replace("</head>", f"{FAVICON_LINK}</head>", 1)
    return HTMLResponse(content=html)


@app.get("/")
def get_home():
    """首页：只做功能入口，不放任何业务逻辑。"""
    return _render_page("home.html")


@app.get("/login")
def get_login_page():
    """登录页。"""
    return _render_page("login.html")


@app.get("/chat")
def get_chat_page():
    """聊天页。与 POST /chat 接口同路径但方法不同，互不影响。"""
    return _render_page("index.html")


@app.get("/pdf")
def get_pdf_tool():
    """PDF 压缩页。"""
    return _render_page("pdf_tool.html")


@app.get("/pdf2ppt")
def get_pdf2ppt_tool():
    """PDF 转 PPT 页。"""
    return _render_page("pdf2ppt.html")


@app.get("/pdf2word")
def get_pdf2word_tool():
    """PDF 转 Word 页。"""
    return _render_page("pdf2word.html")


@app.get("/pdfsplit")
def get_pdfsplit_tool():
    """PDF 拆分页。"""
    return _render_page("pdfsplit.html")


@app.get("/pdfmerge")
def get_pdfmerge_tool():
    """PDF 合并页。"""
    return _render_page("pdfmerge.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
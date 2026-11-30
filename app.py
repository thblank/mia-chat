import os
import secrets
import threading
import time
from pathlib import Path
from typing import Literal
from urllib.parse import quote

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

from pdf_compressor import (
    MAX_UPLOAD_BYTES,
    PdfCompressError,
    compress_by_level,
    compress_to_size,
)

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
            "model": DEEPSEEK_MODEL,
            "api_key": DEEPSEEK_API_KEY,
            "openai_base_url": DEEPSEEK_BASE_URL,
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
            "path": "./my_qdrant_db",
        },
    },
}

print("正在初始化记忆系统...")
m = Memory.from_config(config)

client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)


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


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


# ================= 核心接口：聊天（需鉴权） =================
@app.post("/chat", dependencies=[Depends(verify_token)])
def chat_with_ai(req: ChatRequest, background_tasks: BackgroundTasks):
    results = m.search(req.message, filters={"user_id": req.user_id}, top_k=3)
    memories = [item["memory"] for item in results.get("results", [])]

    system_prompt = "你是一个聪明的AI助手。"
    if memories:
        system_prompt += "\n以下是你记住的关于该用户的信息：\n" + "\n".join(memories)

    response = client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": req.message},
        ],
        max_tokens=MAX_TOKENS,
    )
    reply = response.choices[0].message.content

    messages_to_save = [
        {"role": "user", "content": req.message},
        {"role": "assistant", "content": reply},
    ]
    background_tasks.add_task(m.add, messages_to_save, user_id=req.user_id)

    return {"reply": reply, "used_memories": memories, "user_id": req.user_id}


# ================= 健康检查（不鉴权，不放任何敏感信息） =================
@app.get("/healthz", include_in_schema=False)
def healthz():
    return {"status": "ok"}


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


# ================= 前端页面（页面本身不鉴权，因为要能被浏览器打开） =================
def _render_page(filename: str) -> HTMLResponse:
    """读取并返回静态页面，避免每个路由重复写 open。"""
    with open(BASE_DIR / filename, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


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


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
"""鉴权：主令牌 + 登录会话令牌。

浏览器拿到的是会话令牌，不是主 AUTH_TOKEN——泄露了也只影响当前这一个会话，
而且服务重启即全部失效（会话表在进程内存里）。
"""

import secrets
import threading
import time

from fastapi import Header, HTTPException

from .config import AUTH_TOKEN, SESSION_TTL_SECONDS

# 进程内会话表：token -> {"user_id": str, "expires_at": float}
_sessions: dict[str, dict] = {}
_sessions_lock = threading.Lock()


def create_session(user_id: str) -> str:
    """签发一个会话令牌。"""
    token = secrets.token_urlsafe(32)
    now = time.time()
    with _sessions_lock:
        # 顺手清理过期会话，避免内存一直涨
        for key in [k for k, v in _sessions.items() if v["expires_at"] <= now]:
            _sessions.pop(key, None)
        _sessions[token] = {"user_id": user_id, "expires_at": now + SESSION_TTL_SECONDS}
    return token


def session_user(token: str) -> str | None:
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


def drop_session(token: str) -> None:
    with _sessions_lock:
        _sessions.pop(token, None)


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
    if session_user(token) is not None:
        return token
    raise HTTPException(
        status_code=401,
        detail="Token 无效或登录已过期",
        headers={"WWW-Authenticate": "Bearer"},
    )

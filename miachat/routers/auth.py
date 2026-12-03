"""登录相关接口（第一期固定账号，后续可换成用户表）。"""

import secrets

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from ..core.auth import create_session, drop_session, session_user, verify_token
from ..core.config import LOGIN_PASSWORD, LOGIN_USERNAME, SESSION_TTL_SECONDS

router = APIRouter(prefix="/api", tags=["auth"])


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


@router.post("/login")
def login(req: LoginRequest):
    username = req.username.strip()
    ok_user = secrets.compare_digest(username.encode("utf-8"), LOGIN_USERNAME.encode("utf-8"))
    ok_pass = secrets.compare_digest(req.password.encode("utf-8"), LOGIN_PASSWORD.encode("utf-8"))
    if not (ok_user and ok_pass):
        # 不区分“用户不存在”和“密码错误”，避免被枚举账号
        raise HTTPException(status_code=401, detail="用户名或密码错误")

    # 发给浏览器的是会话令牌，不是主 AUTH_TOKEN，泄露了也只影响这一个会话
    token = create_session(LOGIN_USERNAME)
    return {"user_id": LOGIN_USERNAME, "token": token, "expires_in": SESSION_TTL_SECONDS}


@router.post("/logout")
def logout(token: str = Depends(verify_token)):
    drop_session(token)  # 主令牌本来就不在会话表里，删不到也不影响
    return {"ok": True}


@router.get("/me")
def me(token: str = Depends(verify_token)):
    """前端用它判断当前是否还处于登录态。"""
    user_id = session_user(token)
    return {
        "user_id": user_id or LOGIN_USERNAME,
        "auth": "session" if user_id else "token",
        "logged_in": user_id is not None,
    }

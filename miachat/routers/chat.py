"""核心接口：聊天 + 记忆调试。"""

from datetime import datetime
from typing import Literal

from fastapi import APIRouter, BackgroundTasks, Depends
from pydantic import BaseModel, ConfigDict, Field

from ..core.auth import verify_token
from ..core.config import (
    APP_TIMEZONE,
    APP_TZ,
    DEEPSEEK_MODEL,
    EXPOSE_MEMORIES,
    MAX_HISTORY_MESSAGES,
    MAX_TOKENS,
    MEMORY_FULL_INJECT,
    MEMORY_INJECT_MAX,
    QDRANT_COLLECTION,
    QDRANT_PATH,
    logger,
)
from ..services import memory
from ..services.llm import client

router = APIRouter(tags=["chat"])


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


@router.post("/chat", dependencies=[Depends(verify_token)])
def chat_with_ai(req: ChatRequest, background_tasks: BackgroundTasks):
    # 登录用户即记忆归属人：mia 的记忆只有 mia 能检索到
    memory_user = memory.memory_user_id(req.user_id)
    memories = memory.search_memories(req.message, memory_user)
    if MEMORY_FULL_INJECT:
        # 把该用户其余记忆也带上：“我是谁”这类问法靠检索基本命中不了
        for text in memory.all_memories(memory_user):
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
    background_tasks.add_task(memory.add_memory_safe, messages_to_save, memory_user)

    payload = {"reply": reply, "user_id": req.user_id, "memory_used": len(memories)}
    if EXPOSE_MEMORIES:
        payload["used_memories"] = memories
    return payload


@router.get("/debug/memories", dependencies=[Depends(verify_token)])
def debug_memories(user_id: str):
    """排查用：某个用户在库里到底存了哪些记忆、存在哪个文件里。"""
    memory_user = memory.memory_user_id(user_id)
    items = memory.list_raw(memory_user)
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
        ],
    }


@router.delete("/debug/memories", dependencies=[Depends(verify_token)])
def delete_memories(user_id: str):
    """清空某个用户的全部记忆（只动他自己那一份，不影响其他用户）。"""
    memory_user = memory.memory_user_id(user_id)
    memory.clear_memories(memory_user)
    return {"user_id": memory_user, "cleared": True}

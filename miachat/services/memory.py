"""mem0 记忆读写：每个登录用户一份独立记忆，按 user_id 隔离。

注意 mem0 2.x 的接口不一致：search/get_all 只认 filters，add/delete_all 收顶层参数。
写错不会报错到调用方，而是表现为“永远检索不到记忆”，所以这里统一包了一层。
"""

from mem0 import Memory

from ..core.config import (
    DEEPSEEK_MODEL,
    MEM0_LLM_API_KEY,
    MEM0_LLM_BASE_URL,
    MEM0_LLM_MAX_TOKENS,
    MEM0_LLM_MODEL,
    MEMORY_EXTRACT_PROMPT,
    MEMORY_INFER,
    MEMORY_INJECT_MAX,
    MEMORY_MIN_SCORE,
    MEMORY_TOP_K,
    QDRANT_COLLECTION,
    QDRANT_PATH,
    logger,
)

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


def memory_user_id(user_id: str) -> str:
    """mem0 的隔离键：登录用户是谁，记忆就归谁。统一小写，避免 Mia/mia 被当成两个人。"""
    return (user_id or "").strip().lower() or "anonymous"


def search_memories(query: str, user_id: str) -> list[str]:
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


def all_memories(user_id: str) -> list[str]:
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


def list_raw(user_id: str, top_k: int = 200) -> list[dict]:
    """调试用：原样返回该用户的记忆条目（含时间戳）。"""
    # get_all 同样只认 filters，顶层 user_id 会报 ValueError
    raw = m.get_all(filters={"user_id": user_id}, top_k=top_k)
    items = raw.get("results", []) if isinstance(raw, dict) else (raw or [])
    return [item for item in items if isinstance(item, dict)]


def clear_memories(user_id: str) -> None:
    """清空某个用户的全部记忆（只动他自己那一份，不影响其他用户）。"""
    m.delete_all(user_id=user_id)
    logger.info("memory cleared user=%s", user_id)

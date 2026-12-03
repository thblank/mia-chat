"""MiaChat 记忆聊天服务。

包内分层：
- core/     配置与鉴权等横切能力
- services/ 无状态的业务实现（PDF 转换、OCR、记忆读写）
- routers/   HTTP 接口层，只做参数校验和响应组装
- web/       前端页面
"""

# 先加载配置：config 里会读 .env 并设置 HF_ENDPOINT，
# 必须抢在 mem0 / torch / huggingface 这些库导入之前生效，否则镜像地址不起作用。
from .core import config  # noqa: F401

__all__ = ["config"]

"""FastAPI 应用装配：只负责建实例、挂路由、定义健康检查。

业务实现分别落在：
- routers/  接口定义
- services/ 转换与记忆逻辑
"""

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from .core.config import WEB_DIR
from .routers import auth, chat, pages, pdf

app = FastAPI(title="MiaChat Memory Service")

# 静态资源：全站公共的 app.css 放在这里，改一次所有页面同步生效
app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")

app.include_router(auth.router)
app.include_router(chat.router)
app.include_router(pdf.router)
app.include_router(pages.router)


@app.get("/healthz", include_in_schema=False)
def healthz():
    """健康检查（不鉴权，不放任何敏感信息）。"""
    return {"status": "ok"}

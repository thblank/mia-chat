"""前端页面：页面本身不鉴权，因为要能被浏览器直接打开。"""

from fastapi import APIRouter
from fastapi.responses import Response
from starlette.responses import HTMLResponse

from ..core.config import WEB_DIR

router = APIRouter(tags=["pages"])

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


@router.get("/favicon.svg")
@router.get("/favicon.ico")
def favicon():
    """站点图标。不鉴权，否则浏览器标签页上根本拿不到。"""
    return Response(
        content=FAVICON_SVG,
        media_type="image/svg+xml",
        headers={"Cache-Control": "public, max-age=3600"},
    )


def _render_page(filename: str) -> HTMLResponse:
    """读取并返回静态页面，避免每个路由重复写 open。"""
    with open(WEB_DIR / filename, "r", encoding="utf-8") as f:
        html = f.read()
    # 统一注入图标链接，不用逐页改 html
    if "</head>" in html:
        html = html.replace("</head>", f"{FAVICON_LINK}</head>", 1)
    return HTMLResponse(content=html)


@router.get("/")
def get_home():
    """首页：只做功能入口，不放任何业务逻辑。"""
    return _render_page("home.html")


@router.get("/login")
def get_login_page():
    """登录页。"""
    return _render_page("login.html")


@router.get("/chat")
def get_chat_page():
    """聊天页。与 POST /chat 接口同路径但方法不同，互不影响。"""
    return _render_page("index.html")


@router.get("/pdf")
def get_pdf_tool():
    """PDF 压缩页。"""
    return _render_page("pdf_tool.html")


@router.get("/pdf2ppt")
def get_pdf2ppt_tool():
    """PDF 转 PPT 页。"""
    return _render_page("pdf2ppt.html")


@router.get("/pdf2word")
def get_pdf2word_tool():
    """PDF 转 Word 页。"""
    return _render_page("pdf2word.html")


@router.get("/pdfsplit")
def get_pdfsplit_tool():
    """PDF 拆分页。"""
    return _render_page("pdfsplit.html")


@router.get("/pdfmerge")
def get_pdfmerge_tool():
    """PDF 合并页。"""
    return _render_page("pdfmerge.html")

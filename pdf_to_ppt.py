"""PDF 转 PPT（图片版）：把每页渲染成图片，铺满一页幻灯片。

为什么不抽文字重建版面：PDF 的排版是绝对定位的，抽文字重排会打乱表格、多栏、
文本框位置，还原度远不如直接出图。图片版换来 100% 版式保真，代价是文字不可编辑。
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import pymupdf
from pptx import Presentation
from pptx.util import Emu

# 单文件体积上限，与压缩工具保持一致
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
# 单次最多转多少页：再往上 pptx 体积会很大，请求也容易超时
MAX_PAGES = 200

# 图片质量三档：level -> (render_dpi, jpeg_quality)
QUALITY_LEVELS: dict[str, tuple[int, int]] = {
    "high": (200, 92),    # 投影/打印用
    "medium": (150, 85),  # 默认，屏幕演示足够
    "low": (96, 72),      # 文件最小，快速预览
}

QUALITY_LABELS = {
    "high": "高清（200 DPI）",
    "medium": "标准品质（150 DPI）",
    "low": "小体积（96 DPI）",
}

# 1pt = 12700 EMU（1 inch = 72pt = 914400 EMU）
EMU_PER_PT = 12700


class PdfToPptError(Exception):
    """转换失败，由上层转成 4xx 响应。"""


@dataclass(frozen=True)
class PptResult:
    data: bytes
    pages: int
    dpi: int
    quality: int
    width_px: int
    height_px: int


def _open(src: bytes) -> pymupdf.Document:
    """打开并校验 PDF，异常统一转成 PdfToPptError。调用方负责 close()。"""
    if not src.startswith(b"%PDF-"):
        raise PdfToPptError("上传的文件不是有效的 PDF")
    try:
        doc = pymupdf.open(stream=src, filetype="pdf")
    except Exception as exc:  # PyMuPDF 异常类型比较杂，统一兜住
        raise PdfToPptError(f"PDF 解析失败：{exc}") from exc

    if doc.needs_pass:
        doc.close()
        raise PdfToPptError("不支持加密或带密码的 PDF")
    if doc.page_count == 0:
        doc.close()
        raise PdfToPptError("PDF 没有任何页面")
    return doc


def _resolve_range(total: int, page_from: int | None, page_to: int | None) -> tuple[int, int]:
    """把 1-based 的页码范围收敛到合法区间。"""
    start = page_from if page_from and page_from > 0 else 1
    end = page_to if page_to and page_to > 0 else total
    start = min(start, total)
    end = min(end, total)
    if start > end:
        raise PdfToPptError(f"页码范围不合法：{start}-{end}")
    if end - start + 1 > MAX_PAGES:
        raise PdfToPptError(f"单次最多转换 {MAX_PAGES} 页，请先拆分 PDF 或缩小页码范围")
    return start, end


def convert_to_ppt(
    src: bytes,
    level: str = "medium",
    page_from: int | None = None,
    page_to: int | None = None,
) -> PptResult:
    """把 PDF 的指定页转成 PPTX（一页幻灯片 = 一张铺满的页面图片）。"""
    dpi, quality = QUALITY_LEVELS.get(level, QUALITY_LEVELS["medium"])
    doc = _open(src)
    try:
        start, end = _resolve_range(doc.page_count, page_from, page_to)

        # 幻灯片尺寸沿用首页的物理尺寸（pt → EMU），保证横向/纵向都与原件一致
        basis = doc[start - 1].rect
        prs = Presentation()
        prs.slide_width = Emu(int(round(basis.width * EMU_PER_PT)))
        prs.slide_height = Emu(int(round(basis.height * EMU_PER_PT)))
        slide_w, slide_h = prs.slide_width, prs.slide_height
        blank_layout = prs.slide_layouts[6]  # 空白版式，不带占位符

        width_px = height_px = 0
        for page_no in range(start - 1, end):
            page = doc[page_no]
            pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
            jpeg = pix.tobytes("jpeg", jpg_quality=quality)
            width_px, height_px = pix.width, pix.height
            pix = None  # 及时释放像素缓冲，大文档下很关键

            # 不同页的宽高比可能不一致：等比缩放后居中，不裁切内容
            scale = min(slide_w / width_px, slide_h / height_px)
            pic_w = int(round(width_px * scale))
            pic_h = int(round(height_px * scale))
            slide = prs.slides.add_slide(blank_layout)
            slide.shapes.add_picture(
                io.BytesIO(jpeg),
                (slide_w - pic_w) // 2,
                (slide_h - pic_h) // 2,
                width=pic_w,
                height=pic_h,
            )

        buf = io.BytesIO()
        prs.save(buf)
        return PptResult(
            data=buf.getvalue(),
            pages=end - start + 1,
            dpi=dpi,
            quality=quality,
            width_px=width_px,
            height_px=height_px,
        )
    except PdfToPptError:
        raise
    except Exception as exc:
        raise PdfToPptError(f"转换为 PPT 失败：{exc}") from exc
    finally:
        doc.close()

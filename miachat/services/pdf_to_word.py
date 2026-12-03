"""PDF 转 Word：按 PDF 的文字块重建段落，可选把图片里的文字识别成正文。

三条路径：
1. PDF 自带文字层（Word/LaTeX 导出的 PDF）→ 直接取文字块，字号/加粗/斜体照搬；
2. 扫描件或插图 → 用本机 Windows 自带 OCR 识别，免费、离线、不出网；
3. 扫描件 → 用 DeepSeek 云端 OCR 识别，精度更高、能还原标题层级，按页计费。

不是"截图塞进 Word"，也不是"像素级还原"：PDF 是绝对定位排版，转成流式的 docx
后行宽会随页面重排。表格会退化成制表符分隔的段落——可编辑、可搜索，这是纯文本
转换的合理边界。
"""

from __future__ import annotations

import io
import re
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

import pymupdf
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt
from PIL import Image

from . import ocr, ocr_cloud

MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_PAGES = 200
# 开 OCR 时页数上限：每页识别要零点几秒，太多页会让请求超时
MAX_OCR_PAGES = 50
# OCR 回退渲染精度：PDF 里取不到原图时（矢量页、多图叠加）才走这条路
OCR_DPI = 300
# 内嵌原图的像素量下限，太小的缩略图宁可重新渲染放大
MIN_OCR_SOURCE_PIXELS = 600 * 400
# 单页最多 OCR 多少块图，防止图文混排页拖垮耗时
MAX_OCR_REGIONS_PER_PAGE = 6
# 单页内嵌多少个位图（插入 Word 用），避免扫描件把 docx 撑爆
MAX_IMAGES_PER_PAGE = 4
# 能直接当 OCR 输入的位图格式（JBIG2/CCITT 等扫描压缩格式不支持）
_OCR_IMAGE_EXTS = {"png", "jpeg", "jpg", "bmp"}
# 支持的识别方式：不识别 / 本机免费 / DeepSeek 云端付费
_OCR_ENGINES = {"off", "local", "ai"}
# 云端单批页数：服务端 180 秒就掐断，单页约 7 秒，10 页留给网络抖动足够余量
CLOUD_BATCH_PAGES = 10
# 账号允许 15 个并发识别，取一半避免把配额吃满
CLOUD_CONCURRENCY = 3
# 云端识别单次最多多少页：按页计费，太多页既贵又容易把请求拖过超时
MAX_CLOUD_PAGES = 60
# 云端返回的 Markdown 标题层级 → docx 字号
_CLOUD_LEVEL_SIZES = {1: 20.0, 2: 17.0, 3: 15.0, 4: 13.5, 5: 12.5, 6: 12.0}

# 输入文本里判定 CJK 的范围
_CJK = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")


class PdfToWordError(Exception):
    """转换失败，由上层转成 4xx 响应。"""


@dataclass(frozen=True)
class WordResult:
    data: bytes
    pages: int
    paragraphs: int
    images: int
    ocr_pages: int = 0
    ocr_blocks: int = 0
    cloud_pages: int = 0


@dataclass
class _Piece:
    """一段待写入 docx 的内容，先收集再按纵向位置排序，保证阅读顺序。"""

    top: float
    text: str
    size: float
    bold: bool = False
    italic: bool = False
    font: str = "宋体"
    heading: bool = False
    from_ocr: bool = False


def _open(src: bytes) -> pymupdf.Document:
    """打开并校验 PDF，异常统一转成 PdfToWordError。调用方负责 close()。"""
    if not src.startswith(b"%PDF-"):
        raise PdfToWordError("上传的文件不是有效的 PDF")
    try:
        doc = pymupdf.open(stream=src, filetype="pdf")
    except Exception as exc:
        raise PdfToWordError(f"PDF 解析失败：{exc}") from exc

    if doc.needs_pass:
        doc.close()
        raise PdfToWordError("不支持加密或带密码的 PDF")
    if doc.page_count == 0:
        doc.close()
        raise PdfToWordError("PDF 没有任何页面")
    return doc


def _clean_font_name(name: str | None) -> str:
    """PDF 里的字体名常带 'ABCDEF+' 子集前缀和样式后缀，统一洗掉。"""
    raw = (name or "").split("+")[-1].split(",")[0].split("-")[0].strip()
    if not raw or raw.lower() in {"regular", "normal", "book"}:
        return ""
    # 只保留字母数字，避免把奇怪的内部名写进 docx
    raw = re.sub(r"[^A-Za-z\u4e00-\u9fff ]", "", raw).strip()
    return raw


def _pick_font_name(text: str, spans: list[dict]) -> str:
    """中文优先用宋体、西文用原始字体名，保证 Word 里不会变成方块。"""
    if _CJK.search(text):
        return "宋体"
    for span in spans:
        name = _clean_font_name(span.get("font"))
        if name and not _CJK.search(name):
            return name
    return "Arial"


def _apply_run_style(run, size: float, bold: bool, italic: bool, font_name: str) -> None:
    run.font.size = Pt(round(size, 1) if size > 0 else 10.5)
    run.bold = bold
    run.italic = italic
    run.font.name = font_name
    # 中西文字体分别设置，否则 Word 里中文会回退成默认字体
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:eastAsia"), font_name)


def _block_to_piece(block: dict) -> _Piece | None:
    """把一个文字块转成待写入段落；空块返回 None。"""
    lines = block.get("lines") or []
    pieces: list[str] = []
    sizes: list[float] = []
    spans_all: list[dict] = []
    bold_hits = italic_hits = span_total = 0

    for line in lines:
        spans = line.get("spans") or []
        for span in spans:
            text = span.get("text") or ""
            if not text:
                continue
            # 西文换行处补空格，中文直接拼接，避免出现多余空白
            if pieces and text[:1].isascii() and text[:1].isalnum() and pieces[-1][-1:].isascii():
                pieces.append(" ")
            pieces.append(text)
            size = float(span.get("size") or 0)
            if size > 0:
                sizes.append(size)
            spans_all.append(span)
            span_total += 1
            flags = int(span.get("flags") or 0)
            bold_hits += 1 if flags & 16 else 0     # PyMuPDF: bit 4 = 粗体
            italic_hits += 1 if flags & 2 else 0    # PyMuPDF: bit 1 = 斜体

    text = "".join(pieces).strip()
    if not text:
        return None

    size = max(sizes) if sizes else 10.5
    return _Piece(
        top=float((block.get("bbox") or (0, 0, 0, 0))[1]),
        text=text,
        size=size,
        bold=bold_hits > span_total / 2 or size >= 15,
        italic=italic_hits > span_total / 2,
        font=_pick_font_name(text, spans_all),
        # 大字号多半是标题：加粗一点，并留出段后间距
        heading=size >= 15,
    )


def _to_ocr_png(data: bytes, ext: str) -> bytes:
    """把内嵌位图统一成 OCR 能吃的 PNG（顺带把带透明通道的图撞到白底）。"""
    if ext.lower() == "png":
        try:
            with Image.open(io.BytesIO(data)) as probe:
                if probe.mode in {"RGB", "L"}:
                    return data
        except Exception:
            pass
    with Image.open(io.BytesIO(data)) as img:
        if img.mode in {"RGBA", "LA", "P"}:
            rgba = img.convert("RGBA")
            canvas = Image.new("RGB", rgba.size, "white")
            canvas.paste(rgba, mask=rgba.split()[-1])
            img = canvas
        else:
            img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()


def _embedded_image_png(page: pymupdf.Page, rect: pymupdf.Rect | None) -> bytes | None:
    """能直接拿到区域的原始位图就返回它。

    实测比重新渲染更准：PDF 里的图往往已是扫描时的原始分辨率，
    按 dpi 重渲染会二次缩放和压缩，把字形边缘磨糊。
    """
    try:
        images = page.get_images(full=True)
    except Exception:
        return None
    if not images:
        return None

    target = rect if rect is not None else page.rect
    need = target.width * target.height
    if need <= 0:
        return None

    for img in images:
        xref = img[0]
        try:
            rects = page.get_image_rects(xref)
        except Exception:
            continue
        if not rects:
            continue
        shown = (rects[0] & target) if rect is not None else rects[0]
        if shown.is_empty or shown.width * shown.height < need * 0.8:
            continue
        try:
            info = page.parent.extract_image(xref)
        except Exception:
            continue
        data = info.get("image")
        ext = (info.get("ext") or "").lower()
        if not data or ext not in _OCR_IMAGE_EXTS:
            continue
        if (info.get("width") or 0) * (info.get("height") or 0) < MIN_OCR_SOURCE_PIXELS:
            continue
        try:
            return _to_ocr_png(data, ext)
        except Exception:
            continue
    return None


def _render_png(page: pymupdf.Page, rect: pymupdf.Rect | None) -> bytes:
    """把页面（或其中一块区域）按 OCR 精度渲染成 PNG。"""
    clip = rect if rect and not rect.is_empty else None
    pix = page.get_pixmap(clip=clip, dpi=OCR_DPI, colorspace=pymupdf.csRGB, alpha=False)
    # 极小的图才放大重渲染，正常尺寸放大反而降低识别率
    if pix.width < 500:
        boosted = min(int(OCR_DPI * 500 / max(pix.width, 1)), OCR_DPI * 2)
        if boosted > OCR_DPI:
            pix = page.get_pixmap(clip=clip, dpi=boosted, colorspace=pymupdf.csRGB, alpha=False)
    return pix.tobytes("png")


def _region_png(page: pymupdf.Page, rect: pymupdf.Rect | None) -> bytes:
    """取该区域最清晰的图：内嵌原图优先，拿不到再回退渲染。"""
    return _embedded_image_png(page, rect) or _render_png(page, rect)


def _png_height(png: bytes) -> int:
    """从 PNG 头里读出像素高度，用于把 OCR 的像素坐标换算回 PDF 坐标。"""
    if len(png) < 24 or png[:8] != b"\x89PNG\r\n\x1a\n":
        return 0
    return int.from_bytes(png[20:24], "big")


def _ocr_pieces(page: pymupdf.Page, rect: pymupdf.Rect | None) -> list[_Piece]:
    """对一块区域做 OCR，用识别出的字高换算出磅值，尽量贴近原始视觉大小。"""
    png = _region_png(page, rect)
    blocks = ocr.recognize_png(png)
    if not blocks:
        return []

    has_rect = bool(rect and not rect.is_empty)
    region_height = (rect.height if has_rect else page.rect.height) or 1.0
    base_top = float(rect.y0) if has_rect else 0.0
    # OCR 坐标是像素，换算比例 = 区域高度(pt) / 图片像素高度
    pixel_height = _png_height(png) or 1
    scale = region_height / pixel_height

    # 同一块区域里比中位字号明显大的才算标题，避免把正文误判成标题
    ratios = [block.height * scale for block in blocks if block.height]
    base_size = statistics.median(ratios) if ratios else 10.5

    pieces: list[_Piece] = []
    for block in blocks:
        size = block.height * scale if block.height else 10.5
        size = min(max(size, 7.0), 20.0)
        heading = size >= max(base_size * 1.35, 13.0)
        pieces.append(
            _Piece(
                top=base_top + block.top * scale,
                text=block.text,
                size=size,
                bold=heading,
                heading=heading,
                from_ocr=True,
            )
        )
    return pieces


def _insert_page_images(pdf_doc: pymupdf.Document, out_doc, page: pymupdf.Page) -> int:
    """把页面里内嵌的位图追加到文档末尾（扫描件主要靠这条路径）。"""
    inserted = 0
    try:
        images = page.get_images(full=True)
    except Exception:
        return 0

    for img in images[:MAX_IMAGES_PER_PAGE]:
        xref = img[0]
        try:
            info = pdf_doc.extract_image(xref)
        except Exception:
            info = None
        if not info or not info.get("image"):
            continue
        try:
            out_doc.add_picture(io.BytesIO(info["image"]))
            inserted += 1
        except Exception:
            continue
    return inserted


def _write_piece(out_doc, piece: _Piece) -> None:
    paragraph = out_doc.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(6 if piece.heading else 2)
    paragraph.paragraph_format.line_spacing = 1.15
    if piece.heading:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = paragraph.add_run(piece.text)
    _apply_run_style(run, piece.size, piece.bold, piece.italic, piece.font)


def _page_pieces(page: pymupdf.Page, ocr_images: bool) -> tuple[list[_Piece], bool]:
    """解出一页的内容片段，返回 (片段列表, 本页是否跑了 OCR)。"""
    raw = page.get_text("dict")
    text_blocks = [b for b in raw.get("blocks", []) if b.get("type") == 0]
    image_blocks = [b for b in raw.get("blocks", []) if b.get("type") == 1]

    pieces: list[_Piece] = []
    for block in text_blocks:
        piece = _block_to_piece(block)
        if piece:
            pieces.append(piece)

    if not ocr_images:
        return pieces, False

    used_ocr = False
    try:
        if not pieces:
            # 整页没有文字层：典型扫描件，整页当一张图识别
            pieces.extend(_ocr_pieces(page, None))
            used_ocr = True
        elif image_blocks:
            # 图文混排：只识别插图区域，正文仍用文字层
            for block in image_blocks[:MAX_OCR_REGIONS_PER_PAGE]:
                rect = pymupdf.Rect(block.get("bbox") or (0, 0, 0, 0))
                if rect.is_empty or rect.width < 24 or rect.height < 24:
                    continue
                pieces.extend(_ocr_pieces(page, rect))
                used_ocr = True
    except ocr.OcrError as exc:
        raise PdfToWordError(str(exc)) from exc

    return pieces, used_ocr


def _scan_page_indexes(doc: pymupdf.Document) -> list[int]:
    """整页没有文字层、只有位图的页——只有这些页值得送云端付费识别。"""
    indexes: list[int] = []
    for index, page in enumerate(doc):
        try:
            if page.get_text().strip():
                continue
            if not page.get_images():
                continue
        except Exception:
            continue
        indexes.append(index)
    return indexes


def _slice_pdf(doc: pymupdf.Document, indexes: list[int]) -> bytes:
    """把指定的页抽成一份小 PDF，只为上传云端，不落盘。"""
    batch = pymupdf.open()
    try:
        for index in indexes:
            batch.insert_pdf(doc, from_page=index, to_page=index)
        return batch.tobytes()
    except Exception:
        return b""
    finally:
        batch.close()


def _cloud_page_pieces(blocks) -> list[_Piece]:
    """把云端结果转成待写入的段落。

    不用 box 算字号：实测服务端可能把整页按段落数均分，坐标不是真实位置。
    好在返回文本自带 Markdown 标题层级，用它判标题比猜字高可靠得多。
    顺序直接沿用返回顺序（服务端已按阅读顺序输出）。
    """
    pieces: list[_Piece] = []
    for order, block in enumerate(blocks):
        heading = block.level > 0
        size = _CLOUD_LEVEL_SIZES.get(block.level, 10.5) if heading else 10.5
        pieces.append(
            _Piece(
                top=float(order),
                text=block.text,
                size=size,
                bold=heading,
                heading=heading,
                from_ocr=True,
            )
        )
    return pieces


def _cloud_pieces(doc: pymupdf.Document, indexes: list[int]) -> dict[int, list[_Piece]]:
    """分批上传扫描页做云端识别，返回 {原页号: 段落列表}。

    某批失败就让那几页回落本机识别，不因此整份转换失败。
    """
    batches: list[tuple[list[int], bytes]] = []
    for start in range(0, len(indexes), CLOUD_BATCH_PAGES):
        chunk = indexes[start:start + CLOUD_BATCH_PAGES]
        payload = _slice_pdf(doc, chunk)
        if payload:
            batches.append((chunk, payload))
    if not batches:
        return {}

    result: dict[int, list[_Piece]] = {}
    workers = min(CLOUD_CONCURRENCY, len(batches))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {
            pool.submit(ocr_cloud.recognize_pdf, payload, "scan.pdf"): chunk
            for chunk, payload in batches
        }
        for future in as_completed(pending):
            chunk = pending[future]
            try:
                pages = future.result()
            except Exception:
                continue
            for offset, page in enumerate(pages):
                if offset >= len(chunk):
                    break
                pieces = _cloud_page_pieces(page.blocks)
                if pieces:
                    result[chunk[offset]] = pieces
    return result


def convert_to_word(src: bytes, include_images: bool = True, ocr_engine: str = "off") -> WordResult:
    """把 PDF 转成 docx。

    ocr_engine：off=只用文字层，local=本机免费 OCR，ai=DeepSeek 云端识别。
    云端模式只把「没有文字层的扫描页」送上去，带文字层的页仍然直接用文字层——
    那样既最准（文字层本身就是无损的），也不会为不需要的页白花钱。
    """
    if ocr_engine not in _OCR_ENGINES:
        raise PdfToWordError(f"不认识的识别方式：{ocr_engine}")

    doc = _open(src)
    try:
        if doc.page_count > MAX_PAGES:
            raise PdfToWordError(f"单次最多转换 {MAX_PAGES} 页，请缩小文档范围")

        use_local = ocr_engine == "local"
        cloud_pieces: dict[int, list[_Piece]] = {}

        if ocr_engine == "local":
            if doc.page_count > MAX_OCR_PAGES:
                raise PdfToWordError(
                    f"开启文字识别后单次最多处理 {MAX_OCR_PAGES} 页，当前文档 {doc.page_count} 页，请先拆分"
                )
            ok, reason = ocr.available()
            if not ok:
                raise PdfToWordError(reason)
        elif ocr_engine == "ai":
            ok, reason = ocr_cloud.available()
            if not ok:
                raise PdfToWordError(reason)
            if doc.page_count > MAX_CLOUD_PAGES:
                raise PdfToWordError(
                    f"云端识别单次最多 {MAX_CLOUD_PAGES} 页，当前文档 {doc.page_count} 页，请先拆分"
                )
            targets = _scan_page_indexes(doc)
            if targets:
                cloud_pieces = _cloud_pieces(doc, targets)
            # 带文字层的页里还有插图，这部分继续用本机识别（免费）
            use_local = ocr.available()[0]

        out = Document()
        # 页面尺寸沿用 PDF 首页，避免横向文档被硬塞进 A4 纵向
        first_rect = doc[0].rect
        section = out.sections[0]
        section.page_width = Pt(first_rect.width)
        section.page_height = Pt(first_rect.height)
        for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
            setattr(section, side, Pt(40))

        paragraphs = images = ocr_pages = ocr_blocks = cloud_pages = 0
        for page_no, page in enumerate(doc):
            if page_no:
                out.add_page_break()

            if page_no in cloud_pieces:
                pieces, used_ocr = cloud_pieces[page_no], True
                cloud_pages += 1
            else:
                pieces, used_ocr = _page_pieces(page, use_local)
            if used_ocr:
                ocr_pages += 1
                ocr_blocks += sum(1 for piece in pieces if piece.from_ocr)

            # 图文混排时文字块和 OCR 块交错分布，统一按纵向位置排序再写
            for piece in sorted(pieces, key=lambda item: item.top):
                _write_piece(out, piece)
                paragraphs += 1

            if include_images:
                images += _insert_page_images(doc, out, page)

        if paragraphs == 0 and images == 0:
            hint = "，可以选择识别图片中的文字后重试" if ocr_engine == "off" else ""
            raise PdfToWordError(f"这份 PDF 里没有可提取的文字或图片（可能是纯矢量图）{hint}")

        buf = io.BytesIO()
        out.save(buf)
        return WordResult(
            data=buf.getvalue(),
            pages=doc.page_count,
            paragraphs=paragraphs,
            images=images,
            ocr_pages=ocr_pages,
            ocr_blocks=ocr_blocks,
            cloud_pages=cloud_pages,
        )
    except PdfToWordError:
        raise
    except Exception as exc:
        raise PdfToWordError(f"转换为 Word 失败：{exc}") from exc
    finally:
        doc.close()

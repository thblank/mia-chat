"""PDF 合并：多份 PDF 按顺序拼成一份，每份可以只取其中几页。"""

from __future__ import annotations

import io
from dataclasses import dataclass

import pymupdf

MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 单个文件上限
MAX_FILES = 30
MAX_OUTPUT_PAGES = 500


class PdfMergeError(Exception):
    """合并失败，由上层转成 4xx 响应。"""


@dataclass(frozen=True)
class MergeResult:
    data: bytes
    files: int
    pages: int


def _open(src: bytes, index: int) -> pymupdf.Document:
    label = f"第 {index} 份文件"
    if not src.startswith(b"%PDF-"):
        raise PdfMergeError(f"{label}不是有效的 PDF")
    try:
        doc = pymupdf.open(stream=src, filetype="pdf")
    except Exception as exc:
        raise PdfMergeError(f"{label}解析失败：{exc}") from exc
    if doc.needs_pass:
        doc.close()
        raise PdfMergeError(f"{label}已加密，请先解密再合并")
    if doc.page_count == 0:
        doc.close()
        raise PdfMergeError(f"{label}没有任何页面")
    return doc


def merge_pdfs(items: list[tuple[bytes, int | None, int | None]]) -> MergeResult:
    """items 为 (文件字节, 起始页, 结束页)，页码 1-based 且两端包含；None 表示全量。"""
    if not items:
        raise PdfMergeError("请至少上传一份 PDF")
    if len(items) > MAX_FILES:
        raise PdfMergeError(f"单次最多合并 {MAX_FILES} 份文件")

    out = pymupdf.open()
    total = 0
    try:
        for index, (src, page_from, page_to) in enumerate(items, start=1):
            doc = _open(src, index)
            try:
                start = page_from if page_from and page_from > 0 else 1
                end = page_to if page_to and page_to > 0 else doc.page_count
                start = min(start, doc.page_count)
                end = min(end, doc.page_count)
                if start > end:
                    raise PdfMergeError(f"第 {index} 份文件页码范围不合法：{start}-{end}")
                out.insert_pdf(doc, from_page=start - 1, to_page=end - 1)
                total += end - start + 1
                if total > MAX_OUTPUT_PAGES:
                    raise PdfMergeError(f"合并后超过 {MAX_OUTPUT_PAGES} 页，请减少文件或缩小页码范围")
            finally:
                doc.close()

        return MergeResult(data=out.tobytes(garbage=3, deflate=True), files=len(items), pages=total)
    except PdfMergeError:
        raise
    except Exception as exc:
        raise PdfMergeError(f"合并失败：{exc}") from exc
    finally:
        out.close()

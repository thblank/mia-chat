"""PDF 拆分：固定页数 / 自定义范围 / 均分 / 按一级书签，拆成多个 PDF。"""

from __future__ import annotations

import io
from dataclasses import dataclass

import pymupdf

MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_PAGES = 1000
# 一次最多拆出多少份，避免生成上千个文件的坏体验
MAX_PARTS = 50

SPLIT_MODES = {
    "fixed": "按固定页数拆分",
    "range": "按自定义范围拆分",
    "equal": "按文档数量均分",
    "bookmark": "按一级书签拆分",
}


class PdfSplitError(Exception):
    """拆分失败，由上层转成 4xx 响应。"""


@dataclass(frozen=True)
class SplitPart:
    filename: str
    data: bytes
    page_from: int
    page_to: int


def _open(src: bytes) -> pymupdf.Document:
    if not src.startswith(b"%PDF-"):
        raise PdfSplitError("上传的文件不是有效的 PDF")
    try:
        doc = pymupdf.open(stream=src, filetype="pdf")
    except Exception as exc:
        raise PdfSplitError(f"PDF 解析失败：{exc}") from exc

    if doc.needs_pass:
        doc.close()
        raise PdfSplitError("不支持加密或带密码的 PDF")
    if doc.page_count == 0:
        doc.close()
        raise PdfSplitError("PDF 没有任何页面")
    if doc.page_count > MAX_PAGES:
        doc.close()
        raise PdfSplitError(f"文档超过 {MAX_PAGES} 页，请先压缩或分批处理")
    return doc


def parse_ranges(spec: str, total: int) -> list[tuple[int, int]]:
    """把 "1-3,5,7-9" 解析成 [(1,3),(5,5),(7,9)]，1-based，越界自动收敛。"""
    result: list[tuple[int, int]] = []
    for chunk in (spec or "").replace("，", ",").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            head, _, tail = chunk.partition("-")
            try:
                start, end = int(head), int(tail)
            except ValueError:
                raise PdfSplitError(f"页码范围写法不对：{chunk}")
        else:
            try:
                start = end = int(chunk)
            except ValueError:
                raise PdfSplitError(f"页码范围写法不对：{chunk}")
        if start > end:
            start, end = end, start
        start = max(1, min(start, total))
        end = max(1, min(end, total))
        result.append((start, end))
    if not result:
        raise PdfSplitError("请填写要拆分的页面范围，例如 1-3,5,7-9")
    return result


def _bookmark_ranges(doc: pymupdf.Document) -> list[tuple[int, int]]:
    """按一级书签切分：每个一级书签的起始页到下一个一级书签的前一页。"""
    toc = doc.get_toc(simple=True) or []
    starts = sorted({int(item[2]) for item in toc if len(item) >= 3 and item[2] and item[0] == 1})
    starts = [max(1, min(page, doc.page_count)) for page in starts]
    starts = sorted(set(starts))
    if not starts:
        raise PdfSplitError("这份文档没有一级书签，请改用其他拆分方式")
    if starts[0] != 1:
        starts.insert(0, 1)

    ranges: list[tuple[int, int]] = []
    for idx, start in enumerate(starts):
        end = starts[idx + 1] - 1 if idx + 1 < len(starts) else doc.page_count
        if end >= start:
            ranges.append((start, end))
    return ranges


def _ranges_for(
    work: pymupdf.Document,
    mode: str,
    pages_per_file: int,
    ranges: str,
    parts: int,
    source: pymupdf.Document | None = None,
    offset: int = 0,
    source_total: int | None = None,
) -> list[tuple[int, int]]:
    """算出“相对页号”的拆分方案。

    work 是已裁到选中范围的文档，fixed/equal 按 work 的页数算；
    书签挂在原始文档上、自定义范围的页码也按原件页码填，这两类都要回原始页号再减 offset。
    """
    total = work.page_count
    if mode == "fixed":
        step = max(1, min(pages_per_file or 1, total))
        return [(start, min(start + step - 1, total)) for start in range(1, total + 1, step)]
    if mode == "range":
        absolute = parse_ranges(ranges, source_total or (offset + total))
        plan: list[tuple[int, int]] = []
        for abs_start, abs_end in absolute:
            lo = max(abs_start, offset + 1)
            hi = min(abs_end, offset + total)
            if lo <= hi:
                plan.append((lo - offset, hi - offset))
        if not plan:
            raise PdfSplitError("自定义范围与选中的页面范围没有交集，请检查页码")
        return plan
    if mode == "equal":
        count = max(2, min(parts or 2, min(total, MAX_PARTS)))
        # 尽量均分，余数分给前面的几份，保证不丢页
        base, extra = divmod(total, count)
        result: list[tuple[int, int]] = []
        cursor = 1
        for i in range(count):
            size = base + (1 if i < extra else 0)
            if size <= 0:
                continue
            result.append((cursor, cursor + size - 1))
            cursor += size
        return result
    if mode == "bookmark":
        absolute = _bookmark_ranges(source or work)
        plan: list[tuple[int, int]] = []
        for abs_start, abs_end in absolute:
            lo = max(abs_start, offset + 1)
            hi = min(abs_end, offset + total)
            if lo <= hi:
                plan.append((lo - offset, hi - offset))
        if not plan:
            raise PdfSplitError("选中的页范围里没有一级书签，请调整页面范围")
        return plan
    raise PdfSplitError(f"不支持的拆分方式：{mode}")


def split_pdf(
    src: bytes,
    stem: str = "document",
    mode: str = "fixed",
    pages_per_file: int = 1,
    ranges: str = "",
    parts: int = 2,
    page_from: int | None = None,
    page_to: int | None = None,
) -> list[SplitPart]:
    """按指定方式拆分，返回文件名与字节内容（调用方负责打包）。

    page_from/page_to 限定“要参与拆分的页范围”；自定义范围的页码仍按原 PDF 页码填，
    超出范围的页会被裁掉；输出文件名一律用原 PDF 页码，方便对回原件。
    """
    doc = _open(src)
    work = pymupdf.open()
    try:
        total = doc.page_count
        start_page = page_from if page_from and page_from > 0 else 1
        end_page = page_to if page_to and page_to > 0 else total
        start_page = min(start_page, total)
        end_page = min(end_page, total)
        if start_page > end_page:
            raise PdfSplitError(f"页面范围不合法：{start_page}-{end_page}")

        # 先裁出选中范围，拆分策略统一按“相对页号”计算，最后再映射回原件页码
        work.insert_pdf(doc, from_page=start_page - 1, to_page=end_page - 1)
        offset = start_page - 1
        plan = _ranges_for(
            work,
            mode,
            pages_per_file,
            ranges,
            parts,
            source=doc,
            offset=offset,
            source_total=total,
        )

        if len(plan) > MAX_PARTS:
            raise PdfSplitError(f"会拆出 {len(plan)} 份，超过单次上限 {MAX_PARTS} 份，请调大每份页数")

        results: list[SplitPart] = []
        for rel_start, rel_end in plan:
            abs_start = rel_start + offset
            abs_end = rel_end + offset
            out = pymupdf.open()
            try:
                out.insert_pdf(doc, from_page=abs_start - 1, to_page=abs_end - 1)
                data = out.tobytes(garbage=3, deflate=True)
            finally:
                out.close()
            results.append(
                SplitPart(
                    filename=f"{stem}_p{abs_start}-{abs_end}.pdf",
                    data=data,
                    page_from=abs_start,
                    page_to=abs_end,
                )
            )
        return results
    except PdfSplitError:
        raise
    except Exception as exc:
        raise PdfSplitError(f"拆分失败：{exc}") from exc
    finally:
        work.close()
        doc.close()


def pack_zip(parts: list[SplitPart]) -> bytes:
    """把拆出来的多份 PDF 打包成 zip（浏览器一次只方便下一个文件）。"""
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for part in parts:
            zf.writestr(part.filename, part.data)
    return buf.getvalue()

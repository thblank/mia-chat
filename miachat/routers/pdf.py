"""PDF 工具接口：压缩 / 转 PPT / 转 Word / 拆分 / 合并。

所有接口都是「收字节流 → 处理 → 直接回字节流」，服务端不落盘，
体积、页数这类信息走响应头，前端不用额外请求一次。
"""

import re
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

from ..core.auth import verify_token
from ..services import ocr, ocr_cloud
from ..services.pdf_compressor import (
    MAX_UPLOAD_BYTES,
    PdfCompressError,
    compress_by_level,
    compress_to_size,
)
from ..services.pdf_merge import PdfMergeError, merge_pdfs
from ..services.pdf_split import PdfSplitError, pack_zip, split_pdf
from ..services.pdf_to_ppt import PdfToPptError, convert_to_ppt
from ..services.pdf_to_word import PdfToWordError, convert_to_word

router = APIRouter(prefix="/api/pdf", tags=["pdf"])


def _compressed_filename(filename: str | None) -> str:
    """original.pdf -> original_compressed.pdf"""
    name = Path(filename or "document.pdf").stem or "document"
    return f"{name}_compressed.pdf"


def _ppt_filename(filename: str | None) -> str:
    """original.pdf -> original.pptx"""
    name = Path(filename or "document.pdf").stem or "document"
    return f"{name}.pptx"


def _word_filename(filename: str | None) -> str:
    """original.pdf -> original.docx"""
    name = Path(filename or "document.pdf").stem or "document"
    return f"{name}.docx"


def _safe_basename(name: str | None, fallback: str) -> str:
    """输出名清洗：去掉路径分隔符和 Windows 非法字符。"""
    raw = (name or "").strip() or fallback
    raw = re.sub(r'[\\/:*?"<>|\r\n\t]', "_", raw)
    return raw[:80] or fallback


def _read_upload(file: UploadFile, label: str = "文件") -> bytes:
    """读上传内容，超限直接 413。多读 1 字节用于判断，避免整份超大文件进内存。"""
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"{label}超过 {MAX_UPLOAD_BYTES // 1024 // 1024}MB 上限",
        )
    return data


@router.post("/compress", dependencies=[Depends(verify_token)])
def compress_pdf(
    file: UploadFile = File(..., description="待压缩的 PDF 文件"),
    mode: Literal["size", "quality"] = Form("size", description="size=按体积，quality=按品质"),
    target_mb: float | None = Form(None, description="目标体积（MB），按体积压缩时必填"),
    level: Literal["high", "medium", "low"] = Form("medium", description="按品质压缩时的档位"),
):
    data = _read_upload(file)

    try:
        if mode == "size":
            if target_mb is None or target_mb <= 0:
                raise HTTPException(status_code=422, detail="按体积压缩需要提供大于 0 的目标体积")
            result = compress_to_size(data, int(target_mb * 1024 * 1024))
        else:
            result = compress_by_level(data, level)
    except PdfCompressError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # 压缩结果直接以字节流返回，服务端不落盘，压缩率等信息走响应头
    headers = {
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(_compressed_filename(file.filename))}",
        "X-Original-Size": str(len(data)),
        "X-Compressed-Size": str(len(result.data)),
        "X-Compress-Mode": result.mode,
        "X-Compress-Reached": "1" if result.reached else "0",
        "X-Compress-Dpi": str(result.dpi),
        "X-Compress-Quality": str(result.quality),
    }
    return Response(content=result.data, media_type="application/pdf", headers=headers)


@router.post("/to-ppt", dependencies=[Depends(verify_token)])
def pdf_to_ppt(
    file: UploadFile = File(..., description="待转换的 PDF 文件"),
    level: Literal["high", "medium", "low"] = Form("medium", description="图片质量档位"),
    page_from: int | None = Form(None, description="起始页（1 起，含）"),
    page_to: int | None = Form(None, description="结束页（含）"),
):
    data = _read_upload(file)

    try:
        result = convert_to_ppt(data, level=level, page_from=page_from, page_to=page_to)
    except PdfToPptError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # 结果直接以字节流返回，服务端不落盘；页数/体积走响应头给前端展示
    headers = {
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(_ppt_filename(file.filename))}",
        "X-Ppt-Pages": str(result.pages),
        "X-Ppt-Size": str(len(result.data)),
        "X-Pdf-Size": str(len(data)),
        "X-Ppt-Dpi": str(result.dpi),
        "X-Ppt-Quality": str(result.quality),
    }
    return Response(
        content=result.data,
        media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        headers=headers,
    )


@router.post("/to-word", dependencies=[Depends(verify_token)])
def pdf_to_word(
    file: UploadFile = File(..., description="待转换的 PDF 文件"),
    include_images: bool = Form(True, description="是否把页面里的图片一起带进 Word"),
    ocr_engine: Literal["off", "local", "ai"] = Form(
        "off",
        description="图片文字识别方式：off=不识别，local=本机免费 OCR，ai=DeepSeek 云端识别（按页计费）",
    ),
):
    data = _read_upload(file)

    try:
        result = convert_to_word(data, include_images=include_images, ocr_engine=ocr_engine)
    except PdfToWordError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    headers = {
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(_word_filename(file.filename))}",
        "X-Word-Pages": str(result.pages),
        "X-Word-Paragraphs": str(result.paragraphs),
        "X-Word-Images": str(result.images),
        "X-Word-Ocr-Pages": str(result.ocr_pages),
        "X-Word-Ocr-Blocks": str(result.ocr_blocks),
        "X-Word-Cloud-Pages": str(result.cloud_pages),
        "X-Word-Size": str(len(result.data)),
        "X-Pdf-Size": str(len(data)),
    }
    return Response(
        content=result.data,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers=headers,
    )


@router.get("/ocr", dependencies=[Depends(verify_token)])
def ocr_status():
    """告诉前端两个识别引擎各自能不能用，不能用时把原因一并带回，避免白转一车。"""
    local_ok, local_reason = ocr.available()
    cloud_ok, cloud_reason = ocr_cloud.available()
    return {
        # 旧字段保留：早期前端只关心本机 OCR
        "available": local_ok,
        "reason": local_reason,
        "local": {"available": local_ok, "reason": local_reason},
        "cloud": {"available": cloud_ok, "reason": cloud_reason},
    }


@router.post("/split", dependencies=[Depends(verify_token)])
def split_pdf_api(
    file: UploadFile = File(..., description="待拆分的 PDF 文件"),
    mode: Literal["fixed", "range", "equal", "bookmark"] = Form("fixed", description="拆分方式"),
    pages_per_file: int = Form(1, description="按固定页数拆分时每份多少页"),
    ranges: str = Form("", description="自定义范围，例如 1-3,5,7-9"),
    parts: int = Form(2, description="均分成几份"),
    page_from: int = Form(0, description="只拆分这个范围内的页，0=从第 1 页"),
    page_to: int = Form(0, description="0=到最后一页"),
):
    data = _read_upload(file)

    stem = Path(file.filename or "document.pdf").stem or "document"
    try:
        split_parts = split_pdf(
            data,
            stem=stem,
            mode=mode,
            pages_per_file=pages_per_file,
            ranges=ranges,
            parts=parts,
            page_from=page_from or None,
            page_to=page_to or None,
        )
        # 拆出来可能是几十个文件，浏览器只能一次下一个，统一打包 zip
        archive = pack_zip(split_parts)
    except PdfSplitError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    zip_stem = _safe_basename(stem + "_split", "split")
    headers = {
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(zip_stem + '.zip')}",
        "X-Split-Parts": str(len(split_parts)),
        "X-Split-Pages": str(max(part.page_to for part in split_parts)),
        "X-Zip-Size": str(len(archive)),
        "X-Pdf-Size": str(len(data)),
    }
    return Response(content=archive, media_type="application/zip", headers=headers)


@router.post("/merge", dependencies=[Depends(verify_token)])
def merge_pdf_api(
    files: list[UploadFile] = File(..., description="按顺序合并的 PDF 文件"),
    page_from: list[int] = Form(default=[], description="每份的起始页，0=从头"),
    page_to: list[int] = Form(default=[], description="每份的结束页，0=到末尾"),
    filename: str = Form("合并文档", description="输出文件名（不含扩展名）"),
):
    if not files:
        raise HTTPException(status_code=400, detail="请至少上传一份 PDF")

    items: list[tuple[bytes, int | None, int | None]] = []
    for index, item in enumerate(files):
        data = _read_upload(item, f"第 {index + 1} 份文件")
        start = page_from[index] if index < len(page_from) else 0
        end = page_to[index] if index < len(page_to) else 0
        items.append((data, start or None, end or None))

    try:
        result = merge_pdfs(items)
    except PdfMergeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    stem = _safe_basename(filename, "merged")
    headers = {
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(stem + '.pdf')}",
        "X-Merge-Files": str(result.files),
        "X-Merge-Pages": str(result.pages),
        "X-Merge-Size": str(len(result.data)),
    }
    return Response(content=result.data, media_type="application/pdf", headers=headers)

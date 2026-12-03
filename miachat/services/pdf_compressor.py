"""PDF 压缩核心逻辑（纯 Python + PyMuPDF，不依赖 Ghostscript）。

三级策略，逐级加码：
1. 无损重写（repack）：只做流压缩 + 冗余对象清理，文字/图片原样保留，体积通常小 5%~20%；
2. 图片重压缩（image）：按图片在页面上的实际显示尺寸折算 DPI，超标的图片降采样后用 JPEG
   重编码，正文的矢量文字原样保留，清晰度与体积的平衡最好；
3. 整页光栅化（raster）：前两级仍达不到目标体积时兜底，把每页渲染成 JPEG 再拼成新 PDF，
   体积能压到很小，代价是文字变成图片、不可再编辑。

按体积压缩时在“压缩强度阶梯”上二分查找，返回满足目标体积且画质最好的那一档。
"""

from __future__ import annotations

from dataclasses import dataclass

import pymupdf

# 单文件体积上限，避免一次性读入超大文件把内存打满
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
# 目标体积下限：再小就只能得到不可读的糊图，直接拒绝
MIN_TARGET_BYTES = 20 * 1024

# 按品质压缩的三档参数：档位 -> (dpi_target, jpeg_quality)
QUALITY_LEVELS: dict[str, tuple[int, int]] = {
    "high": (200, 90),    # 高品质：放大也能看清
    "medium": (120, 78),  # 中品质：屏幕阅读无差别
    "low": (72, 60),      # 高压缩：能看清文字，图片明显糊
}

# 按体积压缩的阶梯，下标越大压得越狠（体积单调下降），用于二分
# 每项为 (dpi_target, jpeg_quality)
IMAGE_LADDER: list[tuple[int, int]] = [
    (220, 92), (180, 88), (150, 84), (120, 80), (100, 74), (88, 68),
    (76, 62), (64, 56), (52, 50), (44, 44), (36, 38), (30, 32),
]
# 兜底阶梯：整页光栅化 (render_dpi, jpeg_quality)
RASTER_LADDER: list[tuple[int, int]] = [
    (150, 72), (130, 68), (110, 62), (96, 58), (80, 52),
    (64, 46), (52, 40), (40, 34), (32, 30),
]

MODE_LABELS = {
    "none": "无需压缩",
    "repack": "无损重写",
    "image": "图片重压缩",
    "raster": "整页光栅化",
}


class PdfCompressError(Exception):
    """压缩失败，由上层转成 4xx 响应。"""


@dataclass(frozen=True)
class CompressResult:
    data: bytes
    mode: str  # none / repack / image / raster
    dpi: int = 0
    quality: int = 0
    # 是否真正满足目标体积；False 表示已经压到极限但仍超标
    reached: bool = True

    @property
    def mode_label(self) -> str:
        return MODE_LABELS.get(self.mode, self.mode)


def _open(src: bytes) -> pymupdf.Document:
    """打开并校验 PDF，异常统一转成 PdfCompressError。调用方负责 close()。"""
    if not src.startswith(b"%PDF-"):
        raise PdfCompressError("上传的文件不是有效的 PDF")
    try:
        doc = pymupdf.open(stream=src, filetype="pdf")
    except Exception as exc:  # PyMuPDF 抛的异常类型比较杂，统一兜住
        raise PdfCompressError(f"PDF 解析失败：{exc}") from exc

    if doc.needs_pass:
        doc.close()
        raise PdfCompressError("不支持加密或带密码的 PDF")
    if doc.page_count == 0:
        doc.close()
        raise PdfCompressError("PDF 没有任何页面")
    return doc


def _repack(src: bytes) -> bytes:
    """无损重写：压缩对象流、去掉冗余对象，不损失任何画质。"""
    doc = _open(src)
    try:
        return doc.tobytes(garbage=4, deflate=True, clean=True)
    finally:
        doc.close()


def _recompress_images(src: bytes, dpi_target: int, quality: int) -> bytes:
    """把有效 DPI 超过 dpi_target 的图片降采样，并按 quality 重编码为 JPEG。"""
    doc = _open(src)
    try:
        # dpi_threshold 必须大于 dpi_target：只有有效 DPI 超过阈值的图片才会被降采样并重编码，
        # 本来就够糊的图片不参与，避免二次编码把画质越压越差。
        doc.rewrite_images(
            dpi_threshold=dpi_target + 1, dpi_target=dpi_target, quality=quality
        )
        return doc.tobytes(garbage=4, deflate=True, clean=True)
    except PdfCompressError:
        raise
    except Exception as exc:
        raise PdfCompressError(f"图片重压缩失败：{exc}") from exc
    finally:
        doc.close()


def _rasterize(src: bytes, dpi: int, quality: int) -> bytes:
    """整页渲染成 JPEG 再组装成新 PDF（文字会变成图片）。"""
    src_doc = _open(src)
    out_doc = pymupdf.open()
    try:
        for page in src_doc:
            pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
            jpeg = pix.tobytes("jpeg", jpg_quality=quality)
            new_page = out_doc.new_page(width=page.rect.width, height=page.rect.height)
            new_page.insert_image(new_page.rect, stream=jpeg)
            pix = None  # 及时释放像素缓冲
        return out_doc.tobytes(garbage=4, deflate=True)
    except PdfCompressError:
        raise
    except Exception as exc:
        raise PdfCompressError(f"整页光栅化失败：{exc}") from exc
    finally:
        out_doc.close()
        src_doc.close()


def _bisect_ladder(produce, ladder, target_bytes: int):
    """在压缩强度单调递增的阶梯上二分。

    返回 (下标, 结果字节, 已算过的档位缓存)；若能达标，下标对应“体积达标且画质最好”
    的一档。全部不达标时返回 (None, 最狠一档的结果, 缓存) 作为兜底。
    """
    cache: dict[int, bytes] = {}

    def data_at(i: int) -> bytes:
        if i not in cache:
            cache[i] = produce(*ladder[i])
        return cache[i]

    last = len(ladder) - 1
    smallest = data_at(last)
    if len(smallest) > target_bytes:
        return None, smallest, cache

    lo, hi = 0, last
    while lo < hi:
        mid = (lo + hi) // 2
        if len(data_at(mid)) <= target_bytes:
            hi = mid
        else:
            lo = mid + 1
    return lo, data_at(lo), cache


def _interpolate(lo_params, hi_params, lo_size, hi_size, target_bytes):
    """在“体积超标一档”与“体积达标一档”之间按体积比例插值出参数。"""
    if lo_size <= hi_size:
        return None
    pos = (lo_size - target_bytes) / (lo_size - hi_size)
    pos = min(max(pos, 0.0), 1.0)
    dpi = round(lo_params[0] + (hi_params[0] - lo_params[0]) * pos)
    quality = round(lo_params[1] + (hi_params[1] - lo_params[1]) * pos)
    params = (max(dpi, 1), min(max(quality, 1), 95))
    return None if params in (tuple(lo_params), tuple(hi_params)) else params


def _refine(produce, ladder, idx, data, cache, target_bytes):
    """二分到档位后，用体积比例在相邻两档间插值再试一次，尽量贴住目标体积。

    返回 (dpi, quality, 结果字节)；插值失败时沿用二分得到的档位。
    """
    dpi, quality = ladder[idx]
    if idx == 0 or (idx - 1) not in cache:
        return dpi, quality, data

    params = _interpolate(
        ladder[idx - 1], ladder[idx], len(cache[idx - 1]), len(data), target_bytes
    )
    if params is None:
        return dpi, quality, data
    try:
        candidate = produce(*params)
    except PdfCompressError:
        return dpi, quality, data
    if len(candidate) > target_bytes:
        return dpi, quality, data
    return params[0], params[1], candidate


def compress_to_size(src: bytes, target_bytes: int) -> CompressResult:
    """按目标体积压缩，尽量保住画质。"""
    if target_bytes < MIN_TARGET_BYTES:
        raise PdfCompressError(
            f"目标体积太小，至少需要 {MIN_TARGET_BYTES / 1024:.0f}KB"
        )

    _open(src).close()  # 先校验，避免无效文件跑到后面才发现

    original_size = len(src)
    if target_bytes >= original_size:
        return CompressResult(data=src, mode="none")

    # 第 1 级：无损重写，很多 PDF 光这一步就够了
    packed = _repack(src)
    if len(packed) <= target_bytes:
        return CompressResult(data=packed, mode="repack")

    # 第 2 级：图片重压缩
    def produce_image(dpi: int, quality: int) -> bytes:
        return _recompress_images(src, dpi, quality)

    idx, data, cache = _bisect_ladder(produce_image, IMAGE_LADDER, target_bytes)
    if idx is not None:
        dpi, quality, data = _refine(
            produce_image, IMAGE_LADDER, idx, data, cache, target_bytes
        )
        return CompressResult(data=data, mode="image", dpi=dpi, quality=quality)

    # 第 3 级：整页光栅化兜底
    def produce_raster(dpi: int, quality: int) -> bytes:
        return _rasterize(src, dpi, quality)

    idx, raster_data, cache = _bisect_ladder(produce_raster, RASTER_LADDER, target_bytes)
    if idx is not None:
        dpi, quality, raster_data = _refine(
            produce_raster, RASTER_LADDER, idx, raster_data, cache, target_bytes
        )
        return CompressResult(data=raster_data, mode="raster", dpi=dpi, quality=quality)

    # 全阶梯都达不到目标体积：交回体积最小的结果，并标记 reached=False
    options = [(packed, "repack"), (data, "image"), (raster_data, "raster")]
    best, best_mode = min(options, key=lambda item: len(item[0]))
    if len(src) < len(best):
        return CompressResult(data=src, mode="none", reached=False)
    return CompressResult(data=best, mode=best_mode, reached=False)


def compress_by_level(src: bytes, level: str) -> CompressResult:
    """按品质档位压缩（单次重压缩，速度快）。"""
    level = (level or "").strip().lower()
    if level not in QUALITY_LEVELS:
        raise PdfCompressError(f"未知的品质档位：{level or '空'}")

    _open(src).close()
    dpi, quality = QUALITY_LEVELS[level]

    data = _recompress_images(src, dpi, quality)
    if len(data) >= len(src):
        # 纯文字或图片本来就小的 PDF，重压缩可能反而变大，退回最优的无损结果
        data = min(src, _repack(src), key=len)

    return CompressResult(
        data=data, mode="image", dpi=dpi, quality=quality, reached=len(data) < len(src)
    )

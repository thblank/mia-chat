"""图片文字识别（OCR），默认用 Windows 系统自带引擎。

选它的原因很实际：这台机器的 Python 3.15 装不上 onnxruntime，RapidOCR / PaddleOCR
全部没有 cp315 轮子；Windows.Media.Ocr 是系统自带组件，零模型下载、纯本机处理不出网，
简体中文识别质量也够用。代价是只能在 Windows 上跑，且系统要装有中文 OCR 组件。

Windows OCR 的输出是“每行 + 每行若干 word”，中文会被切成一字一个 word 并带空格，
所以这里做两件事：按字间距把同一行拼回去、按行间距把行聚成段落。
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass

# 汉字 + 中日韩标点 + 全角符号：判定“是不是中文”，决定拼接时要不要空格
_CJK = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")

# 挨在一起的西文单词之间，间隙超过字高的这个比例才补空格
_WORD_GAP_RATIO = 0.3
# 行间距小于字高的这个比例时，认为同一段落内换行
_LINE_GAP_RATIO = 0.8

_engine = None
_engine_error: str | None = None


class OcrError(Exception):
    """OCR 不可用或识别失败，由上层转成 4xx 响应。"""


@dataclass(frozen=True)
class OcrBlock:
    """一段识别出来的文字，带纵向位置和字高（都是图片像素坐标）。"""

    text: str
    top: float
    height: float = 0.0


def _load_winrt():
    """导入 winrt 组件，缺依赖时给出明确的安装提示。"""
    try:
        import winrt.system
        from winrt.windows.graphics.imaging import BitmapDecoder
        from winrt.windows.media.ocr import OcrEngine
        from winrt.windows.storage.streams import DataWriter, InMemoryRandomAccessStream
    except Exception as exc:  # pragma: no cover - 只在不支持的平台触发
        raise OcrError(
            "当前环境没有可用的 OCR 引擎：未安装 Windows 文本识别组件，"
            "请执行 pip install winrt-Windows.Media.Ocr winrt-Windows.Graphics.Imaging "
            "winrt-Windows.Storage.Streams winrt-Windows.Globalization"
        ) from exc
    return winrt, BitmapDecoder, OcrEngine, DataWriter, InMemoryRandomAccessStream


def _get_engine():
    """取（并缓存）一个可用的 OCR 引擎，失败时把原因记下来避免每次重试都慢。"""
    global _engine, _engine_error
    if _engine is not None:
        return _engine
    if _engine_error:
        raise OcrError(_engine_error)

    _, _, OcrEngine, _, _ = _load_winrt()
    engine = None
    try:
        from winrt.windows.globalization import Language

        engine = OcrEngine.try_create_from_language(Language("zh-Hans-CN"))
    except Exception:
        engine = None
    if engine is None:
        engine = OcrEngine.try_create_from_user_profile_languages()
    if engine is None:
        _engine_error = (
            "系统没有安装可用的 OCR 语言包（中文或当前系统语言），"
            "请在 Windows 设置 → 时间和语言 → 语言 中添加中文语言包后重试"
        )
        raise OcrError(_engine_error)

    _engine = engine
    return engine


def available() -> tuple[bool, str]:
    """探测 OCR 是否可用，供接口在转换前给出友好提示。"""
    try:
        _get_engine()
        return True, ""
    except OcrError as exc:
        return False, str(exc)


def _join_words(words) -> str:
    """把一行里的 word 拼成句子：中文之间不空格，西文之间按间距补空格。"""
    ordered = sorted(words, key=lambda w: w.bounding_rect.x)
    out = ""
    prev = None
    for word in ordered:
        text = (word.text or "").strip()
        if not text:
            continue
        rect = word.bounding_rect
        if prev is not None:
            gap = rect.x - (prev.x + prev.width)
            height = max(prev.height, rect.height) or 1.0
            # 中文只要相邻就贴合；西文间隙够大才补空格
            if gap > height * _WORD_GAP_RATIO and not (_CJK.match(out[-1]) or _CJK.match(text[0])):
                out += " "
        out += text
        prev = rect
    return out.strip()


def _lines_to_paragraphs(lines: list[tuple[float, float, float, str]]) -> list[OcrBlock]:
    """按纵向间距把行聚成段落，返回带位置的段落列表。"""
    blocks: list[OcrBlock] = []
    prev_bottom = None
    prev_height = 0.0

    for top, bottom, height, text in lines:
        if not text:
            continue
        same_para = (
            blocks
            and prev_bottom is not None
            and top - prev_bottom <= max(prev_height, height) * _LINE_GAP_RATIO
        )
        if same_para:
            last = blocks[-1]
            joiner = "" if (_CJK.match(last.text[-1]) and _CJK.match(text[0])) else " "
            blocks[-1] = OcrBlock(text=last.text + joiner + text, top=last.top, height=last.height)
        else:
            blocks.append(OcrBlock(text=text, top=top, height=height))
        prev_bottom = bottom
        prev_height = height
    return blocks


async def _recognize_async(png: bytes) -> list[OcrBlock]:
    winrt, BitmapDecoder, _, DataWriter, InMemoryRandomAccessStream = _load_winrt()

    stream = InMemoryRandomAccessStream()
    writer = DataWriter(stream)
    writer.write_bytes(winrt.system.Array(winrt.system.UInt8, png))
    await writer.store_async()
    await writer.flush_async()
    writer.detach_stream()  # 防止 writer 回收时把流一起关掉
    stream.seek(0)

    decoder = await BitmapDecoder.create_async(stream)
    bitmap = await decoder.get_software_bitmap_async()
    result = await _get_engine().recognize_async(bitmap)

    lines: list[tuple[float, float, float, str]] = []
    for line in result.lines:
        rects = [w.bounding_rect for w in line.words]
        if not rects:
            continue
        top = min(r.y for r in rects)
        bottom = max(r.y + r.height for r in rects)
        # 字高取最高那个 word，比整行高度更接近真实字号
        height = max(r.height for r in rects)
        lines.append((top, bottom, height, _join_words(line.words)))
    return _lines_to_paragraphs(lines)


def _run(coro):
    """同步调用异步接口：没有运行中的事件循环时直接 asyncio.run。"""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    # 已经有事件循环（例如在 async 路由里被调用），换一个线程跑避免嵌套报错
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def recognize_png(png: bytes) -> list[OcrBlock]:
    """识别一张图片，返回按纵向位置排列的段落。不可用时抛 OcrError。"""
    if not png:
        return []
    try:
        return _run(_recognize_async(png))
    except OcrError:
        raise
    except Exception as exc:
        raise OcrError(f"OCR 识别失败：{exc}") from exc

"""DeepSeek 云端 OCR：PDF 直接上传，按页计费（1.5 元 / 1000 页）。

和本机的 Windows OCR 相比：
- 精度更高，能理解版式，每段还带坐标，可据此还原标题层级；
- 但文件要上传到 DeepSeek 服务器，且按识别成功的页数收费。

只在用户显式选择「云端识别」时才走这里，默认仍然是免费的本机识别。

参考：https://api-docs.deepseek.com/zh-cn/guides/ocr
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

# 逐页识别（对 PDF 不做文字层判断，全部按页识别）
PURPOSE_TEXT = "text_recognition"
# 富版式识别：额外保留排版结构，单页输出更啰嗦，暂时用不上
PURPOSE_LAYOUT = "rich_layout_recognition"

# 服务端从开始上传算起 180 秒就掐断，客户端多留一点读超时余量
CONNECT_TIMEOUT = 30
READ_TIMEOUT = 200

# 识别结果里的段落标记：<｜ref｜>正文<｜/ref｜><｜box｜>[[x1,y1,x2,y2]]<｜/box｜>
# 竖线是全角 U+FF5C，但不同渠道的回显可能被换成半角，两种都认
_REF_BLOCK = re.compile(
    r"<[｜|]ref[｜|]>(.*?)<[｜|]/ref[｜|]>\s*"
    r"<[｜|]box[｜|]>\s*\[\[(.*?)\]\]]\s*<[｜|]/box[｜|]>",
    re.S,
)
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
# 识别结果会带 Markdown 标题标记：'## 第七条 保密义务'
_HEADING = re.compile(r"^(#{1,6})\s+(.*)$", re.S)
# 中文之间的空格是引擎分词留下的，写进 Word 会显得很奇怪
_CJK_GAP = re.compile(
    r"(?<=[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef])[ \t]+"
    r"(?=[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef])"
)


class CloudOcrError(Exception):
    """云端识别失败，由上层决定是回退本机识别还是报错。"""


@dataclass(frozen=True)
class CloudBlock:
    """一段识别出的文字。

    box 是 [[x1,y1,x2,y2]]，按页宽高归一化到 0-1000；实测服务端有时按段落数
    均摊坐标（不是真实位置），所以只拿它排序，字号和标题交给 level 判断。
    level 是识别出的标题层级：0=正文，1~6 对应 Markdown 的 #~######。
    """

    text: str
    box: tuple[float, float, float, float]
    level: int = 0


@dataclass(frozen=True)
class CloudPage:
    """一页的识别结果，index 从 0 开始，与上传文件里的页序一致。"""

    index: int
    blocks: list[CloudBlock]


def _api_key() -> str:
    return (os.getenv("DEEPSEEK_API_KEY") or "").strip()


def _base_url() -> str:
    return (os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com").rstrip("/")


def available() -> tuple[bool, str]:
    """云端识别能不能用。只看配置，不发请求（不计费）。"""
    if not _api_key():
        return False, "没有配置 DEEPSEEK_API_KEY，无法使用云端识别"
    try:
        import requests  # noqa: F401
    except Exception:
        return False, "缺少 requests 依赖，无法使用云端识别"
    return True, ""


def _pick_error(text: str) -> str:
    """从错误响应里挖出可读的 message，挖不到返回空串。"""
    try:
        payload = json.loads(text.strip() or "{}")
    except Exception:
        return ""
    if not isinstance(payload, dict):
        return ""
    error = payload.get("error")
    if isinstance(error, dict):
        return str(error.get("message") or "")
    if isinstance(error, str):
        return error
    return ""


def _clean_text(raw: str) -> tuple[str, int]:
    """洗掉多余空白，并拆出 Markdown 标题标记 → (正文, 层级)。"""
    content = re.sub(r"\s+", " ", raw).strip()
    level = 0
    match = _HEADING.match(content)
    if match:
        level = len(match.group(1))
        content = match.group(2).strip()
    return _CJK_GAP.sub("", content), level


def _parse_blocks(text: str) -> list[CloudBlock]:
    """把一页的原始输出解析成带坐标和标题层级的段落。

    带了 <ref>/<box> 标记就按标记切；万一没标记（服务端直接给纯文本），
    退化成按行切分，坐标按行号均摊——至少能保证顺序正确。
    """
    blocks: list[CloudBlock] = []
    for match in _REF_BLOCK.finditer(text):
        content, level = _clean_text(match.group(1))
        numbers = [float(value) for value in _NUMBER.findall(match.group(2))]
        if not content or len(numbers) < 4:
            continue
        blocks.append(
            CloudBlock(
                text=content,
                box=(numbers[0], numbers[1], numbers[2], numbers[3]),
                level=level,
            )
        )
    if blocks:
        return blocks

    lines = [line for line in (_clean_text(item) for item in text.splitlines()) if line[0]]
    # 没有坐标时假设一页 40 行，够把段落拆开且不必知道真实字号
    step = 1000 / max(len(lines), 1)
    return [
        CloudBlock(
            text=line,
            box=(0.0, index * step, 1000.0, index * step + step * 0.8),
            level=level,
        )
        for index, (line, level) in enumerate(lines)
    ]


def recognize_pdf(
    pdf: bytes,
    filename: str = "document.pdf",
    purpose: str = PURPOSE_TEXT,
) -> list[CloudPage]:
    """上传一份 PDF 做云端识别，返回逐页结果。失败抛 CloudOcrError。"""
    key = _api_key()
    if not key:
        raise CloudOcrError("没有配置 DEEPSEEK_API_KEY，无法使用云端识别")
    if not pdf:
        raise CloudOcrError("没有可识别的文件内容")

    try:
        import requests
    except Exception as exc:
        raise CloudOcrError("缺少 requests 依赖，无法使用云端识别") from exc

    try:
        resp = requests.post(
            f"{_base_url()}/v1/tools/ocr",
            headers={"Authorization": f"Bearer {key}"},
            # 格式由文件内容判断，文件名只是为了排版好看
            files={"file": (filename or "document.pdf", pdf, "application/pdf")},
            data={"purpose": purpose},
            timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
        )
    except requests.exceptions.Timeout as exc:
        raise CloudOcrError("云端识别超时，请减少页数后再试") from exc
    except requests.RequestException as exc:
        raise CloudOcrError(f"连接云端识别服务失败：{exc}") from exc

    if resp.status_code == 402:
        raise CloudOcrError("DeepSeek 账户余额不足，无法使用云端识别")
    if resp.status_code == 413:
        raise CloudOcrError("上传的文件超过云端识别的 100MB 上限")
    if resp.status_code == 429:
        raise CloudOcrError("云端识别并发已满，请稍后再试")
    if resp.status_code == 504:
        raise CloudOcrError("云端识别超时，请减少页数后再试")
    if resp.status_code == 503:
        raise CloudOcrError("云端识别服务繁忙，请稍后再试")
    if resp.status_code != 200:
        detail = _pick_error(resp.text)
        raise CloudOcrError(detail or f"云端识别失败（HTTP {resp.status_code}）")

    # 识别过程中服务端会持续发换行保活，前导空白对 json 解析无害
    try:
        payload = resp.json()
    except ValueError as exc:
        raise CloudOcrError("云端识别的返回内容无法解析") from exc
    if not isinstance(payload, dict):
        raise CloudOcrError("云端识别的返回内容无法解析")
    if payload.get("error"):
        raise CloudOcrError(_pick_error(resp.text) or "云端识别失败")

    pages: list[CloudPage] = []
    for item in payload.get("pages") or []:
        if not isinstance(item, dict):
            continue
        try:
            index = int(item.get("index") or 0)
        except (TypeError, ValueError):
            index = len(pages)
        pages.append(CloudPage(index=index, blocks=_parse_blocks(item.get("text") or "")))

    if not pages:
        raise CloudOcrError("云端没有识别出任何内容")
    pages.sort(key=lambda page: page.index)
    return pages

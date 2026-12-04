"""启动入口。

本文件有两种启动方式：
1. 开发：`python app.py` 或 `uvicorn app:app --reload`
2. 便携包：双击 `启动 MiaChat.bat`，由本文件自动挑端口、拉起浏览器

挑选端口的逻辑只给便携包用：8000 被占用时（比如本机已经开着一个实例）自动顺延，
而不是直接抛 “address already in use” 让对方无从下手。
"""

import socket
import threading
import webbrowser

from miachat.core.config import APP_HOST, APP_PORT, OPEN_BROWSER
from miachat.main import app


def _pick_port(host: str, start: int, tries: int = 20) -> int:
    """从 start 开始找一个能 bind 的端口，全被占才放弃。"""
    for port in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, port))
            except OSError:
                continue
            return port
    raise SystemExit(f"{start}-{start + tries - 1} 端口全部被占用，请在 .env 里改 APP_PORT")


def _local_url(host: str, port: int) -> str:
    """0.0.0.0 监听时浏览器要访问 127.0.0.1，否则打不开。"""
    return f"http://{'127.0.0.1' if host in ('0.0.0.0', '::') else host}:{port}"


if __name__ == "__main__":
    import uvicorn

    port = _pick_port(APP_HOST, APP_PORT)
    url = _local_url(APP_HOST, port)

    if OPEN_BROWSER:
        # 等 uvicorn 起来再开浏览器，否则会看到“无法访问此网站”
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()

    print(f"\n  MiaChat 已启动：{url}")
    print("  关闭这个窗口即可退出\n", flush=True)

    uvicorn.run(app, host=APP_HOST, port=port, log_level="info")

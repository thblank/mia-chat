"""启动入口。

应用装配在 miachat/main.py，这里只保留一个固定的入口路径，
方便 `uvicorn app:app` 和在 PyCharm 里直接运行本文件。
"""

from miachat.main import app

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)

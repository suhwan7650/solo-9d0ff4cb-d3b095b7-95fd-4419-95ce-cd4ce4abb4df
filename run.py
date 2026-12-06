"""本地试跑入口：python run.py 或 flask --app run run。"""

from __future__ import annotations

import os

from app.service import create_app

app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    # 打开多线程，延迟试算期间页面仍可查询 /status、执行撤版
    app.run(host="0.0.0.0", port=port, threaded=True)

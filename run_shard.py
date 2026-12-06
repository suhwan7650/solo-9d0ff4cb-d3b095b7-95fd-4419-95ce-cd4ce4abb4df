"""分片工作进程入口：python run_shard.py --shard 0 --port 8101。

每个进程只加载输出层的一个切片（见 app.shard_worker / app.model.OutputLayerShard），
通过 HTTP 对外提供 /shard/score。docker compose 中分别以 --shard 0 / 1 启动两个容器。
"""

from __future__ import annotations

import argparse
import os

from app.shard_worker import create_shard_app


def main() -> None:
    parser = argparse.ArgumentParser(description="输出层分片工作进程")
    parser.add_argument("--shard", type=int, required=True, help="分片编号（0 起）")
    parser.add_argument(
        "--num-shards", type=int, default=int(os.environ.get("NUM_SHARDS", "2"))
    )
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8101")))
    parser.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    args = parser.parse_args()

    app = create_shard_app(args.shard, args.num_shards)
    # threaded：协调端并发请求两片，且延迟/超时演示需要并发不互相阻塞
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()

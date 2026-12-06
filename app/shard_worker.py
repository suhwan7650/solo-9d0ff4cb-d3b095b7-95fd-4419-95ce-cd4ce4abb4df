"""输出层分片工作进程。

每个工作进程是一个独立 OS 进程（docker compose 中的 shard-a / shard-b），
只持有输出层 W2/b2 的一段行（见 model.OutputLayerShard），不包含词嵌入、
位置嵌入与前馈层。它接收协调进程算好的共享隐状态，只在自己覆盖的规范编号
区间内计算 logits，回传：

* 至多 K 条片内候选（canonical_id + logit）；
* 定长汇总量：logit_max / exp_sum / shard_size（字段数与词表大小无关），
  供协调端按整张词表重建数值稳定的 softmax。

请求必须带 call_id；回包原样带回，协调端据此隔离迟到回包与重试。
"""

from __future__ import annotations

import time

import numpy as np
from flask import Flask, jsonify, request

from .model import HIDDEN_DIM, NUM_SHARDS, VOCAB_SIZE, OutputLayerShard

MAX_SHARD_DELAY_SECONDS = 30.0


class ShardError(Exception):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def create_shard_app(shard_index: int, num_shards: int = NUM_SHARDS) -> Flask:
    if not 0 <= shard_index < num_shards:
        raise ValueError(f"分片编号 {shard_index} 越界（共 {num_shards} 片）")

    app = Flask(__name__)
    # 进程内唯一的推理权重：输出层的本片切片
    shard = OutputLayerShard(shard_index, num_shards)
    app.config["SHARD"] = shard

    @app.errorhandler(ShardError)
    def _handle_shard_error(err: ShardError):
        return (
            jsonify(
                {
                    "error": err.message,
                    "status": err.status_code,
                    "shard_index": shard.shard_index,
                }
            ),
            err.status_code,
        )

    @app.errorhandler(400)
    def _handle_bad_request(_err):
        return (
            jsonify({"error": "请求体必须是 JSON 对象", "status": 400}),
            400,
        )

    @app.get("/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "shard_index": shard.shard_index,
                "num_shards": shard.num_shards,
                "canon_start": shard.canon_start,
                "canon_end": shard.canon_end,
            }
        )

    @app.get("/shard/info")
    def shard_info():
        """本分片的结构信息（覆盖区间、隐状态维度、权重字节数）。"""
        return jsonify(shard.describe())

    @app.get("/shard/weights")
    def shard_weights():
        """驻留本进程的推理权重：应只有 w2_shard / b2_shard 两段。"""
        return jsonify(
            {
                "total_bytes": shard.weight_bytes(),
                "arrays": shard.weight_breakdown(),
            }
        )

    @app.post("/shard/score")
    def shard_score():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            raise ShardError(400, "请求体必须是 JSON 对象")

        # —— call_id：必填，协调端用它隔离重试与迟到回包 ——
        call_id = body.get("call_id")
        if not isinstance(call_id, (int, str)) or isinstance(call_id, bool) or call_id == "":
            raise ShardError(400, "call_id 必须是非空整数或字符串")

        # —— 隐状态：协调进程 trunk 的输出，长度必须等于 HIDDEN_DIM ——
        hidden = body.get("hidden")
        if not isinstance(hidden, list) or len(hidden) != HIDDEN_DIM or not all(
            isinstance(x, (int, float)) and not isinstance(x, bool) for x in hidden
        ):
            raise ShardError(400, f"hidden 必须是长度 {HIDDEN_DIM} 的数字数组")

        # —— top_k：1..VOCAB_SIZE ——
        top_k = body.get("top_k")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not (
            1 <= top_k <= VOCAB_SIZE
        ):
            raise ShardError(400, f"top_k 必须是 [1, {VOCAB_SIZE}] 内的整数")

        # —— 延迟：仅用于演示超时，服务端限制 0~30s ——
        delay = body.get("delay", 0.0)
        if isinstance(delay, bool) or not isinstance(delay, (int, float)) or delay < 0:
            raise ShardError(400, "delay 必须是 >= 0 的数字（秒）")
        delay = min(float(delay), MAX_SHARD_DELAY_SECONDS)

        # —— 失败注入：置 true 时本片直接报错（不睡眠），用于演示失败定位 ——
        fail = body.get("fail", False)
        if not isinstance(fail, bool):
            raise ShardError(400, "fail 必须是布尔值")
        if fail:
            raise ShardError(500, f"分片 {shard.shard_index} 被注入故障（fail=true）")

        if delay > 0:
            time.sleep(delay)

        try:
            result = shard.score_shard(np.asarray(hidden, dtype=np.float64), top_k)
        except ValueError as err:
            raise ShardError(400, str(err)) from err

        # 原样带回调用编号；协调端只接受与本次调用一致的回包
        result["call_id"] = call_id
        result["delay_seconds"] = delay
        return jsonify(result)

    return app

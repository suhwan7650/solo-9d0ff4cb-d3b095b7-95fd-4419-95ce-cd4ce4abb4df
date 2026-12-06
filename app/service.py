"""Flask 服务层：版本开关、编号换算、受理语义与延迟试算。

撤版语义（对应需求“已受理的新版请求仍按受理时的编号返回”）：
* 请求在进入推理之前先“受理”：校验版本是否启用，并冻结一份该版本的词表快照；
* 受理之后即使 v2 被撤下，本次请求仍持有受理时的快照，
  输出按快照（即受理时的编号）换算并返回，不依赖当前启用状态；
* 撤下后新到达的 v2 请求会被直接拒绝（HTTP 409）；v1 始终可用。
"""

from __future__ import annotations

import threading
import time

from flask import Flask, jsonify, render_template, request

from .model import MAX_POSITIONS, NUM_SHARDS, TinyNumpyLM
from .shard_client import ShardCallError, ShardClient
from .sharding import (
    MAX_SHARD_WAIT_SECONDS,
    ShardingService,
    default_shard_endpoints,
)
from .vocab import (
    CANON_TOKENS,
    SPECIAL_ROLES,
    V1,
    V2,
    VERSIONS,
    VOCAB_SIZE,
    validate_versions,
)

MAX_DELAY_SECONDS = 30.0


class AcceptedRequest:
    """一次已受理请求：冻结受理时刻的版本快照与编号信息。"""

    def __init__(self, request_id: int, version_name: str, input_ids: list[int]) -> None:
        self.request_id = request_id
        self.version_name = version_name
        self.input_ids = list(input_ids)
        # 冻结快照：撤版后本请求仍按这份映射回包
        self.version = VERSIONS[version_name]
        self.accepted_at = time.monotonic()


class ModelService:
    def __init__(self) -> None:
        validate_versions()  # 启动即校验：v2 只能重排编号
        self.model = TinyNumpyLM()
        self._lock = threading.RLock()
        # v1 永久启用；v2 默认启用，可被撤下/重新启用
        self._enabled: set[str] = {"v1", "v2"}
        self._seq = 0
        # 在途请求（用于演示撤版时观察“已受理仍返回”）
        self._inflight: dict[int, AcceptedRequest] = {}
        # 累计统计
        self.accepted_counts = {"v1": 0, "v2": 0}
        self.rejected_counts = {"v1": 0, "v2": 0}

    # ---------- 版本管理 ----------
    def enabled_versions(self) -> list[str]:
        with self._lock:
            return [name for name in ("v1", "v2") if name in self._enabled]

    def ensure_version_enabled(self, version_name: str) -> None:
        """版本受理校验（不含在途登记）：未启用则计拒绝并抛 ServiceError(409)。"""
        with self._lock:
            if version_name not in self._enabled:
                self.rejected_counts[version_name] += 1
                raise ServiceError(
                    409,
                    f"版本 {version_name} 已撤下，当前仅接受："
                    f"{', '.join(sorted(self._enabled))}",
                )

    def set_v2_enabled(self, enabled: bool) -> dict[str, object]:
        with self._lock:
            before = set(self._enabled)
            if enabled:
                self._enabled.add("v2")
            else:
                self._enabled.discard("v2")  # v1 永远保留
            after = set(self._enabled)
            return {
                "changed": before != after,
                "enabled_versions": sorted(after),
                "inflight_v2": sum(
                    1 for req in self._inflight.values() if req.version_name == "v2"
                ),
            }

    def status(self) -> dict[str, object]:
        with self._lock:
            return {
                "enabled_versions": self.enabled_versions(),
                "inflight": [
                    {
                        "request_id": req.request_id,
                        "version": req.version_name,
                        "input_ids": req.input_ids,
                        "age_seconds": round(time.monotonic() - req.accepted_at, 3),
                    }
                    for req in self._inflight.values()
                ],
                "accepted_counts": dict(self.accepted_counts),
                "rejected_counts": dict(self.rejected_counts),
            }

    # ---------- 受理与推理 ----------
    def _accept(self, version_name: str, input_ids: list[int]) -> AcceptedRequest:
        """受理请求：校验版本与编号，冻结版本快照。未通过则抛 ServiceError。"""
        if version_name not in VERSIONS:
            self.rejected_counts.setdefault(version_name, 0)
            raise ServiceError(400, f"未知版本 {version_name!r}，可选 v1 / v2")
        with self._lock:
            if version_name not in self._enabled:
                self.rejected_counts[version_name] += 1
                raise ServiceError(
                    409,
                    f"版本 {version_name} 已撤下，当前仅接受："
                    f"{', '.join(sorted(self._enabled))}",
                )
            if not isinstance(input_ids, list) or not all(
                isinstance(i, int) and not isinstance(i, bool) for i in input_ids
            ):
                raise ServiceError(400, "input_ids 必须是整数数组")
            if len(input_ids) >= MAX_POSITIONS:
                raise ServiceError(
                    400, f"前缀最多 {MAX_POSITIONS - 1} 个词元（自动补 BOS 后不超过 {MAX_POSITIONS}）"
                )
            version = VERSIONS[version_name]
            for i in input_ids:
                if not 0 <= i < VOCAB_SIZE:
                    raise ServiceError(
                        400, f"编号 {i} 超出 {version_name} 词表范围 [0, {VOCAB_SIZE - 1}]"
                    )

            self._seq += 1
            req = AcceptedRequest(self._seq, version_name, input_ids)
            self._inflight[req.request_id] = req
            self.accepted_counts[version_name] += 1
            return req

    def score(self, version_name: str, input_ids: list[int], delay: float) -> dict[str, object]:
        req = self._accept(version_name, input_ids)  # 受理：快照已冻结
        try:
            if delay > 0:
                # 延迟窗口内可在 /status 看到在途请求，此时撤版不影响本次回包
                time.sleep(delay)

            version = req.version  # 受理时快照，不读取当前启用状态
            # 1) 请求版本编号 -> 规范编号（同一串词在两版下换算结果相同）
            bos = version.special_id("bos")
            canon_seq = [version.to_canon_id(bos)] + [
                version.to_canon_id(i) for i in req.input_ids
            ]
            # 2) 同一个 numpy 模型在规范编号空间推理
            out = self.model.score(canon_seq)
            # 3) 规范编号 -> 请求版本编号，按请求版本编号升序回包
            results = []
            for canon_id in range(VOCAB_SIZE):
                version_id = version.from_canon_id(canon_id)
                token = CANON_TOKENS[canon_id]
                role = SPECIAL_ROLES.get(token)
                results.append(
                    {
                        "token_id": version_id,  # 回包使用请求版本的编号
                        "canonical_id": canon_id,
                        "token": token,
                        "role": role,
                        "logit": float(out["logits"][canon_id]),
                        "score": float(out["probs"][canon_id]),
                    }
                )
            results.sort(key=lambda item: item["token_id"])

            return {
                "request_id": req.request_id,
                "version": req.version_name,
                "accepted_version_snapshot": req.version_name,
                "input_ids": req.input_ids,
                "canonical_input_ids": canon_seq,
                "input_tokens": [version.token_for_id(i) for i in req.input_ids],
                "delay_seconds": delay,
                "scores": results,
            }
        finally:
            with self._lock:
                self._inflight.pop(req.request_id, None)


class ServiceError(Exception):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def create_app() -> Flask:
    validate_versions()
    app = Flask(__name__)
    service = ModelService()
    app.config["MODEL_SERVICE"] = service

    # 分片协调：trunk 在本进程，输出层两片在两个独立工作进程（见 shard_worker）
    shard_client = ShardClient(default_shard_endpoints())
    sharding = ShardingService(service.model, shard_client)
    app.config["SHARDING_SERVICE"] = sharding

    @app.errorhandler(ServiceError)
    def _handle_service_error(err: ServiceError):
        return jsonify({"error": err.message, "status": err.status_code}), err.status_code

    @app.errorhandler(ShardCallError)
    def _handle_shard_call_error(err: ShardCallError):
        # 任一分片失败/超时：明确指出分片，本次不返回预测
        return (
            jsonify(
                {
                    "error": err.message,
                    "status": 504 if err.timeout else 502,
                    "failed_shards": err.failed_shards,
                    "timeout": err.timeout,
                }
            ),
            504 if err.timeout else 502,
        )

    @app.errorhandler(400)
    def _handle_bad_request(_err):
        return jsonify({"error": "请求体必须是 JSON 对象", "status": 400}), 400

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "enabled_versions": service.enabled_versions()})

    @app.get("/model/info")
    def model_info():
        return jsonify(service.model.describe())

    @app.get("/model/weights")
    def model_weights():
        """内存中的推理权重字节数。"""
        return jsonify(
            {
                "total_bytes": service.model.weight_bytes(),
                "arrays": service.model.weight_breakdown(),
            }
        )

    @app.get("/vocab")
    def vocab_overview():
        """两版编号对照表：同词项、同角色，仅编号不同。"""
        entries = []
        for canon_id, token in enumerate(CANON_TOKENS):
            entries.append(
                {
                    "canonical_id": canon_id,
                    "token": token,
                    "role": SPECIAL_ROLES.get(token),
                    "v1_id": V1.from_canon_id(canon_id),
                    "v2_id": V2.from_canon_id(canon_id),
                }
            )
        return jsonify(
            {
                "vocab_size": VOCAB_SIZE,
                "special_roles": dict(SPECIAL_ROLES),
                "entries": entries,
                "v2_permutation": list(V2.from_canonical),
            }
        )

    @app.get("/status")
    def status():
        return jsonify(service.status())

    @app.post("/admin/v2")
    def admin_v2():
        """启用 / 撤下新版词表。body: {"enabled": true|false}"""
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not isinstance(body.get("enabled"), bool):
            raise ServiceError(400, "body 必须是 {\"enabled\": true|false}")
        result = service.set_v2_enabled(body["enabled"])
        action = "enabled" if body["enabled"] else "disabled"
        return jsonify({"action": action, **result})

    @app.post("/score")
    def score():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            raise ServiceError(400, "请求体必须是 JSON 对象")

        version_name = body.get("version", "v1")
        input_ids = body.get("input_ids", [])
        delay = body.get("delay", 0.0)

        if isinstance(delay, bool) or not isinstance(delay, (int, float)) or delay < 0:
            raise ServiceError(400, "delay 必须是 >= 0 的数字（秒）")
        delay = min(float(delay), MAX_DELAY_SECONDS)

        result = service.score(version_name, input_ids, delay)
        return jsonify(result)

    # ---------------- 分片试算 ----------------
    @app.get("/sharding/status")
    def sharding_status():
        """两个分片工作进程的健康状态、覆盖区间与迟到回包登记。"""
        return jsonify(
            {
                "num_shards": NUM_SHARDS,
                "max_wait_seconds": MAX_SHARD_WAIT_SECONDS,
                "endpoints": [
                    {"shard_index": ep.index, "shard": ep.name, "url": ep.url}
                    for ep in shard_client.endpoints
                ],
                "health": shard_client.health(),
                "late_responses": shard_client.late_responses(),
            }
        )

    @app.post("/sharding/late/clear")
    def sharding_late_clear():
        cleared = shard_client.clear_late_responses()
        return jsonify({"cleared": cleared})

    @app.post("/score/sharded")
    def score_sharded():
        """分片试算：两个工作进程各算自己那段输出层，协调端汇总全局前 K。

        body:
          version: "v1" | "v2"
          input_ids: 该版本编号的前缀（自动补 BOS）
          top_k: 1..VOCAB_SIZE
          timeout: 本次等待上限（秒，0.05~30）
          shard_delays: {"0": 秒, "1": 秒}  可选，给指定分片注入延迟
          fail_shards: [0|1, ...]           可选，让指定分片直接报错
        """
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            raise ServiceError(400, "请求体必须是 JSON 对象")

        version_name = body.get("version", "v1")
        input_ids = body.get("input_ids", [])
        if not isinstance(input_ids, list) or not all(
            isinstance(i, int) and not isinstance(i, bool) for i in input_ids
        ):
            raise ServiceError(400, "input_ids 必须是整数数组")
        if len(input_ids) >= MAX_POSITIONS:
            raise ServiceError(
                400, f"前缀最多 {MAX_POSITIONS - 1} 个词元（自动补 BOS 后不超过 {MAX_POSITIONS}）"
            )
        # 版本受理与单机 /score 同一套开关语义（失败抛 ServiceError -> 409 并计拒绝）
        if version_name not in VERSIONS:
            raise ServiceError(400, f"未知版本 {version_name!r}，可选 v1 / v2")
        service.ensure_version_enabled(version_name)
        for i in input_ids:
            if not 0 <= i < VOCAB_SIZE:
                raise ServiceError(
                    400, f"编号 {i} 超出 {version_name} 词表范围 [0, {VOCAB_SIZE - 1}]"
                )

        # 参数默认值；具体校验统一在 ShardingService.score_sharded 内完成，
        # 这里把 ValueError 转成 400，ShardCallError 交由全局 errorhandler 处理。
        top_k = body.get("top_k", 5)
        timeout = body.get("timeout", 5.0)
        shard_delays = body.get("shard_delays")
        fail_shards = body.get("fail_shards")

        try:
            result = sharding.score_sharded(
                version_name=version_name,
                input_ids=input_ids,
                top_k=top_k,
                timeout=timeout,
                shard_delays=shard_delays,
                fail_shards=fail_shards,
            )
        except ValueError as err:
            raise ServiceError(400, str(err)) from err
        # ShardCallError 由全局 errorhandler 转 502/504（指出分片、不返回预测）
        return jsonify(result)

    return app

"""协调端 -> 两个输出层分片工作进程的 HTTP 客户端。

设计要点（对应分片试算需求）：

* 两个分片**并发**调用，协调端只等待统一的“本次等待上限” timeout；
* 任一分片失败（连接错误/HTTP 错误/回包非法）或超时，调用整体失败，
  错误信息指出具体分片，本次不产生任何预测结果；
* 每次调用带单调递增的 call_id，回包必须原样带回且一致才被接受；
  超时后才抵达的回包（迟到回包）不能混进后续重试：每个 call_id 只消费一次，
  迟到回包登记到 late_responses 并丢弃，绝不写入任何调用的结果。
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from .model import HIDDEN_DIM, VOCAB_SIZE

# 单次 HTTP（建连/读取）的兜底上限：正常路径由 timeout 参数控制等待上限
HTTP_SOCKET_TIMEOUT = 35.0
MAX_URL_BYTES = 1 << 20  # 分片回包很小，1MiB 足够


class ShardCallError(Exception):
    """分片试算失败：携带失败分片清单（可同时有多片失败/超时）。"""

    def __init__(
        self,
        message: str,
        failed_shards: list[dict[str, object]],
        *,
        timeout: bool = False,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.failed_shards = failed_shards
        self.timeout = timeout


@dataclass(frozen=True)
class ShardEndpoint:
    """一个分片工作进程的连接信息。"""

    index: int
    name: str
    url: str

    @property
    def score_url(self) -> str:
        return self.url.rstrip("/") + "/shard/score"

    @property
    def health_url(self) -> str:
        return self.url.rstrip("/") + "/health"


@dataclass
class _LateResponse:
    shard_index: int
    shard_name: str
    call_id: int
    arrived_after_seconds: float
    detail: str


class ShardClient:
    def __init__(self, endpoints: list[ShardEndpoint]) -> None:
        if not endpoints:
            raise ValueError("至少配置一个分片端点")
        self.endpoints = list(endpoints)
        self._seq_lock = threading.Lock()
        self._seq = 0
        self._late_lock = threading.Lock()
        self._late: list[_LateResponse] = []
        # 已结束调用的 call_id 集合：迟到回包据此识别并丢弃
        self._finished_calls: set[int] = set()
        self._finished_lock = threading.Lock()

    # ---------- 调用编号 ----------
    def _next_call_id(self) -> int:
        with self._seq_lock:
            self._seq += 1
            return self._seq

    # ---------- 迟到回包登记 ----------
    def _record_late(self, item: _LateResponse) -> None:
        with self._late_lock:
            # 只保留最近 100 条，避免演示长跑时无限增长
            self._late.append(item)
            del self._late[:-100]

    def late_responses(self) -> list[dict[str, object]]:
        with self._late_lock:
            return [
                {
                    "shard_index": x.shard_index,
                    "shard": x.shard_name,
                    "call_id": x.call_id,
                    "arrived_after_seconds": round(x.arrived_after_seconds, 3),
                    "detail": x.detail,
                }
                for x in self._late
            ]

    def clear_late_responses(self) -> int:
        with self._late_lock:
            n = len(self._late)
            self._late.clear()
            return n

    def _is_finished(self, call_id: int) -> bool:
        with self._finished_lock:
            return call_id in self._finished_calls

    def _mark_finished(self, call_id: int) -> None:
        with self._finished_lock:
            self._finished_calls.add(call_id)
            # 集合同样只留最近的一批
            if len(self._finished_calls) > 500:
                self._finished_calls.clear()
                self._finished_calls.add(call_id)

    # ---------- 健康检查 ----------
    def health(self) -> list[dict[str, object]]:
        outcomes: list[dict[str, object]] = []
        for ep in self.endpoints:
            try:
                with urllib.request.urlopen(ep.health_url, timeout=3.0) as resp:
                    payload = json.loads(resp.read(MAX_URL_BYTES).decode("utf-8"))
                outcomes.append(
                    {"shard": ep.name, "shard_index": ep.index, "ok": True, "detail": payload}
                )
            except Exception as err:  # noqa: BLE001 - 健康检查需汇总所有异常
                outcomes.append(
                    {
                        "shard": ep.name,
                        "shard_index": ep.index,
                        "ok": False,
                        "detail": f"{type(err).__name__}: {err}",
                    }
                )
        return outcomes

    # ---------- 单分片 HTTP ----------
    def _post_one(
        self, ep: ShardEndpoint, call_id: int, payload: dict[str, object]
    ) -> dict[str, object]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            ep.score_url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=HTTP_SOCKET_TIMEOUT) as resp:
                raw = resp.read(MAX_URL_BYTES)
        except urllib.error.HTTPError as err:
            try:
                err_body = json.loads(err.read().decode("utf-8"))
                detail = err_body.get("error", str(err))
            except Exception:  # noqa: BLE001
                detail = str(err)
            raise ShardCallError(
                detail,
                [{"shard": ep.name, "shard_index": ep.index, "reason": "http_error"}],
            ) from err
        except Exception as err:  # noqa: BLE001 - 连接/超时等统一归类
            raise ShardCallError(
                f"{type(err).__name__}: {err}",
                [{"shard": ep.name, "shard_index": ep.index, "reason": "connection_error"}],
            ) from err

        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception as err:  # noqa: BLE001
            raise ShardCallError(
                "回包不是合法 JSON",
                [{"shard": ep.name, "shard_index": ep.index, "reason": "bad_response"}],
            ) from err
        self._validate_response(ep, body, call_id)
        return body

    @staticmethod
    def _validate_response(
        ep: ShardEndpoint, body: dict[str, object], call_id: int
    ) -> None:
        """结构校验：call_id 一致、分片编号一致、定长汇总量与候选齐全。"""
        if body.get("call_id") != call_id:
            raise ShardCallError(
                f"回包 call_id={body.get('call_id')!r} 与本次调用 {call_id} 不一致",
                [{"shard": ep.name, "shard_index": ep.index, "reason": "call_id_mismatch"}],
            )
        if body.get("shard_index") != ep.index:
            raise ShardCallError(
                f"回包 shard_index={body.get('shard_index')} 与端点 {ep.index} 不一致",
                [{"shard": ep.name, "shard_index": ep.index, "reason": "shard_mismatch"}],
            )
        for key in ("canon_start", "canon_end", "shard_size", "logit_max", "exp_sum"):
            if not isinstance(body.get(key), (int, float)) or isinstance(body.get(key), bool):
                raise ShardCallError(
                    f"定长汇总量 {key} 缺失或非法",
                    [{"shard": ep.name, "shard_index": ep.index, "reason": "bad_response"}],
                )
        cands = body.get("candidates")
        if not isinstance(cands, list) or not cands:
            raise ShardCallError(
                "candidates 缺失或为空",
                [{"shard": ep.name, "shard_index": ep.index, "reason": "bad_response"}],
            )
        for cand in cands:
            if (
                not isinstance(cand, dict)
                or not isinstance(cand.get("canonical_id"), int)
                or isinstance(cand.get("canonical_id"), bool)
                or not isinstance(cand.get("logit"), (int, float))
            ):
                raise ShardCallError(
                    "候选条目结构非法",
                    [{"shard": ep.name, "shard_index": ep.index, "reason": "bad_response"}],
                )
            cid = cand["canonical_id"]
            if not 0 <= cid < VOCAB_SIZE:
                raise ShardCallError(
                    f"候选规范编号 {cid} 越界",
                    [{"shard": ep.name, "shard_index": ep.index, "reason": "bad_response"}],
                )

    # ---------- 并发分片试算 ----------
    def score_shards(
        self,
        hidden,
        top_k: int,
        timeout: float,
        delays: dict[int, float] | None = None,
        fail_shards: set[int] | None = None,
    ) -> dict[str, object]:
        """并发请求所有分片，timeout 为本次等待上限（秒）。

        成功：返回 {"call_id", "responses", "elapsed_seconds"}；
        失败：抛 ShardCallError，failed_shards 指出每个失败/超时分片。
        超时或失败后抵达的回包只登记到 late_responses，不影响本次及后续调用。
        """
        delays = delays or {}
        fail_shards = fail_shards or set()
        call_id = self._next_call_id()
        hidden_list = [float(x) for x in hidden]
        if len(hidden_list) != HIDDEN_DIM:
            raise ValueError(f"隐状态长度应为 {HIDDEN_DIM}")

        boxes: dict[int, dict[str, object]] = {
            ep.index: {"done": threading.Event(), "resp": None, "err": None}
            for ep in self.endpoints
        }
        started = time.monotonic()

        def worker(ep: ShardEndpoint) -> None:
            box = boxes[ep.index]
            try:
                resp = self._post_one(
                    ep,
                    call_id,
                    {
                        "call_id": call_id,
                        "hidden": hidden_list,
                        "top_k": top_k,
                        "delay": float(delays.get(ep.index, 0.0)),
                        "fail": ep.index in fail_shards,
                    },
                )
                box["resp"] = resp
            except ShardCallError as err:
                box["err"] = err
            except Exception as err:  # noqa: BLE001 - 兜底，避免线程静默死亡
                box["err"] = ShardCallError(
                    f"{type(err).__name__}: {err}",
                    [
                        {
                            "shard": ep.name,
                            "shard_index": ep.index,
                            "reason": "client_error",
                        }
                    ],
                )
            finally:
                box["done"].set()

        threads = [
            threading.Thread(
                target=worker, args=(ep,), name=f"shard-call-{call_id}-{ep.index}", daemon=True
            )
            for ep in self.endpoints
        ]
        for t in threads:
            t.start()

        # 统一等待上限：任何一片未在 timeout 内完成即整体判超时
        deadline = started + timeout
        failed: list[dict[str, object]] = []
        timed_out_shards: list[int] = []
        for ep in self.endpoints:
            remaining = max(0.0, deadline - time.monotonic())
            ok = boxes[ep.index]["done"].wait(timeout=remaining)
            if not ok:
                timed_out_shards.append(ep.index)
                failed.append(
                    {
                        "shard": ep.name,
                        "shard_index": ep.index,
                        "reason": "timeout",
                        "waited_seconds": round(timeout, 3),
                    }
                )
                continue
            err = boxes[ep.index]["err"]
            if err is not None:
                failed.extend(err.failed_shards)

        elapsed = time.monotonic() - started

        if not timed_out_shards:
            # 没有超时：所有线程均已结束，标记调用完成并返回/抛错
            self._mark_finished(call_id)
            if failed:
                names = ", ".join(
                    f"{f['shard']}(index={f['shard_index']}, {f['reason']})" for f in failed
                )
                raise ShardCallError(
                    f"分片试算失败，失败分片：{names}", failed
                )
            return {
                "call_id": call_id,
                "responses": [boxes[ep.index]["resp"] for ep in self.endpoints],
                "elapsed_seconds": round(elapsed, 3),
            }

        # 存在超时：本次调用不返回预测。后台线程稍后结束时，回包按迟到处理。
        timeout_names = ", ".join(
            f"{ep.name}(index={ep.index})"
            for ep in self.endpoints
            if ep.index in timed_out_shards
        )

        def reap() -> None:
            # 等待（仍在途的）线程结束；迟到回包登记后丢弃，绝不写入调用结果
            for t, ep in zip(threads, self.endpoints):
                t.join()
                box = boxes[ep.index]
                arrived = time.monotonic() - started
                if box["err"] is not None:
                    detail = f"迟到回包/错误：{box['err']}"
                else:
                    detail = "迟到回包已丢弃（未计入任何调用）"
                self._record_late(
                    _LateResponse(
                        shard_index=ep.index,
                        shard_name=ep.name,
                        call_id=call_id,
                        arrived_after_seconds=arrived,
                        detail=detail,
                    )
                )
            self._mark_finished(call_id)

        threading.Thread(target=reap, name=f"shard-reap-{call_id}", daemon=True).start()
        raise ShardCallError(
            f"分片试算超时（等待上限 {timeout:g}s），超时分片：{timeout_names}；本次不返回预测",
            failed,
            timeout=True,
        )

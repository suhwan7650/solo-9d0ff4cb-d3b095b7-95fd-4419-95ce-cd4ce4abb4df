"""分片试算协调层。

协调进程（Web 服务）保留模型 trunk（词嵌入/位置嵌入/前馈层），输出层按行
分给两个独立工作进程。一次分片试算的流程：

1. 与单机 /score 同一套受理逻辑：校验版本、冻结版本快照、换算规范编号；
2. trunk 前向得到共享隐状态 hidden（只算一次，原样发给两片）；
3. 并发请求两个分片（ShardClient），每片回传至多 K 条候选与定长汇总量
   （logit_max / exp_sum / shard_size）；
4. 仅凭定长汇总量在**整张词表**上重建数值稳定的 softmax 分母，
   再给候选打分，合并两片候选得到全局前 K，同分按规范编号升序；
5. 规范编号换算回请求版本编号回包，并附带与单机结果的逐位对照。

任一分片失败或超过本次等待上限：抛出 ShardCallError，指出分片，不返回预测。
"""

from __future__ import annotations

import math
import os

from .model import NUM_SHARDS, VOCAB_SIZE, TinyNumpyLM, shard_ranges
from .shard_client import ShardCallError, ShardClient, ShardEndpoint
from .vocab import CANON_TOKENS, SPECIAL_ROLES, VERSIONS

MAX_SHARD_WAIT_SECONDS = 30.0
MIN_SHARD_WAIT_SECONDS = 0.05


def default_shard_endpoints() -> list[ShardEndpoint]:
    """从环境变量读取分片地址（compose 中通过服务名 DNS 互访）。

    SHARD_URLS：逗号分隔的基础 URL，顺序即分片编号；
    SHARD_NAMES：可选，逗号分隔的分片名。
    """
    raw = os.environ.get(
        "SHARD_URLS",
        "http://127.0.0.1:8101,http://127.0.0.1:8102",
    )
    urls = [u.strip() for u in raw.split(",") if u.strip()]
    names_raw = os.environ.get("SHARD_NAMES", "shard-a,shard-b")
    names = [n.strip() for n in names_raw.split(",") if n.strip()]
    if len(names) < len(urls):
        names += [f"shard-{i}" for i in range(len(names), len(urls))]
    return [
        ShardEndpoint(index=i, name=names[i], url=urls[i]) for i in range(len(urls))
    ]


class ShardingService:
    def __init__(self, model: TinyNumpyLM, client: ShardClient | None = None) -> None:
        self.model = model
        self.client = client or ShardClient(default_shard_endpoints())
        self.ranges = shard_ranges(NUM_SHARDS)

    # ---------- 入参校验 ----------
    @staticmethod
    def _validate_top_k(top_k: object) -> int:
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise ValueError(f"top_k 必须是 [1, {VOCAB_SIZE}] 内的整数")
        if not 1 <= top_k <= VOCAB_SIZE:
            raise ValueError(f"top_k 必须在 [1, {VOCAB_SIZE}] 内")
        return top_k

    @staticmethod
    def _validate_timeout(timeout: object) -> float:
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise ValueError("timeout 必须是 >= 0 的数字（秒）")
        timeout = float(timeout)
        if timeout < MIN_SHARD_WAIT_SECONDS:
            raise ValueError(f"本次等待上限不能小于 {MIN_SHARD_WAIT_SECONDS} 秒")
        return min(timeout, MAX_SHARD_WAIT_SECONDS)

    @staticmethod
    def _validate_delays(delays: object) -> dict[int, float]:
        if not delays:
            return {}
        if not isinstance(delays, dict):
            raise ValueError("shard_delays 必须是 {分片编号: 秒数} 的对象")
        out: dict[int, float] = {}
        for key, val in delays.items():
            if isinstance(key, bool) or not isinstance(key, (int, str)):
                raise ValueError("shard_delays 的键必须是分片编号（0/1 或 \"0\"/\"1\"）")
            if isinstance(key, str) and not key.isdigit():
                raise ValueError("shard_delays 的键必须是分片编号（0/1 或 \"0\"/\"1\"）")
            idx = int(key)
            if not 0 <= idx < NUM_SHARDS:
                raise ValueError(f"分片编号 {idx} 越界（共 {NUM_SHARDS} 片）")
            if isinstance(val, bool) or not isinstance(val, (int, float)) or val < 0:
                raise ValueError("分片延迟必须是 >= 0 的数字（秒）")
            out[idx] = min(float(val), MAX_SHARD_WAIT_SECONDS)
        return out

    @staticmethod
    def _validate_fail_shards(fail_shards: object) -> set[int]:
        if fail_shards is None:
            return set()
        if not isinstance(fail_shards, list) or not all(
            isinstance(x, int) and not isinstance(x, bool) for x in fail_shards
        ):
            raise ValueError("fail_shards 必须是分片编号整数数组")
        out = set(fail_shards)
        for idx in out:
            if not 0 <= idx < NUM_SHARDS:
                raise ValueError(f"分片编号 {idx} 越界（共 {NUM_SHARDS} 片）")
        return out

    # ---------- 整表概率重建与全局合并 ----------
    @staticmethod
    def reconstruct_global(
        responses: list[dict[str, object]],
    ) -> tuple[float, float, list[dict[str, object]]]:
        """用各片定长汇总量重建整张词表的 softmax。

        各片本地做过 shift：exp_sum = sum(exp(logit - logit_max))。
        设全局最大值 m = max_s logit_max_s，则全局归一化分母
            Z = sum_s exp_sum_s * exp(logit_max_s - m)
        覆盖区间合并后必须恰好覆盖 0..VOCAB_SIZE-1，不重不漏。
        返回 (global_max, log_partition_Z, 全部候选列表)。
        """
        # 覆盖性校验：分片区间连续且拼满整张词表
        covered: list[int] = []
        for resp in responses:
            covered.extend(range(int(resp["canon_start"]), int(resp["canon_end"])))
        if sorted(covered) != list(range(VOCAB_SIZE)):
            raise ShardCallError(
                "分片覆盖区间合并后不等于整张词表 0..%d" % (VOCAB_SIZE - 1),
                [{"shard": "coordinator", "shard_index": -1, "reason": "coverage_error"}],
            )

        global_max = max(float(resp["logit_max"]) for resp in responses)
        log_z = 0.0
        for resp in responses:
            log_z += math.exp(float(resp["logit_max"]) - global_max) * float(
                resp["exp_sum"]
            )
        log_z = global_max + math.log(log_z)  # log(sum(exp(全表 logit)))

        candidates: list[dict[str, object]] = []
        for resp in responses:
            for cand in resp["candidates"]:
                candidates.append(
                    {
                        "canonical_id": int(cand["canonical_id"]),
                        "logit": float(cand["logit"]),
                        "shard_index": int(resp["shard_index"]),
                    }
                )
        return global_max, log_z, candidates

    def score_sharded(
        self,
        version_name: str,
        input_ids: list[int],
        top_k: int,
        timeout: float,
        shard_delays: dict[int, float] | None = None,
        fail_shards: set[int] | None = None,
    ) -> dict[str, object]:
        """执行一次完整分片试算并组装回包（失败时抛 ShardCallError）。"""
        top_k = self._validate_top_k(top_k)
        timeout = self._validate_timeout(timeout)
        shard_delays = self._validate_delays(shard_delays)
        fail_shards = self._validate_fail_shards(fail_shards)

        if version_name not in VERSIONS:
            raise ValueError(f"未知版本 {version_name!r}，可选 v1 / v2")
        version = VERSIONS[version_name]
        for i in input_ids:
            if not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < VOCAB_SIZE:
                raise ValueError(f"编号 {i} 超出 {version_name} 词表范围 [0, {VOCAB_SIZE - 1}]")

        # 1) 请求版本编号 -> 规范编号（自动补 BOS），与单机完全相同的换算
        bos = version.special_id("bos")
        canon_seq = [version.to_canon_id(bos)] + [
            version.to_canon_id(i) for i in input_ids
        ]

        # 2) trunk 前向：共享隐状态，只算一次
        hidden = self.model.trunk_forward(canon_seq)

        # 3) 并发分片（失败/超时在此抛出 ShardCallError，不产生预测）
        shard_outcome = self.client.score_shards(
            hidden,
            top_k=top_k,
            timeout=timeout,
            delays=shard_delays,
            fail_shards=fail_shards,
        )
        responses = shard_outcome["responses"]
        call_id = shard_outcome["call_id"]

        # 4) 整表 softmax 重建 + 全局前 K
        global_max, log_z, candidates = self.reconstruct_global(responses)
        for cand in candidates:
            # 按整张词表归一化后的概率（Z 由两片定长汇总量合成）
            cand["score"] = math.exp(cand["logit"] - log_z)

        # 全局排序：score 降序；同分按规范编号升序（规范约定，确定性）
        candidates.sort(key=lambda c: (-c["score"], c["canonical_id"]))
        global_topk = candidates[:top_k]

        results = []
        for rank, cand in enumerate(global_topk, start=1):
            canon_id = cand["canonical_id"]
            token = CANON_TOKENS[canon_id]
            results.append(
                {
                    "rank": rank,
                    "token_id": version.from_canon_id(canon_id),  # 请求版本编号
                    "canonical_id": canon_id,
                    "token": token,
                    "role": SPECIAL_ROLES.get(token),
                    "logit": cand["logit"],
                    "score": cand["score"],
                    "from_shard": cand["shard_index"],
                }
            )

        # 5) 单机对照：同一 trunk + 完整输出层在本进程重算一遍
        single = self.model.score(canon_seq)
        single_logits = single["logits"]
        single_probs = single["probs"]
        single_order = sorted(
            range(VOCAB_SIZE),
            key=lambda cid: (-float(single_probs[cid]), cid),
        )[:top_k]
        single_topk = [
            {
                "rank": rank,
                "token_id": version.from_canon_id(cid),
                "canonical_id": cid,
                "token": CANON_TOKENS[cid],
                "role": SPECIAL_ROLES.get(CANON_TOKENS[cid]),
                "logit": float(single_logits[cid]),
                "score": float(single_probs[cid]),
            }
            for rank, cid in enumerate(single_order, start=1)
        ]

        # 逐位对照：全局前 K 的编号顺序与概率必须与单机一致
        max_abs_score_diff = max(
            abs(a["score"] - b["score"]) for a, b in zip(results, single_topk)
        )
        order_match = [r["canonical_id"] for r in results] == [
            r["canonical_id"] for r in single_topk
        ]
        # 全表概率和（用重建分母换算回单机口径，校验 softmax 归一化）
        reconstructed_total = float(sum(math.exp(v - log_z) for v in single_logits))

        shard_summaries = [
            {
                "shard": ep.name,
                "shard_index": ep.index,
                "canon_start": int(resp["canon_start"]),
                "canon_end": int(resp["canon_end"]),
                "shard_size": int(resp["shard_size"]),
                "logit_max": float(resp["logit_max"]),
                "exp_sum": float(resp["exp_sum"]),
                "candidates_returned": len(resp["candidates"]),
                "delay_seconds": float(resp.get("delay_seconds", 0.0)),
            }
            for ep, resp in zip(self.client.endpoints, responses)
        ]

        return {
            "call_id": call_id,
            "version": version_name,
            "input_ids": list(input_ids),
            "canonical_input_ids": canon_seq,
            "input_tokens": [version.token_for_id(i) for i in input_ids],
            "top_k": top_k,
            "timeout_seconds": timeout,
            "num_shards": NUM_SHARDS,
            "global_logit_max": global_max,
            "global_log_partition": log_z,
            "reconstructed_prob_total": reconstructed_total,
            "shards": shard_summaries,
            "top_k_scores": results,
            "single_machine_top_k": single_topk,
            "consistency": {
                "order_match": order_match,
                "max_abs_score_diff": max_abs_score_diff,
            },
            "elapsed_seconds": shard_outcome["elapsed_seconds"],
            "late_responses_pending": len(self.client.late_responses()),
        }

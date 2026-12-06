"""内置 NumPy 小语言模型。

模型仅做演示，但具备真实的“推理权重”：词嵌入矩阵 + 位置嵌入 + 一个前馈层
+ 输出投影层，全部为内存中的 numpy 数组。前向过程为确定性计算：

    h = mean(embed[canon_ids] + pos_embed[positions])
    hidden = tanh(h @ W1.T + b1)
    logits = hidden @ W2.T + b2          # 输出层，按行切给两个分片进程
    scores = softmax(logits)

模型只认识规范编号（v1 编号）。v2 的输入必须先由词表层换算成规范编号，
因此两版编号对“同一串词”会产生逐位相同的得分。

输出层（W2/b2）是词表维度（VOCAB_SIZE 行）的投影，可以按行切分：
* 协调进程只保留 trunk（嵌入 + 前馈），输出共享的隐状态 hidden；
* 两个分片进程各持 W2/b2 的一段行，只在自己那段规范编号上算 logits；
* 借助定长汇总量（片内 logit 最大值与 exp 之和），协调端可在不收集
  全量 logits 的情况下，按整张词表重建 softmax 概率。
"""

from __future__ import annotations

import numpy as np

from .vocab import BOS_TOKEN, CANON_TOKENS, TOKEN_TO_CANON, VOCAB_SIZE

EMBED_DIM = 16
HIDDEN_DIM = 32
MAX_POSITIONS = 32
# 固定随机种子，保证每次容器启动权重一致、自测可复现
SEED = 20261206

DTYPE = np.float64
# 输出层固定切成两片，分别由两个独立工作进程持有
NUM_SHARDS = 2


def build_output_weights(seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """只构建输出层 W2/b2，RNG 调用顺序与 TinyNumpyLM 完全一致。

    分片工作进程用它取权重：前几个随机矩阵照常抽取后丢弃，驻留内存的
    推理权重就只有输出层（切片后仅剩本片那段行）。
    """
    rng = np.random.default_rng(seed)
    rng.normal(0.0, 0.5, size=(VOCAB_SIZE, EMBED_DIM))  # token_embed
    rng.normal(0.0, 0.1, size=(MAX_POSITIONS, EMBED_DIM))  # position_embed
    rng.normal(0.0, 0.5, size=(HIDDEN_DIM, EMBED_DIM))  # w1
    # b1/b2 为 zeros，不消耗 RNG
    w2 = rng.normal(0.0, 0.5, size=(VOCAB_SIZE, HIDDEN_DIM)).astype(DTYPE)
    b2 = np.zeros(VOCAB_SIZE, dtype=DTYPE)
    return w2, b2


def shard_ranges(num_shards: int = NUM_SHARDS) -> list[range]:
    """规范编号空间上的输出层分片区间，连续且不重不漏地覆盖 0..VOCAB_SIZE-1。"""
    base, rem = divmod(VOCAB_SIZE, num_shards)
    ranges: list[range] = []
    start = 0
    for idx in range(num_shards):
        size = base + (1 if idx < rem else 0)
        end = start + size
        ranges.append(range(start, end))
        start = end
    assert start == VOCAB_SIZE
    return ranges


class TinyNumpyLM:
    """纯 numpy 实现的迷你下一词评分模型（单机完整版，trunk + 完整输出层）。"""

    def __init__(self, seed: int = SEED) -> None:
        rng = np.random.default_rng(seed)

        # —— 推理权重（驻留内存的 ndarray）——
        self.token_embed = rng.normal(0.0, 0.5, size=(VOCAB_SIZE, EMBED_DIM)).astype(DTYPE)
        self.position_embed = rng.normal(
            0.0, 0.1, size=(MAX_POSITIONS, EMBED_DIM)
        ).astype(DTYPE)
        self.w1 = rng.normal(0.0, 0.5, size=(HIDDEN_DIM, EMBED_DIM)).astype(DTYPE)
        self.b1 = np.zeros(HIDDEN_DIM, dtype=DTYPE)
        self.w2, self.b2 = build_output_weights(seed)

        self.bos_canon_id = TOKEN_TO_CANON[BOS_TOKEN]
        self._rng = rng  # 预留：本演示不做随机采样

    # —— 权重内存占用 ——
    def weight_arrays(self) -> dict[str, np.ndarray]:
        """返回参与推理的全部权重数组（按名称）。"""
        return {
            "token_embed": self.token_embed,
            "position_embed": self.position_embed,
            "w1": self.w1,
            "b1": self.b1,
            "w2": self.w2,
            "b2": self.b2,
        }

    def weight_bytes(self) -> int:
        """驻留内存的推理权重总字节数（按 ndarray.nbytes 求和）。"""
        return int(sum(arr.nbytes for arr in self.weight_arrays().values()))

    def weight_breakdown(self) -> list[dict[str, object]]:
        return [
            {
                "name": name,
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "bytes": int(arr.nbytes),
            }
            for name, arr in self.weight_arrays().items()
        ]

    # —— 前向 ——
    def _check_inputs(self, canon_ids: list[int]) -> None:
        if not canon_ids:
            raise ValueError("输入序列至少应包含 BOS")
        if len(canon_ids) > MAX_POSITIONS:
            raise ValueError(f"序列长度 {len(canon_ids)} 超过上限 {MAX_POSITIONS}")
        for cid in canon_ids:
            if not 0 <= cid < VOCAB_SIZE:
                raise ValueError(f"规范编号 {cid} 越界")

    def trunk_forward(self, canon_ids: list[int]) -> np.ndarray:
        """输出层之前的共享计算：返回长度 HIDDEN_DIM 的隐状态（float64 一维数组）。

        分片推理时，该隐状态由协调进程算一次，原样发给两个分片进程，
        保证分片与单机走的是同一份 trunk 计算。
        """
        self._check_inputs(canon_ids)
        positions = np.arange(len(canon_ids), dtype=np.int64)
        ids = np.asarray(canon_ids, dtype=np.int64)
        h = self.token_embed[ids] + self.position_embed[positions]
        h = h.mean(axis=0)
        return np.tanh(h @ self.w1.T + self.b1)

    def output_logits(self, hidden: np.ndarray) -> np.ndarray:
        """完整输出层：隐状态 -> 全部 VOCAB_SIZE 个规范编号的 logits。"""
        return hidden @ self.w2.T + self.b2

    def forward(self, canon_ids: list[int]) -> np.ndarray:
        """输入规范编号序列（已含 BOS），输出每个规范编号的 logits。"""
        return self.output_logits(self.trunk_forward(canon_ids))

    def score(self, canon_ids: list[int]) -> dict[str, np.ndarray]:
        """返回规范编号空间下的 logits 与 softmax 得分（长度均为 VOCAB_SIZE）。"""
        logits = self.forward(canon_ids)
        shifted = logits - logits.max()
        exp = np.exp(shifted)
        probs = exp / exp.sum()
        return {"logits": logits, "probs": probs}

    def shard_output_weights(
        self, shard_index: int, num_shards: int = NUM_SHARDS
    ) -> dict[str, np.ndarray]:
        """取输出层 W2/b2 在指定分片上的行切片（按规范编号连续切分）。"""
        rng = shard_ranges(num_shards)[shard_index]
        return {
            "w2_shard": self.w2[rng.start : rng.stop, :].copy(),
            "b2_shard": self.b2[rng.start : rng.stop].copy(),
            "canon_start": rng.start,
            "canon_end": rng.stop,
        }

    @staticmethod
    def tokens_to_canon_ids(tokens: list[str]) -> list[int]:
        """词项序列 -> 规范编号，未知词落到 <unk>（两版共用同一特殊词角色）。"""
        from .vocab import UNK_TOKEN

        unk_id = TOKEN_TO_CANON[UNK_TOKEN]
        return [TOKEN_TO_CANON.get(tok, unk_id) for tok in tokens]

    def describe(self) -> dict[str, object]:
        return {
            "vocab_size": VOCAB_SIZE,
            "tokens": list(CANON_TOKENS),
            "embed_dim": EMBED_DIM,
            "hidden_dim": HIDDEN_DIM,
            "max_positions": MAX_POSITIONS,
            "dtype": str(DTYPE),
            "seed": SEED,
            "weight_bytes": self.weight_bytes(),
        }


class OutputLayerShard:
    """输出层的一个分片：只持有 W2/b2 的一段行，驻留在独立工作进程中。

    输入是协调进程算好的共享隐状态，输出仅限本分片覆盖的规范编号区间。
    权重由完整版模型按固定种子构建后切片得到，因此与单机严格同源。
    """

    def __init__(self, shard_index: int, num_shards: int = NUM_SHARDS, seed: int = SEED) -> None:
        if not 0 <= shard_index < num_shards:
            raise ValueError(f"分片编号 {shard_index} 越界（共 {num_shards} 片）")
        # 与单机同源（同种子、同 RNG 顺序）构建完整输出层后只保留本片切片，
        # 完整 W2/b2 随局部变量释放，工作进程驻留权重只有自己那段行。
        w2_full, b2_full = build_output_weights(seed)
        rng_ranges = shard_ranges(num_shards)
        rng = rng_ranges[shard_index]
        self.shard_index = shard_index
        self.num_shards = num_shards
        self.canon_start = rng.start
        self.canon_end = rng.stop
        self.w2_shard = w2_full[rng.start : rng.stop, :].copy()
        self.b2_shard = b2_full[rng.start : rng.stop].copy()

    @property
    def size(self) -> int:
        return self.canon_end - self.canon_start

    def logits_for(self, hidden: np.ndarray) -> np.ndarray:
        """隐状态 -> 本分片区间内的 logits（下标 0 对应规范编号 canon_start）。"""
        hidden = np.asarray(hidden, dtype=DTYPE)
        if hidden.shape != (HIDDEN_DIM,):
            raise ValueError(f"隐状态形状应为 ({HIDDEN_DIM},)，实际 {hidden.shape}")
        return hidden @ self.w2_shard.T + self.b2_shard

    def score_shard(
        self, hidden: np.ndarray, top_k: int
    ) -> dict[str, object]:
        """本分片试算：top-K 候选 + 定长汇总量。

        返回的定长汇总量（与词表大小无关、每片固定字段）：
        * logit_max：片内 logit 最大值（用于全局数值稳定的 softmax）；
        * exp_sum：sum(exp(logit - logit_max))，片内 exp 之和；
        * shard_size：本片覆盖的规范编号个数。
        协调端据此按整张词表重建 softmax：
            global_max = max(各片 logit_max)
            Z = sum(片 exp_sum * exp(片 logit_max - global_max))
            P(i) = exp(logit_i - global_max) / Z
        """
        logits = self.logits_for(hidden)
        local_max = float(logits.max())
        shifted = logits - local_max
        exp = np.exp(shifted)
        exp_sum = float(exp.sum())

        k = max(1, min(int(top_k), self.size))
        # 片内 top-K：先按值降序，同分按规范编号升序（规范顺序即确定性顺序）
        local_order = np.argsort(-logits, kind="stable")[:k]
        candidates = [
            {
                "canonical_id": self.canon_start + int(pos),
                "logit": float(logits[pos]),
            }
            for pos in local_order
        ]
        return {
            "shard_index": self.shard_index,
            "canon_start": self.canon_start,
            "canon_end": self.canon_end,
            "shard_size": self.size,
            "logit_max": local_max,
            "exp_sum": exp_sum,
            "candidates": candidates,
        }

    def weight_arrays(self) -> dict[str, np.ndarray]:
        return {"w2_shard": self.w2_shard, "b2_shard": self.b2_shard}

    def weight_breakdown(self) -> list[dict[str, object]]:
        return [
            {
                "name": name,
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "bytes": int(arr.nbytes),
            }
            for name, arr in self.weight_arrays().items()
        ]

    def weight_bytes(self) -> int:
        return int(sum(arr.nbytes for arr in self.weight_arrays().values()))

    def describe(self) -> dict[str, object]:
        return {
            "shard_index": self.shard_index,
            "num_shards": self.num_shards,
            "canon_start": self.canon_start,
            "canon_end": self.canon_end,
            "shard_size": self.size,
            "hidden_dim": HIDDEN_DIM,
            "dtype": str(DTYPE),
            "seed": SEED,
            "weight_bytes": self.weight_bytes(),
        }

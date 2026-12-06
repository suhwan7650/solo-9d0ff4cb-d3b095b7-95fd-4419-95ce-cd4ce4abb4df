"""输出层分片试算的端到端自测（标准库 unittest + 真实子进程）。

启动方式：两个分片工作进程以独立 OS 子进程运行 run_shard.py（端口 8201/8202），
协调进程（Flask test_client，进程内）通过 HTTP 并发访问它们，与生产 compose
拓扑一致。覆盖：

1. 分片结构：两片区间拼满整张词表、每片只持输出层切片，分片 logits 与单机同源；
2. 正常分片试算：全局前 K 与单机 /score 编号顺序/概率逐位一致，回包用请求版本编号；
3. 整表概率：仅凭各片定长汇总量重建的 softmax 归一化（和≈1）；
4. K 边界（K=1 / K=VOCAB_SIZE）与同分按规范编号升序；
5. 超时：超过等待上限返回 504 并指出分片、不返回预测；
6. 失败注入：分片报错返回 502 并指出分片；
7. 迟到隔离：超时后的迟到回包登记丢弃，重试成功且不被污染；
8. 撤版语义对分片接口同样生效（v2 撤下后 409）。
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import unittest
import urllib.request
from pathlib import Path

import numpy as np

from app.model import HIDDEN_DIM, NUM_SHARDS, VOCAB_SIZE, TinyNumpyLM, shard_ranges
from app.service import create_app
from app.vocab import V1, V2

ROOT = Path(__file__).resolve().parent.parent
SHARD_PORTS = [8201, 8202]
SHARD_URLS = ",".join(f"http://127.0.0.1:{p}" for p in SHARD_PORTS)


def _wait_port(port: int, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.5)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                # 再确认 /health 已就绪
                try:
                    with urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/health", timeout=1.0
                    ) as resp:
                        if json.loads(resp.read())["status"] == "ok":
                            return
                except Exception:  # noqa: BLE001
                    pass
        time.sleep(0.15)
    raise RuntimeError(f"分片端口 {port} 未在 {timeout}s 内就绪")


class ShardedApiTests(unittest.TestCase):
    processes: list[subprocess.Popen] = []

    @classmethod
    def setUpClass(cls) -> None:
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        for idx, port in enumerate(SHARD_PORTS):
            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(ROOT / "run_shard.py"),
                    "--shard",
                    str(idx),
                    "--port",
                    str(port),
                    "--host",
                    "127.0.0.1",
                ],
                cwd=ROOT,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            cls.processes.append(proc)
        for port in SHARD_PORTS:
            _wait_port(port)

        env["SHARD_URLS"] = SHARD_URLS
        env["SHARD_NAMES"] = "shard-a,shard-b"
        # 协调端：用同一套 URL 构建 app（create_app 经 default_shard_endpoints 读取环境变量）
        os.environ["SHARD_URLS"] = SHARD_URLS
        os.environ["SHARD_NAMES"] = "shard-a,shard-b"
        cls.app = create_app()
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls) -> None:
        for proc in cls.processes:
            proc.terminate()
        for proc in cls.processes:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        cls.processes.clear()

    def setUp(self) -> None:
        self.client.post("/admin/v2", json={"enabled": True})
        self.client.post("/sharding/late/clear")

    # ---------- 结构与权重 ----------
    def test_01_shard_ranges_cover_full_vocab(self) -> None:
        ranges = shard_ranges(NUM_SHARDS)
        covered = [cid for r in ranges for cid in r]
        self.assertEqual(covered, list(range(VOCAB_SIZE)))
        status = self.client.get("/sharding/status").get_json()
        self.assertEqual(len(status["endpoints"]), NUM_SHARDS)
        self.assertTrue(all(h["ok"] for h in status["health"]))

    def test_02_shard_holds_only_its_output_slice(self) -> None:
        # 两个子进程的 /shard/weights 都只能看到 w2_shard / b2_shard
        full = TinyNumpyLM()
        ranges = shard_ranges(NUM_SHARDS)
        for idx, port in enumerate(SHARD_PORTS):
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/shard/weights"
            ) as resp:
                weights = json.loads(resp.read())
            names = {a["name"] for a in weights["arrays"]}
            self.assertEqual(names, {"w2_shard", "b2_shard"})
            r = ranges[idx]
            w2_bytes = full.w2[r.start : r.stop].nbytes
            b2_bytes = full.b2[r.start : r.stop].nbytes
            self.assertEqual(weights["total_bytes"], w2_bytes + b2_bytes)

            info = json.loads(
                urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/shard/info"
                ).read()
            )
            self.assertEqual((info["canon_start"], info["canon_end"]), (r.start, r.stop))

    def test_03_shard_logits_match_single_machine(self) -> None:
        # 直接在进程内对照：分片拼接 logits 必须等于完整模型 logits
        from app.model import OutputLayerShard

        model = TinyNumpyLM()
        canon = [V1.special_id("bos"), V1.id_for_token("the"), V1.id_for_token("cat")]
        canon = [V1.to_canon_id(x) for x in canon]
        hidden = model.trunk_forward(canon)
        piece = np.concatenate(
            [OutputLayerShard(i).logits_for(hidden) for i in range(NUM_SHARDS)]
        )
        self.assertTrue(np.allclose(piece, model.forward(canon), atol=1e-15))
        self.assertEqual(hidden.shape, (HIDDEN_DIM,))

    # ---------- 正常试算与一致性 ----------
    def test_04_sharded_matches_single_machine_topk(self) -> None:
        ids = [V1.id_for_token("the"), V1.id_for_token("cat")]
        resp = self.client.post(
            "/score/sharded",
            json={"version": "v1", "input_ids": ids, "top_k": 5, "timeout": 5},
        )
        self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
        body = resp.get_json()

        single = self.client.post(
            "/score", json={"version": "v1", "input_ids": ids}
        ).get_json()
        single_by_canon = {r["canonical_id"]: r["score"] for r in single["scores"]}

        # 全局前 K 与单机前 K 编号顺序一致
        expect_order = sorted(
            single_by_canon, key=lambda cid: (-single_by_canon[cid], cid)
        )[:5]
        self.assertEqual(
            [r["canonical_id"] for r in body["top_k_scores"]], expect_order
        )
        # 逐位概率一致（同一模型、同一 trunk，仅输出层分进程计算）
        for row in body["top_k_scores"]:
            self.assertAlmostEqual(
                row["score"], single_by_canon[row["canonical_id"]], places=14
            )
        self.assertTrue(body["consistency"]["order_match"])
        self.assertLess(body["consistency"]["max_abs_score_diff"], 1e-12)
        # 整表重建概率归一化
        self.assertAlmostEqual(body["reconstructed_prob_total"], 1.0, places=12)
        # 每片候选不超过 K
        for shard in body["shards"]:
            self.assertLessEqual(shard["candidates_returned"], 5)
            # 定长汇总量字段固定存在
            for key in ("logit_max", "exp_sum", "shard_size"):
                self.assertIn(key, shard)

    def test_05_response_uses_request_version_numbering(self) -> None:
        words = ["the", "cat", "dog"]
        v1_ids = [V1.id_for_token(t) for t in words]
        v2_ids = [V2.id_for_token(t) for t in words]
        r1 = self.client.post(
            "/score/sharded",
            json={"version": "v1", "input_ids": v1_ids, "top_k": 8, "timeout": 5},
        )
        r2 = self.client.post(
            "/score/sharded",
            json={"version": "v2", "input_ids": v2_ids, "top_k": 8, "timeout": 5},
        )
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 200)
        j1, j2 = r1.get_json(), r2.get_json()
        # 同一串词：规范编号顺序一致
        self.assertEqual(
            [r["canonical_id"] for r in j1["top_k_scores"]],
            [r["canonical_id"] for r in j2["top_k_scores"]],
        )
        # 回包 token_id 是各自请求版本的编号
        for row in j2["top_k_scores"]:
            self.assertEqual(row["token_id"], V2.from_canon_id(row["canonical_id"]))
        for row in j1["top_k_scores"]:
            self.assertEqual(row["token_id"], V1.from_canon_id(row["canonical_id"]))
        # 概率逐位一致
        for a, b in zip(j1["top_k_scores"], j2["top_k_scores"]):
            self.assertAlmostEqual(a["score"], b["score"], places=14)

    def test_06_topk_boundaries_and_tie_break(self) -> None:
        ids = [V1.id_for_token("runs")]
        # K=1
        r1 = self.client.post(
            "/score/sharded",
            json={"version": "v1", "input_ids": ids, "top_k": 1, "timeout": 5},
        )
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(len(r1.get_json()["top_k_scores"]), 1)
        # K=VOCAB_SIZE：每片最多回 K，全局合并后应能取满整张词表
        r_all = self.client.post(
            "/score/sharded",
            json={"version": "v1", "input_ids": ids, "top_k": VOCAB_SIZE, "timeout": 5},
        )
        self.assertEqual(r_all.status_code, 200)
        body = r_all.get_json()
        self.assertEqual(len(body["top_k_scores"]), VOCAB_SIZE)
        scores = [r["score"] for r in body["top_k_scores"]]
        self.assertEqual(scores, sorted(scores, reverse=True))
        # 同分按规范编号升序：检查所有等值相邻对
        for a, b in zip(body["top_k_scores"], body["top_k_scores"][1:]):
            if a["score"] == b["score"]:
                self.assertLess(a["canonical_id"], b["canonical_id"])
        # 非法 K
        bad = self.client.post(
            "/score/sharded",
            json={"version": "v1", "input_ids": ids, "top_k": 0, "timeout": 5},
        )
        self.assertEqual(bad.status_code, 400)
        bad = self.client.post(
            "/score/sharded",
            json={"version": "v1", "input_ids": ids, "top_k": VOCAB_SIZE + 1, "timeout": 5},
        )
        self.assertEqual(bad.status_code, 400)

    # ---------- 超时 / 失败 / 迟到隔离 ----------
    def test_07_timeout_points_to_shard_and_returns_no_prediction(self) -> None:
        resp = self.client.post(
            "/score/sharded",
            json={
                "version": "v1",
                "input_ids": [1, 2],
                "top_k": 3,
                "timeout": 0.5,
                "shard_delays": {"1": 1.2},  # 分片 1 睡 1.2s，超过 0.5s 上限
            },
        )
        self.assertEqual(resp.status_code, 504)
        body = resp.get_json()
        self.assertTrue(body["timeout"])
        failed = body["failed_shards"]
        self.assertEqual([f["shard_index"] for f in failed], [1])
        self.assertEqual(failed[0]["reason"], "timeout")
        self.assertNotIn("top_k_scores", body)  # 本次不返回预测

        # 迟到回包最终被登记（reap 线程），而不是抛进下一次调用。
        # 分片 1 约在超时后 0.7s 返回，留足调度余量。
        deadline = time.monotonic() + 6
        while time.monotonic() < deadline:
            late = self.client.get("/sharding/status").get_json()["late_responses"]
            if any(x["shard_index"] == 1 for x in late):
                break
            time.sleep(0.1)
        late = self.client.get("/sharding/status").get_json()["late_responses"]
        self.assertTrue(any(x["shard_index"] == 1 for x in late))
        # 同一 call_id：两片迟到回包都被隔离，且都不产生预测
        call_ids = {x["call_id"] for x in late}
        self.assertEqual(len(call_ids), 1)

    def test_08_retry_after_timeout_succeeds_and_ignores_late(self) -> None:
        # 先制造一次超时
        timeout_resp = self.client.post(
            "/score/sharded",
            json={
                "version": "v1",
                "input_ids": [4, 5, 6],
                "top_k": 5,
                "timeout": 0.4,
                "shard_delays": {"0": 1.2},
            },
        )
        self.assertEqual(timeout_resp.status_code, 504)
        # 从迟到登记里拿到超时调用的 call_id
        deadline = time.monotonic() + 6
        timed_out_call_id = None
        while time.monotonic() < deadline:
            late = self.client.get("/sharding/status").get_json()["late_responses"]
            if late:
                timed_out_call_id = late[-1]["call_id"]
                break
            time.sleep(0.1)
        self.assertIsNotNone(timed_out_call_id)

        # 立即重试（无延迟）：必须成功，且 call_id 与超时调用不同
        retry = self.client.post(
            "/score/sharded",
            json={"version": "v1", "input_ids": [4, 5, 6], "top_k": 5, "timeout": 5},
        )
        self.assertEqual(retry.status_code, 200, retry.get_data(as_text=True))
        rbody = retry.get_json()
        self.assertNotEqual(rbody["call_id"], timed_out_call_id)
        self.assertEqual(len(rbody["top_k_scores"]), 5)

        # 重试结果与单机一致（迟到回包未污染）
        single = self.client.post(
            "/score", json={"version": "v1", "input_ids": [4, 5, 6]}
        ).get_json()
        single_order = sorted(
            ((r["canonical_id"], r["score"]) for r in single["scores"]),
            key=lambda x: (-x[1], x[0]),
        )[:5]
        self.assertEqual(
            [r["canonical_id"] for r in rbody["top_k_scores"]],
            [cid for cid, _ in single_order],
        )
        for row, (cid, score) in zip(rbody["top_k_scores"], single_order):
            self.assertAlmostEqual(row["score"], score, places=14)

        # 迟到登记保留（审计可见），但重试响应里没有任何迟到数据
        late = self.client.get("/sharding/status").get_json()["late_responses"]
        self.assertTrue(any(x["call_id"] == timed_out_call_id for x in late))

    def test_09_failure_injection_points_to_shard(self) -> None:
        resp = self.client.post(
            "/score/sharded",
            json={
                "version": "v1",
                "input_ids": [1],
                "top_k": 3,
                "timeout": 5,
                "fail_shards": [0],
            },
        )
        self.assertEqual(resp.status_code, 502)
        body = resp.get_json()
        self.assertFalse(body["timeout"])
        self.assertEqual([f["shard_index"] for f in body["failed_shards"]], [0])
        self.assertNotIn("top_k_scores", body)

    def test_10_disabled_version_rejected_on_sharded_endpoint(self) -> None:
        self.client.post("/admin/v2", json={"enabled": False})
        resp = self.client.post(
            "/score/sharded",
            json={"version": "v2", "input_ids": [1, 2], "top_k": 3, "timeout": 5},
        )
        self.assertEqual(resp.status_code, 409)
        self.client.post("/admin/v2", json={"enabled": True})

    def test_11_bad_requests(self) -> None:
        # 越界编号
        r = self.client.post(
            "/score/sharded",
            json={"version": "v1", "input_ids": [VOCAB_SIZE], "top_k": 3, "timeout": 5},
        )
        self.assertEqual(r.status_code, 400)
        # 非法等待上限
        r = self.client.post(
            "/score/sharded",
            json={"version": "v1", "input_ids": [1], "top_k": 3, "timeout": 0},
        )
        self.assertEqual(r.status_code, 400)
        # 非法分片延迟
        r = self.client.post(
            "/score/sharded",
            json={
                "version": "v1",
                "input_ids": [1],
                "top_k": 3,
                "timeout": 5,
                "shard_delays": {"9": 1},
            },
        )
        self.assertEqual(r.status_code, 400)
        # 非 JSON body
        r = self.client.post(
            "/score/sharded", data="not-json", content_type="text/plain"
        )
        self.assertEqual(r.status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)

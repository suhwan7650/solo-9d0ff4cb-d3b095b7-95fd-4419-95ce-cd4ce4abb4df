"""端到端自测（标准库 unittest，无需额外依赖）。

覆盖：
1. 词表置换合法性：两版词项/角色一致，v2 仅编号重排，双向映射互逆；
2. 换号一致性：同一串词在 v1/v2 编号下逐词得分完全一致，回包使用请求版本编号；
3. 撤版语义：撤下 v2 后新 v2 请求 409，v1 始终可用；
4. 在途语义：已受理的 v2 延迟请求在撤版后仍按受理时的 v2 编号回包；
5. 权重字节：/model/weights 的汇总与各 ndarray.nbytes 之和一致；
6. 输入校验：越界编号、未知版本、非法延迟等返回 400。
"""

from __future__ import annotations

import threading
import time
import unittest

from app.service import create_app
from app.vocab import CANON_TOKENS, V1, V2, VOCAB_SIZE, validate_versions


class VocabPermutationTests(unittest.TestCase):
    def test_permutation_is_renumber_only(self) -> None:
        validate_versions()  # 启动自检不抛异常
        # 词项集合一致、等长无重复
        self.assertEqual(sorted(V1.tokens), sorted(V2.tokens))
        self.assertEqual(len(set(V2.tokens)), VOCAB_SIZE)
        # v2 确实重排了
        self.assertNotEqual(V1.tokens, V2.tokens)
        # 双向映射互逆
        for cid in range(VOCAB_SIZE):
            v2_id = V2.from_canon_id(cid)
            self.assertEqual(V2.to_canon_id(v2_id), cid)
        # 特殊词角色绑定在相同词项上，只是编号不同
        for role in ("pad", "bos", "eos", "unk"):
            v1_id, v2_id = V1.special_id(role), V2.special_id(role)
            self.assertEqual(V1.token_for_id(v1_id), V2.token_for_id(v2_id))
            self.assertEqual(V1.role_for_id(v1_id), role)
            self.assertEqual(V2.role_for_id(v2_id), role)


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = create_app()
        self.client = self.app.test_client()
        # 每个用例前恢复默认：v1/v2 均启用
        self.client.post("/admin/v2", json={"enabled": True})

    def _scores_by_canon(self, resp_json: dict) -> dict[int, float]:
        return {row["canonical_id"]: row["score"] for row in resp_json["scores"]}

    def test_same_words_same_scores_across_versions(self) -> None:
        # 同一串词 ["the", "cat"]，分别换成两版编号
        words = ["the", "cat"]
        v1_ids = [V1.id_for_token(t) for t in words]
        v2_ids = [V2.id_for_token(t) for t in words]
        # 编号确实不同（至少一个不同），但词项相同
        self.assertNotEqual(v1_ids, v2_ids)

        r1 = self.client.post("/score", json={"version": "v1", "input_ids": v1_ids})
        r2 = self.client.post("/score", json={"version": "v2", "input_ids": v2_ids})
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 200)
        j1, j2 = r1.get_json(), r2.get_json()

        # 回包编号空间正确：行按请求版本编号升序，编号集合为 0..V-1
        self.assertEqual([row["token_id"] for row in j1["scores"]], list(range(VOCAB_SIZE)))
        self.assertEqual([row["token_id"] for row in j2["scores"]], list(range(VOCAB_SIZE)))
        for row in j2["scores"]:
            self.assertEqual(row["token_id"], V2.from_canon_id(row["canonical_id"]))
            self.assertEqual(row["token"], CANON_TOKENS[row["canonical_id"]])

        # 输入词项一致、规范编号一致 -> 同一串词
        self.assertEqual(j1["input_tokens"], j2["input_tokens"])
        self.assertEqual(j1["canonical_input_ids"], j2["canonical_input_ids"])

        # 逐词得分必须一致（同一模型，仅编号不同）
        s1, s2 = self._scores_by_canon(j1), self._scores_by_canon(j2)
        self.assertEqual(set(s1), set(s2))
        for cid in s1:
            self.assertAlmostEqual(s1[cid], s2[cid], places=15)
        # softmax 概率和为 1
        self.assertAlmostEqual(sum(s1.values()), 1.0, places=12)

    def test_disable_rejects_new_v2_but_keeps_v1(self) -> None:
        off = self.client.post("/admin/v2", json={"enabled": False})
        self.assertEqual(off.status_code, 200)
        self.assertEqual(off.get_json()["enabled_versions"], ["v1"])

        bad = self.client.post("/score", json={"version": "v2", "input_ids": [1, 2]})
        self.assertEqual(bad.status_code, 409)
        self.assertIn("撤下", bad.get_json()["error"])

        good = self.client.post("/score", json={"version": "v1", "input_ids": [1, 2]})
        self.assertEqual(good.status_code, 200)
        self.assertEqual(good.get_json()["version"], "v1")

        # 重新启用后 v2 恢复
        self.client.post("/admin/v2", json={"enabled": True})
        ok = self.client.post("/score", json={"version": "v2", "input_ids": [1, 2]})
        self.assertEqual(ok.status_code, 200)

    def test_inflight_v2_returns_accepted_numbering_after_disable(self) -> None:
        holder: dict[str, object] = {}

        def delayed_request() -> None:
            resp = self.client.post(
                "/score",
                json={"version": "v2", "input_ids": [V2.id_for_token("the")], "delay": 1.5},
            )
            holder["status"] = resp.status_code
            holder["json"] = resp.get_json()

        t = threading.Thread(target=delayed_request)
        t.start()
        try:
            # 等待服务端受理（请求进入在途表）
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                inflight = self.client.get("/status").get_json()["inflight"]
                if inflight and inflight[0]["version"] == "v2":
                    break
                time.sleep(0.05)
            else:
                self.fail("延迟请求未出现在在途表中")

            # 受理后撤版
            off = self.client.post("/admin/v2", json={"enabled": False})
            self.assertEqual(off.get_json()["inflight_v2"], 1)

            # 撤版后新 v2 请求立即被拒
            rejected = self.client.post(
                "/score", json={"version": "v2", "input_ids": [0]}
            )
            self.assertEqual(rejected.status_code, 409)
        finally:
            t.join(timeout=10)

        self.assertFalse(t.is_alive())
        self.assertEqual(holder["status"], 200)  # 已受理请求正常回包
        body = holder["json"]
        self.assertEqual(body["version"], "v2")
        self.assertEqual(body["accepted_version_snapshot"], "v2")
        # 回包仍按受理时的 v2 编号
        self.assertEqual([r["token_id"] for r in body["scores"]], list(range(VOCAB_SIZE)))
        for row in body["scores"]:
            self.assertEqual(row["token_id"], V2.from_canon_id(row["canonical_id"]))

        self.client.post("/admin/v2", json={"enabled": True})

    def test_weight_bytes_match_arrays(self) -> None:
        info = self.client.get("/model/info").get_json()
        weights = self.client.get("/model/weights").get_json()
        expected = sum(a["bytes"] for a in weights["arrays"])
        self.assertEqual(weights["total_bytes"], expected)
        self.assertEqual(info["weight_bytes"], expected)
        self.assertGreater(expected, 0)
        names = {a["name"] for a in weights["arrays"]}
        self.assertEqual(
            names, {"token_embed", "position_embed", "w1", "b1", "w2", "b2"}
        )

    def test_input_validation(self) -> None:
        # 越界编号
        r = self.client.post("/score", json={"version": "v1", "input_ids": [VOCAB_SIZE]})
        self.assertEqual(r.status_code, 400)
        # 未知版本
        r = self.client.post("/score", json={"version": "v9", "input_ids": [1]})
        self.assertEqual(r.status_code, 400)
        # 非法延迟
        r = self.client.post(
            "/score", json={"version": "v1", "input_ids": [1], "delay": -1}
        )
        self.assertEqual(r.status_code, 400)
        # 非 JSON body
        r = self.client.post("/score", data="not-json", content_type="text/plain")
        self.assertEqual(r.status_code, 400)
        # 空前缀允许（仅 BOS）
        r = self.client.post("/score", json={"version": "v1", "input_ids": []})
        self.assertEqual(r.status_code, 200)

    def test_vocab_and_status_endpoints(self) -> None:
        vocab = self.client.get("/vocab").get_json()
        self.assertEqual(vocab["vocab_size"], VOCAB_SIZE)
        self.assertEqual(len(vocab["entries"]), VOCAB_SIZE)
        # v2 置换表与词表对象一致
        self.assertEqual(vocab["v2_permutation"], list(V2.from_canonical))

        status = self.client.get("/status").get_json()
        self.assertIn("v1", status["enabled_versions"])
        self.assertIn("v2", status["enabled_versions"])
        self.assertEqual(status["inflight"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)

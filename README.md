# 双编号词元 · NumPy 小模型本地试跑

终端升级后换了词元编号，但两版终端必须共用**同一个语言模型**。本项目用 Flask 提供本地试跑页，
内置一个纯 NumPy 的小模型，并提供两版词表：

- **v1（旧版）**：编号即模型内部的“规范编号”，永远启用；
- **v2（新版）**：词项集合、特殊词角色（`<pad>/<bos>/<eos>/<unk>`）与 v1 完全一致，
  **唯一区别是编号被重排**（一个固定置换，见 `app/vocab.py`），可在页面上启用/撤下。

此外，输出层（`W2/b2`）按规范编号切成两半，分别驻留在**两个独立工作进程**中，
试跑页提供“分片试算”，用于核对分片部署后的下一词元预测与单机完全一致。

## 设计要点

### 1. 只允许重排编号

`app/vocab.py` 在启动时执行 `validate_versions()` 自检，保证：

- 两版词项多重集合完全一致（20 个词：4 特殊词 + 16 普通词），无新增/删除；
- v2 的编号映射是 `0..19` 的合法置换，且双向映射互逆；
- 特殊词角色绑定在**相同词项**上，仅编号不同（如 `<bos>`：v1=1，v2=4）。

### 2. 同一模型，同一串词，得分一致；回包用请求版本编号

模型（`app/model.py`）只认识规范编号。请求进入后：

1. 用**请求版本**的映射把输入编号换算成规范编号（自动补 `<bos>`）；
2. 同一个 NumPy 模型在规范编号空间推理，输出 logits 与 softmax 得分；
3. 输出再换算回**请求版本**的编号，按请求版本编号升序回包。

因此同一串词无论用哪版编号提交，逐词得分完全一致（实测差值为 `0.0`），
而回包中的 `token_id` 始终是请求版本的编号。

### 3. 撤版语义：已受理请求不受影响

- 请求在推理前先“受理”：校验版本启用状态，并**冻结一份该版本的词表快照**；
- 撤下 v2 后，新到达的 v2 请求返回 `409`，v1 始终可用；
- 已受理的在途 v2 请求即使在延迟窗口内被撤版，仍持有受理时的快照，
  按受理时的 v2 编号正常回包（`accepted_version_snapshot` 字段可审计）。

### 4. 延迟试算与权重查看

- `/score` 支持 `delay`（秒，服务端限制 0~30s），用于制造在途请求以演示撤版；
- `/status` 可查看在途请求（含版本、输入编号、已等待时长）与累计受理/拒绝计数；
- `/model/weights` 返回内存中各推理权重 ndarray 的形状、dtype 与 `nbytes`，并汇总总字节数。

### 5. 输出层分片：两个工作进程各持半片，预测与单机一致

输出层是词表维度的投影（`W2` 形状 `VOCAB_SIZE×HIDDEN`、`b2` 长度 `VOCAB_SIZE`），按规范编号
连续切成两片（20 个词元 → 各 10 个），由两个**独立 OS 进程**持有（compose 中的
`shard-a` / `shard-b`）。协调进程（Web）只保留 trunk（嵌入 + 前馈层）。

一次 `/score/sharded` 分片试算的流程：

1. 与单机同一套受理与编号换算（校验版本、自动补 `<bos>`、换算成规范编号）；
2. 协调端 trunk 前向得到共享隐状态 `hidden`（只算一次，原样发给两片）；
3. 两个分片**并发**在自己那段词表上算 logits，每片回传：
   - 至多 **K 条**候选（`canonical_id + logit`）；
   - **定长汇总量**（字段数与词表大小无关）：`logit_max`（片内最大 logit）、
     `exp_sum`（片内 `sum(exp(logit - logit_max))`）、`shard_size`；
4. 协调端仅凭定长汇总量在**整张词表**上重建数值稳定的 softmax：
   `m = max(各片 logit_max)`，`Z = Σ 片 exp_sum·exp(片 logit_max − m)`，
   `P(i) = exp(logit_i − m) / Z`；合并两片候选取**全局前 K**，
   同分按**规范编号升序**，最后换算成**请求版本编号**回包；
5. 回包同时附本进程单机重算的前 K 与逐位概率差，直接给出与单机的对照。

失败与超时语义：

- 每个请求带单调递增的 `call_id`，分片原样带回；协调端只接受与本次调用一致的回包；
- 任一分片连接失败 / HTTP 错误 / 回包非法 → `502`，超过**本次等待上限** → `504`，
  响应里的 `failed_shards` 明确指出分片（名、编号、原因），**本次不返回预测**；
- 超时后才抵达的回包进**迟到登记**（`/sharding/status` 可查、可清空）并直接丢弃，
  因 `call_id` 隔离，**不会混进任何重试**；
- 页面可设置任一分片的注入延迟（秒）、本次等待上限，以及让指定分片直接报错的失败注入。

分片权重同源：`app/model.py` 的 `build_output_weights()` 保证分片进程与单机完整版
使用同一随机种子、同一 RNG 调用顺序生成 `W2/b2`；分片进程只保留自己那段行切片
（`/shard/weights` 只见 `w2_shard/b2_shard`），不存在完整输出层。

## 目录结构

```
.
├── app/
│   ├── __init__.py
│   ├── vocab.py              # 两版词表、置换映射与启动自检
│   ├── model.py              # 纯 NumPy 小模型：trunk / 完整输出层 / 输出层分片
│   ├── shard_worker.py       # 分片工作进程 Flask 应用（只持半片输出层）
│   ├── shard_client.py       # 协调端：并发调用、等待上限、call_id 隔离、迟到登记
│   ├── sharding.py           # 分片编排：整表 softmax 重建、全局前 K、单机对照
│   ├── service.py            # Web 路由、版本开关、受理快照、单机/分片试算
│   ├── templates/index.html  # 试跑页
│   └── static/{app.js,style.css}
├── tests/
│   ├── selftest.py           # 单机端到端自测（7 个用例）
│   └── test_sharded.py       # 分片端到端自测（11 个用例，真实子进程）
├── run.py                    # Web/协调进程入口（threaded 开发服务器）
├── run_shard.py              # 分片工作进程入口：python run_shard.py --shard 0/1
├── requirements.txt
├── Dockerfile
└── docker-compose.yml        # shard-a + shard-b + lm-trial 三进程
```

## 用 Docker Compose 启动

```bash
docker compose up --build
# 打开 http://localhost:8000
```

compose 启动三个容器：`shard-a`（分片 0，规范编号 0..9）、`shard-b`（分片 1，
规范编号 10..19）通过健康检查后，`lm-trial`（Web/协调，端口 8000）再启动，
协调端经 compose 服务名 `http://shard-a:8101` / `http://shard-b:8101` 访问分片。
容器自带 healthcheck；停止用 `docker compose down`。

不使用容器时（需要 Python 3.11 并安装 `requirements.txt`），开三个终端：

```bash
pip install -r requirements.txt
python run_shard.py --shard 0 --port 8101   # 终端 1：分片 0
python run_shard.py --shard 1 --port 8102   # 终端 2：分片 1
SHARD_URLS="http://127.0.0.1:8101,http://127.0.0.1:8102" python run.py  # 终端 3
```

## HTTP 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 试跑页 |
| GET | `/health` | 健康检查与当前启用版本 |
| GET | `/vocab` | 两版编号对照表与 v2 置换表 |
| GET | `/model/info` | 模型结构信息 |
| GET | `/model/weights` | 单机内存推理权重字节数及逐数组明细 |
| GET | `/status` | 启用版本、在途请求、受理/拒绝计数 |
| POST | `/admin/v2` | 启用/撤下 v2，body：`{"enabled": true}` / `false` |
| POST | `/score` | 单机试算，body 见下 |
| POST | `/score/sharded` | 分片试算（两个工作进程），body 见下 |
| GET | `/sharding/status` | 分片端点、健康检查与迟到回包登记 |
| POST | `/sharding/late/clear` | 清空迟到回包登记 |
| GET | `http://<分片>/health` `/shard/info` `/shard/weights` | 分片工作进程自查 |
| POST | `http://<分片>/shard/score` | 分片内部接口（一般由协调端调用） |

`/score` 请求体：

```json
{ "version": "v2", "input_ids": [19, 1], "delay": 0 }
```

- `version`：`v1` 或 `v2`；`input_ids`：该版本编号的前缀序列（自动补 `<bos>`）；
- `delay`：可选，推理前等待秒数（0~30），用于演示撤版。

回包中每行包含 `token_id`（**请求版本编号**）、`canonical_id`（规范编号）、
`token`、`role`、`logit`、`score`。

`/score/sharded` 请求体：

```json
{
  "version": "v1",
  "input_ids": [4, 5, 6],
  "top_k": 5,
  "timeout": 5,
  "shard_delays": {"0": 0, "1": 0},
  "fail_shards": []
}
```

- `top_k`：`1..20`，每片最多回 K 条、全局取前 K；`timeout`：本次等待上限（0.05~30 秒）；
- `shard_delays`：可选，给指定分片注入延迟（演示超时）；`fail_shards`：可选，
  让指定分片直接报错（演示失败定位）。

成功回包含 `call_id`、两片的定长汇总量（`shards[].logit_max/exp_sum/shard_size`）、
`top_k_scores`（全局前 K，含 `token_id` 请求版本编号、`from_shard` 来源分片）、
`single_machine_top_k`（同进程单机对照）与 `consistency`（名次是否一致、概率最大差）。
失败回包：`502`（分片失败）或 `504`（超时），`failed_shards` 指出分片且无预测字段。

## 自测

```bash
python -m unittest tests.selftest tests.test_sharded -v
```

- `tests/selftest.py`（7 例）：置换合法性、两版同串词逐词得分一致且回包编号正确、
  撤版后新 v2 请求 409 / v1 不受影响、在途 v2 请求撤版后仍按受理编号回包、
  权重字节汇总、输入校验等。
- `tests/test_sharded.py`（11 例）：以**真实子进程**启动两个 `run_shard.py` 分片，
  覆盖分片区间覆盖整表、分片只持输出层切片、分片 logits 与单机同源、
  分片全局前 K 与单机逐位一致、回包用请求版本编号、K 边界与同分规范编号排序、
  超时 504 指出分片且不返回预测、失败注入 502、超时后重试成功且迟到回包被隔离、
  撤版 409 与参数校验。

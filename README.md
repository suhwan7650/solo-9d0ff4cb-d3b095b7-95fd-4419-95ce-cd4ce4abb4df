# 双编号词元 · NumPy 小模型本地试跑

终端升级后换了词元编号，但两版终端必须共用**同一个语言模型**。本项目用 Flask 提供本地试跑页，
内置一个纯 NumPy 的小模型，并提供两版词表：

- **v1（旧版）**：编号即模型内部的“规范编号”，永远启用；
- **v2（新版）**：词项集合、特殊词角色（`<pad>/<bos>/<eos>/<unk>`）与 v1 完全一致，
  **唯一区别是编号被重排**（一个固定置换，见 `app/vocab.py`），可在页面上启用/撤下。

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

## 目录结构

```
.
├── app/
│   ├── __init__.py
│   ├── vocab.py              # 两版词表、置换映射与启动自检
│   ├── model.py              # 纯 NumPy 小模型（词嵌入/位置嵌入/前馈/输出投影）
│   ├── service.py            # Flask 路由、版本开关、受理快照、延迟试算
│   ├── templates/index.html  # 试跑页
│   └── static/{app.js,style.css}
├── tests/selftest.py         # unittest 端到端自测（7 个用例）
├── run.py                    # 本地入口（threaded 开发服务器）
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

## 用 Docker Compose 启动

```bash
docker compose up --build
# 打开 http://localhost:8000
```

容器自带 healthcheck；停止用 `docker compose down`。

不使用容器时（需要 Python 3.11 并安装 `requirements.txt`）：

```bash
pip install -r requirements.txt
python run.py
```

## HTTP 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 试跑页 |
| GET | `/health` | 健康检查与当前启用版本 |
| GET | `/vocab` | 两版编号对照表与 v2 置换表 |
| GET | `/model/info` | 模型结构信息 |
| GET | `/model/weights` | 内存推理权重字节数及逐数组明细 |
| GET | `/status` | 启用版本、在途请求、受理/拒绝计数 |
| POST | `/admin/v2` | 启用/撤下 v2，body：`{"enabled": true}` / `false` |
| POST | `/score` | 试算，body 见下 |

`/score` 请求体：

```json
{ "version": "v2", "input_ids": [19, 1], "delay": 0 }
```

- `version`：`v1` 或 `v2`；`input_ids`：该版本编号的前缀序列（自动补 `<bos>`）；
- `delay`：可选，推理前等待秒数（0~30），用于演示撤版。

回包中每行包含 `token_id`（**请求版本编号**）、`canonical_id`（规范编号）、
`token`、`role`、`logit`、`score`。

## 自测

```bash
python -m unittest tests.selftest -v
```

覆盖：置换合法性、两版同串词逐词得分一致且回包编号正确、撤版后新 v2 请求 409 /
v1 不受影响、在途 v2 请求撤版后仍按受理编号回包、权重字节汇总、输入校验等。

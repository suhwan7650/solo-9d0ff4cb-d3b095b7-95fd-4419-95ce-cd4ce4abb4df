// 双编号试跑页前端逻辑（原生 JS，无构建依赖）

const $ = (id) => document.getElementById(id);

async function getJSON(url) {
  const resp = await fetch(url);
  return resp.json();
}

async function postJSON(url, body) {
  const resp = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await resp.json();
  if (!resp.ok) {
    const err = new Error(data.error || `HTTP ${resp.status}`);
    err.status = resp.status;
    err.data = data;
    throw err;
  }
  return data;
}

function fmtBytes(n) {
  return `${n} B（约 ${(n / 1024).toFixed(2)} KiB）`;
}

async function refreshStatus() {
  const [status, weights] = await Promise.all([getJSON("/status"), getJSON("/model/weights")]);
  $("enabled-versions").textContent = status.enabled_versions.join(", ");
  $("weight-bytes").textContent = fmtBytes(weights.total_bytes);
  $("accepted-counts").textContent = JSON.stringify(status.accepted_counts);
  $("rejected-counts").textContent = JSON.stringify(status.rejected_counts);
  $("inflight").textContent = JSON.stringify(status.inflight, null, 2);
  return status;
}

async function loadVocab() {
  const data = await getJSON("/vocab");
  const tbody = $("vocab-table").querySelector("tbody");
  tbody.innerHTML = "";
  for (const e of data.entries) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${e.v1_id}</td><td>${e.v2_id}</td><td>${e.token}</td>` +
      `<td>${e.role ?? ""}</td>`;
    tbody.appendChild(tr);
  }
}

async function setV2(enabled) {
  const msg = $("admin-msg");
  msg.className = "msg";
  try {
    const data = await postJSON("/admin/v2", { enabled });
    msg.textContent = enabled
      ? `v2 已启用（changed=${data.changed}）`
      : `v2 已撤下（changed=${data.changed}，在途 v2 请求 ${data.inflight_v2} 个仍会回包）`;
  } catch (e) {
    msg.className = "msg err";
    msg.textContent = e.message;
  }
  await refreshStatus();
}

$("btn-enable").addEventListener("click", () => setV2(true));
$("btn-disable").addEventListener("click", () => setV2(false));
$("btn-refresh").addEventListener("click", refreshStatus);

$("score-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const meta = $("score-meta");
  meta.className = "msg";
  const version = $("version").value;
  const delay = parseFloat($("delay").value || "0") || 0;
  const inputIds = $("input-ids").value
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean)
    .map((s) => {
      if (!/^-?\d+$/.test(s)) throw new Error(`编号必须是整数：${s}`);
      return parseInt(s, 10);
    });

  try {
    const data = await postJSON("/score", { version, input_ids: inputIds, delay });
    meta.textContent =
      `请求 #${data.request_id}（${data.version}）｜输入词项：[${data.input_tokens.join(", ")}]` +
      `｜规范编号：[${data.canonical_input_ids.join(", ")}]｜延迟 ${data.delay_seconds}s`;
    const tbody = $("score-table").querySelector("tbody");
    tbody.innerHTML = "";
    for (const row of data.scores) {
      const tr = document.createElement("tr");
      tr.innerHTML =
        `<td>${row.token_id}</td><td>${row.canonical_id}</td><td>${row.token}</td>` +
        `<td>${row.role ?? ""}</td><td>${row.logit.toFixed(6)}</td><td>${row.score.toFixed(6)}</td>`;
      tbody.appendChild(tr);
    }
  } catch (e) {
    meta.className = "msg err";
    meta.textContent = `试算失败（HTTP ${e.status ?? "?"}）：${e.message}`;
    $("score-table").querySelector("tbody").innerHTML = "";
  }
  await refreshStatus();
});

// 撤版演示：延迟请求先受理 -> 撤版 -> 在途请求仍按 v2 回包 -> 新 v2 请求被拒
$("btn-demo").addEventListener("click", async () => {
  const log = $("demo-log");
  const lines = [];
  const say = (s) => { lines.push(s); log.textContent = lines.join("\n"); };

  try {
    await postJSON("/admin/v2", { enabled: true });
    say("① 已启用 v2。");

    // 先取词表，找 <bos> 后面随手两个普通词在两版下的编号，保证“同一串词”
    const vocab = await getJSON("/vocab");
    const theEntry = vocab.entries.find((e) => e.token === "the");
    const catEntry = vocab.entries.find((e) => e.token === "cat");

    const inflight = postJSON("/score", {
      version: "v2",
      input_ids: [theEntry.v2_id, catEntry.v2_id],
      delay: 5,
    });
    await new Promise((r) => setTimeout(r, 800)); // 等服务端受理
    say("② v2 延迟 5s 的请求已受理（查看“在途请求”）。");
    await refreshStatus();

    const off = await postJSON("/admin/v2", { enabled: false });
    say(`③ 已撤下 v2（在途 v2 请求 ${off.inflight_v2} 个）。`);

    const v2Result = await inflight;
    say(`④ 在途请求正常回包，仍用 v2 编号：输入 ${JSON.stringify(v2Result.input_ids)}，` +
      `返回行按 v2 编号 0..19 排列，首行编号=${v2Result.scores[0].token_id}。`);

    try {
      await postJSON("/score", {
        version: "v2",
        input_ids: [theEntry.v2_id],
        delay: 0,
      });
      say("⑤ 意外：撤版后的新 v2 请求竟然成功了？！");
    } catch (e) {
      say(`⑤ 撤版后的新 v2 请求被拒绝（HTTP ${e.status}）：${e.message}`);
    }

    const v1Result = await postJSON("/score", {
      version: "v1",
      input_ids: [theEntry.v1_id, catEntry.v1_id],
      delay: 0,
    });
    // 同一串词：把两版结果都按规范编号对齐后逐位比较
    const v1ByCanon = Object.fromEntries(v1Result.scores.map((r) => [r.canonical_id, r.score]));
    const v2ByCanon = Object.fromEntries(v2Result.scores.map((r) => [r.canonical_id, r.score]));
    const same = Object.keys(v1ByCanon).every((k) =>
      Math.abs(v1ByCanon[k] - v2ByCanon[k]) < 1e-12);
    say(`⑥ 同一串词 [the, cat] 在 v1/v2 下逐词得分一致：${same ? "是 ✓" : "否 ✗"}；` +
      `v1 请求始终可用（请求 #${v1Result.request_id}）。`);

    await postJSON("/admin/v2", { enabled: true });
    say("⑦ 演示结束，已恢复启用 v2。");
  } catch (e) {
    say(`演示异常：${e.message}`);
  }
  await refreshStatus();
});

refreshStatus();
loadVocab();

// ============ 输出层分片试算 ============

function parseIdList(text) {
  return text
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean)
    .map((s) => {
      if (!/^-?\d+$/.test(s)) throw new Error(`编号必须是整数：${s}`);
      return parseInt(s, 10);
    });
}

async function refreshShardStatus() {
  const data = await getJSON("/sharding/status");
  const health = data.health
    .map((h) => `${h.shard}=${h.ok ? "ok" : "异常"}`)
    .join(" | ");
  $("shard-health").textContent = health;
  $("shard-late-count").textContent = String(data.late_responses.length);
  return data;
}

function renderSharded(data) {
  const meta = $("sharded-meta");
  meta.className = "msg";
  const c = data.consistency;
  meta.textContent =
    `调用 #${data.call_id}（${data.version}）｜输入词项：[${data.input_tokens.join(", ")}]` +
    `｜规范编号：[${data.canonical_input_ids.join(", ")}]｜K=${data.top_k}` +
    `｜等待上限 ${data.timeout_seconds}s，实际 ${data.elapsed_seconds}s` +
    `｜与单机对照：名次${c.order_match ? "一致 ✓" : "不一致 ✗"}，` +
    `概率最大差 ${c.max_abs_score_diff.toExponential(2)}`;

  const tbody = $("sharded-table").querySelector("tbody");
  tbody.innerHTML = "";
  for (const row of data.top_k_scores) {
    const tr = document.createElement("tr");
    tr.innerHTML =
      `<td>${row.rank}</td><td>${row.token_id}</td><td>${row.canonical_id}</td>` +
      `<td>${row.token}</td><td>${row.role ?? ""}</td>` +
      `<td>${row.logit.toFixed(6)}</td><td>${row.score.toFixed(6)}</td>` +
      `<td>分片 ${row.from_shard}</td>`;
    tbody.appendChild(tr);
  }

  $("sharded-shards").textContent = JSON.stringify(
    data.shards.map((s) => ({
      shard: s.shard,
      range: `[${s.canon_start}, ${s.canon_end})`,
      shard_size: s.shard_size,
      logit_max: Number(s.logit_max.toFixed(9)),
      exp_sum: Number(s.exp_sum.toFixed(9)),
      candidates_returned: s.candidates_returned,
      delay_seconds: s.delay_seconds,
    })),
    null,
    2
  );

  const shardIds = data.top_k_scores.map((r) => r.canonical_id);
  const singleIds = data.single_machine_top_k.map((r) => r.canonical_id);
  const diffs = data.top_k_scores.map((r, i) => {
    const s = data.single_machine_top_k[i];
    return Math.abs(r.score - s.score);
  });
  $("sharded-compare").textContent = JSON.stringify(
    {
      全局前K规范编号: shardIds,
      单机前K规范编号: singleIds,
      编号顺序一致: JSON.stringify(shardIds) === JSON.stringify(singleIds),
      逐位概率最大绝对差: Math.max(...diffs),
      整表重建概率和: data.reconstructed_prob_total,
      全局log_partition: data.global_log_partition,
    },
    null,
    2
  );
}

async function submitSharded(overrides = {}) {
  const version = overrides.version ?? $("sh-version").value;
  const inputIds = overrides.input_ids ?? parseIdList($("sh-input-ids").value);
  const topK = overrides.top_k ?? parseInt($("sh-top-k").value, 10);
  const timeout = overrides.timeout ?? parseFloat($("sh-timeout").value);
  const shardDelays = overrides.shard_delays ?? {
    0: parseFloat($("sh-delay-0").value || "0") || 0,
    1: parseFloat($("sh-delay-1").value || "0") || 0,
  };
  const failSel = overrides.fail_shards ? overrides.fail_shards.join(",") : $("sh-fail").value;
  const failShards = failSel === "" ? [] : [parseInt(failSel, 10)];

  return postJSON("/score/sharded", {
    version,
    input_ids: inputIds,
    top_k: topK,
    timeout,
    shard_delays: shardDelays,
    fail_shards: failShards,
  });
}

$("sharded-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  try {
    const data = await submitSharded();
    renderSharded(data);
  } catch (e) {
    const meta = $("sharded-meta");
    meta.className = "msg err";
    const failed = (e.data && e.data.failed_shards) || [];
    const detail = failed
      .map((f) => `${f.shard}(index=${f.shard_index}, ${f.reason})`)
      .join("；");
    meta.textContent =
      `分片试算失败（HTTP ${e.status ?? "?"}）：${e.message}` +
      (detail ? `｜失败分片：${detail}｜本次未返回预测` : "");
    $("sharded-table").querySelector("tbody").innerHTML = "";
  }
  await refreshShardStatus();
});

$("btn-shard-refresh").addEventListener("click", refreshShardStatus);
$("btn-shard-clear-late").addEventListener("click", async () => {
  await postJSON("/sharding/late/clear", {});
  await refreshShardStatus();
});

// 一键演示：① 正常试算与单机对照 ② 超时不返回预测 ③ 重试成功且迟到回包被隔离
$("btn-shard-demo").addEventListener("click", async () => {
  const btn = $("btn-shard-demo");
  if (btn.disabled) return;
  btn.disabled = true;
  const log = $("shard-demo-log");
  const lines = [];
  const say = (s) => {
    lines.push(s);
    log.textContent = lines.join("\n");
  };
  try {
    await postJSON("/sharding/late/clear", {});
    const ids = parseIdList($("sh-input-ids").value);

    // ① 正常分片试算，并与单机 /score 逐位对照
    const ok = await submitSharded({
      input_ids: ids,
      top_k: 5,
      timeout: 5,
      shard_delays: { 0: 0, 1: 0 },
    });
    const single = await postJSON("/score", {
      version: $("sh-version").value,
      input_ids: ids,
      delay: 0,
    });
    const singleByCanon = Object.fromEntries(
      single.scores.map((r) => [r.canonical_id, r.score])
    );
    const fullMatch = ok.top_k_scores.every(
      (r) => Math.abs(r.score - singleByCanon[r.canonical_id]) < 1e-12
    );
    say(
      `① 正常试算：全局前K=${JSON.stringify(ok.top_k_scores.map((r) => r.canonical_id))}，` +
        `与单机 /score 逐位概率一致：${fullMatch ? "是 ✓" : "否 ✗"}，` +
        `最大差=${ok.consistency.max_abs_score_diff.toExponential(2)}`
    );

    // ② 给分片 1 注入超过等待上限的延迟 -> 超时，指出分片，不返回预测
    try {
      await submitSharded({
        input_ids: ids,
        top_k: 5,
        timeout: 0.8,
        shard_delays: { 0: 0, 1: 2 },
      });
      say("② 意外：超时场景竟然成功了？！");
    } catch (e) {
      const failed = (e.data && e.data.failed_shards) || [];
      say(
        `② 超时（等待上限 0.8s，分片1 延迟 2s）：HTTP ${e.status}，` +
          `失败分片=${JSON.stringify(failed)}；本次未返回预测。`
      );
    }

    // 等待迟到回包回到协调端并被登记（分片 1 约在超时后 1.2s 返回）
    await new Promise((r) => setTimeout(r, 2500));
    let status = await refreshShardStatus();
    say(
      `③ 迟到回包登记数=${status.late_responses.length}（call_id=` +
        `${status.late_responses.map((x) => x.call_id).join(",") || "-"}），已被丢弃。`
    );

    // ④ 立即重试（无延迟）：必须成功，且结果不被上一轮迟到回包污染
    const retry = await submitSharded({
      input_ids: ids,
      top_k: 5,
      timeout: 5,
      shard_delays: { 0: 0, 1: 0 },
    });
    const retryIds = JSON.stringify(retry.top_k_scores.map((r) => r.canonical_id));
    const firstIds = JSON.stringify(ok.top_k_scores.map((r) => r.canonical_id));
    say(
      `④ 超时后重试成功：call_id=${retry.call_id}，前K=${retryIds}，` +
        `与首轮一致：${retryIds === firstIds ? "是 ✓" : "否 ✗"}；迟到回包未混入。`
    );

    // ⑤ 失败注入：分片 0 直接报错，同样不返回预测并指出分片
    try {
      await submitSharded({
        input_ids: ids,
        top_k: 3,
        timeout: 5,
        fail_shards: [0],
      });
      say("⑤ 意外：失败注入场景竟然成功了？！");
    } catch (e) {
      const failed = (e.data && e.data.failed_shards) || [];
      say(`⑤ 注入分片0故障：HTTP ${e.status}，失败分片=${JSON.stringify(failed)}，未返回预测。`);
    }

    status = await refreshShardStatus();
    say(`⑥ 演示结束，迟到登记仍为 ${status.late_responses.length} 条（可手动清空）。`);
  } catch (e) {
    say(`演示异常：${e.message}`);
  } finally {
    btn.disabled = false;
  }
});

refreshShardStatus();

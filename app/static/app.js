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

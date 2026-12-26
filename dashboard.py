#!/usr/bin/env python3
"""ForkMind v1.5 Zero-Dependency Real-Time Monitoring Dashboard & SSE Playground (`/ui`)."""
from __future__ import annotations

DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>ForkMind — Monolithic MLX Engine Dashboard</title>
<style>
  :root {
    --bg: #0b0e14;
    --panel: #131823;
    --panel-2: #192030;
    --border: rgba(255, 255, 255, 0.08);
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #58a6ff;
    --green: #3fb950;
    --amber: #d29922;
    --purple: #a371f7;
    --red: #f85149;
    --radius: 14px;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 24px; background: radial-gradient(circle at top right, #131c31 0%, var(--bg) 55%);
    color: var(--text); font-family: var(--sans); line-height: 1.5; min-height: 100vh;
  }
  .wrap { max-width: 1220px; margin: 0 auto; display: grid; gap: 18px; }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
    padding: 16px 20px; background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius);
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--green); box-shadow: 0 0 12px var(--green); }
  h1 { margin: 0; font-size: 20px; font-weight: 700; letter-spacing: -0.02em; }
  .sub { font-size: 12px; color: var(--muted); font-family: var(--mono); }
  .pills { display: flex; flex-wrap: wrap; gap: 8px; }
  .pill {
    font-size: 11px; font-family: var(--mono); padding: 4px 10px; border-radius: 999px;
    background: var(--panel-2); border: 1px solid var(--border); color: var(--muted);
  }
  .pill.on { color: var(--green); border-color: rgba(63, 185, 80, 0.35); background: rgba(63, 185, 80, 0.08); }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius); padding: 16px 18px;
    display: flex; flex-direction: column; gap: 6px;
  }
  .label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
  .val { font-size: 26px; font-weight: 700; font-family: var(--mono); letter-spacing: -0.03em; }
  .meta { font-size: 12px; color: var(--muted); font-family: var(--mono); }
  .accent { color: var(--accent); }
  .green { color: var(--green); }
  .purple { color: var(--purple); }
  .amber { color: var(--amber); }
  .play {
    background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius); padding: 18px 20px;
    display: grid; gap: 12px;
  }
  .controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  select, input[type="number"] {
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 10px; font-size: 12px; font-family: var(--mono);
  }
  textarea {
    width: 100%; min-height: 76px; resize: vertical; background: var(--panel-2); color: var(--text);
    border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; font-family: var(--sans); font-size: 14px;
  }
  button {
    background: var(--accent); color: #08111e; border: none; border-radius: 8px; padding: 8px 18px;
    font-weight: 700; font-size: 13px; cursor: pointer;
  }
  button:disabled { opacity: 0.5; cursor: wait; }
  pre.out {
    margin: 0; min-height: 110px; max-height: 360px; overflow: auto; white-space: pre-wrap; word-break: break-word;
    background: #080b10; border: 1px solid var(--border); border-radius: 10px; padding: 14px;
    font-family: var(--mono); font-size: 13px; color: #dbe7f3;
  }
  .bar { display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; font-family: var(--mono); color: var(--muted); }
  .endpoints { font-size: 12px; font-family: var(--mono); color: var(--muted); display: flex; flex-wrap: wrap; gap: 12px; }
  code { background: var(--panel-2); padding: 2px 6px; border-radius: 6px; color: var(--accent); }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <div class="dot" id="dot"></div>
      <div>
        <h1>ForkMind <span id="ver" class="accent">v2.0</span></h1>
        <div class="sub" id="model-info">Connecting...</div>
      </div>
    </div>
    <div class="pills" id="pills"></div>
  </header>

  <section class="grid">
    <div class="card">
      <div class="label">Continuous Batching</div>
      <div class="val accent" id="k-batch">0 / 8</div>
      <div class="meta" id="m-batch">peak=0 | steps=0</div>
    </div>
    <div class="card">
      <div class="label">DFlash-2 Speculative</div>
      <div class="val green" id="k-dflash">0.00 tok/cyc</div>
      <div class="meta" id="m-dflash">batched_df=0 | solo=0</div>
    </div>
    <div class="card">
      <div class="label">Prefix KV Cache (RAM+SSD)</div>
      <div class="val purple" id="k-kv">0 saved</div>
      <div class="meta" id="m-kv">ram_hits=0 | ssd_hits=0</div>
    </div>
    <div class="card">
      <div class="label">Zero-Copy Engram</div>
      <div class="val amber" id="k-engram">0.0% fire</div>
      <div class="meta" id="m-engram">boosts=0 | seen=0</div>
    </div>
    <div class="card">
      <div class="label">3-Tier Knowledge Rescue</div>
      <div class="val" id="k-rescue">0 rescued</div>
      <div class="meta" id="m-rescue">udr=0 | web=0 | peer=0</div>
    </div>
    <div class="card">
      <div class="label">Priority Queue</div>
      <div class="val" id="k-queue">0 queued</div>
      <div class="meta" id="m-queue">jumps=0 | done=0</div>
    </div>
    <div class="card">
      <div class="label">4-Model Swarm Council</div>
      <div class="val accent" id="k-council">0 runs</div>
      <div class="meta" id="m-council">judge=- | swarm=-</div>
    </div>
    <div class="card">
      <div class="label" style="display:flex; justify-content:space-between; align-items:center;">
        <span>MemT / Sleep Memory</span>
        <button id="btn-sleep" style="padding:3px 9px; font-size:11px; border-radius:6px;">Run Sleep</button>
      </div>
      <div class="val green" id="k-mem">0 cards</div>
      <div class="meta" id="m-mem">pending=0 | sleeps=0</div>
    </div>
  </section>

  <section class="play">
    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
      <strong>Live SSE Playground</strong>
      <div class="endpoints">
        <span>OpenAI: <code>/v1/chat/completions</code> <code>/v1/responses</code> <code>/v1/embeddings</code></span>
        <span>Anthropic: <code>/v1/messages</code></span>
        <span>Stats: <code>/v1/stats</code></span>
      </div>
    </div>
    <div class="controls">
      <select id="sel-model">
        <option value="forkmind">forkmind (auto)</option>
        <option value="forkmind-fast">forkmind-fast</option>
        <option value="forkmind-engram">forkmind-engram</option>
        <option value="forkmind-udr">forkmind-udr</option>
        <option value="forkmind-deep">forkmind-deep</option>
        <option value="forkmind-council">forkmind-council (Swarm)</option>
      </select>
      <select id="sel-preset">
        <option value="auto" selected>preset: auto</option>
        <option value="fast">preset: fast</option>
        <option value="code">preset: code</option>
        <option value="verify">preset: verify</option>
        <option value="lite">preset: lite (10.5GB)</option>
      </select>
      <label class="sub"><input id="chk-mem" type="checkbox" /> use_memory</label>
      <select id="sel-prio">
        <option value="high">priority: high</option>
        <option value="normal" selected>priority: normal</option>
        <option value="low">priority: low</option>
      </select>
      <select id="sel-engram">
        <option value="entropy" selected>engram: entropy</option>
        <option value="always">engram: always</option>
        <option value="off">engram: off</option>
      </select>
      <select id="sel-rescue">
        <option value="auto" selected>rescue: auto</option>
        <option value="on">rescue: on</option>
        <option value="off">rescue: off</option>
      </select>
      <label class="sub">max_tokens <input id="inp-max" type="number" value="256" min="16" max="2048" style="width:78px;" /></label>
      <button id="btn-send">Run Stream</button>
    </div>
    <textarea id="inp-prompt" placeholder="Ask anything... (Ctrl/Cmd + Enter to send)">Pythonでクイックソートを簡潔に実装してください。</textarea>
    <pre class="out" id="out-box">Ready.</pre>
    <div class="bar" id="out-meta">Waiting for request...</div>
  </section>
</div>
<script>
const $ = (id) => document.getElementById(id);
const fmtNum = (n) => Number(n || 0).toLocaleString();

async function poll() {
  try {
    const r = await fetch("/health");
    const d = await r.json();
    $("dot").style.background = "var(--green)";
    $("ver").textContent = d.engine || "ForkMind";
    $("model-info").textContent = `${d.served_model}  •  family=${d.model_family}  •  H=${d.hidden_size}`;

    const pills = [
      ["DFlash-2", d.dflash_enabled],
      ["Batching", d.batch_stats && d.batch_stats.batching_supported],
      ["Engram", d.engram_enabled],
      ["SearXNG", Boolean(d.search_url)],
      ["Peer", Boolean(d.peer_oracle)],
      ["Judge", Boolean(d.council_judge && d.council_judge !== "self")],
      ["Swarm", Boolean(d.swarm_peer)],
      ["MemT", Boolean(d.memory_stats)],
      ["SSD-KV", Boolean(d.cache_dir)],
      ["Embed", Boolean(d.embed_model)],
      ["Vision", Boolean(d.vision_supported)],
    ];
    $("pills").innerHTML = pills.map(([k, on]) => `<span class="pill ${on ? "on" : ""}">${k}: ${on ? "ON" : "OFF"}</span>`).join("");

    const bs = d.batch_stats || {};
    $("k-batch").textContent = `${d.active_batch_size || 0} / ${bs.max_batch_size || 1}`;
    $("m-batch").textContent = `peak=${bs.peak_batch_size || 0} | steps=${fmtNum(bs.batched_decode_steps)}`;

    const es = d.stats || {};
    const cyc = es.dflash_cycles || 0;
    const acc = es.dflash_accepted_tokens || 0;
    const tau = cyc > 0 ? (acc / cyc).toFixed(2) : "0.00";
    $("k-dflash").textContent = `${tau} tok/cyc`;
    $("m-dflash").textContent = `batched_df=${fmtNum(bs.batched_dflash_tokens)} | solo=${fmtNum(bs.dflash_single_steps)}`;

    $("k-kv").textContent = `${fmtNum(es.total_saved_prefill_tokens)} saved`;
    $("m-kv").textContent = `ram=${d.prefix_cache_entries || 0} hits=${fmtNum(es.prefix_cache_hits)} | ssd_hits=${fmtNum(es.disk_cache_hits)}`;

    const eg = d.engram_stats || {};
    const seen = eg.engram_tokens_seen || 0;
    const fired = eg.engram_tokens_fired || 0;
    const fpct = seen > 0 ? ((100 * fired) / seen).toFixed(1) : "0.0";
    $("k-engram").textContent = `${fpct}% fire`;
    $("m-engram").textContent = `boosts=${fmtNum(eg.engram_entropy_boosts)} | seen=${fmtNum(seen)}`;

    const rs = d.rescue_stats || {};
    $("k-rescue").textContent = `${fmtNum(rs.rescue_triggered)} rescued`;
    $("m-rescue").textContent = `udr=${rs.rescue_udr_hits || 0} | web=${rs.rescue_web_hits || 0} | peer=${rs.rescue_peer_hits || 0}`;

    $("k-queue").textContent = `${d.queue_depth || 0} queued`;
    $("m-queue").textContent = `jumps=${bs.priority_jumps || 0} | done=${fmtNum(bs.total_jobs_completed)}`;

    const cs = d.council_stats || {};
    $("k-council").textContent = `${fmtNum(cs.council_runs)} runs`;
    $("m-council").textContent = `judge=${d.council_judge || "self"} | swarm=${d.swarm_peer || "off"} | fast=${cs.council_verified_fastpaths || 0}`;

    const ms = d.memory_stats || {};
    $("k-mem").textContent = `${fmtNum(ms.cards_total)} cards`;
    $("m-mem").textContent = `pending=${ms.episodes_pending || 0} | sleeps=${ms.sleep_runs || 0} | recalls=${ms.recalls || 0}`;
  } catch (e) {
    $("dot").style.background = "var(--red)";
  }
}

async function runSleep() {
  $("btn-sleep").disabled = true;
  $("out-meta").textContent = "Running MemT/Sleep consolidation...";
  try {
    const r = await fetch("/v1/memory/sleep", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ force: false }),
    });
    const d = await r.json();
    $("out-meta").textContent = `Sleep: status=${d.status} | consolidated=${d.episodes_consolidated || 0} | cards=${d.cards_total || 0} | ${d.elapsed_sec || 0}s`;
  } catch (e) {
    $("out-meta").textContent = `Sleep error: ${e}`;
  } finally {
    $("btn-sleep").disabled = false;
    poll();
  }
}

async function sendPrompt() {
  const prompt = $("inp-prompt").value.trim();
  if (!prompt) return;
  $("btn-send").disabled = true;
  $("out-box").textContent = "";
  $("out-meta").textContent = "Streaming...";
  const t0 = performance.now();
  let ttft = null;
  try {
    const resp = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-ForkMind-Priority": $("sel-prio").value },
      body: JSON.stringify({
        model: $("sel-model").value,
        preset: $("sel-model").value === "forkmind-council" ? $("sel-preset").value : undefined,
        use_memory: $("chk-mem").checked,
        messages: [{ role: "user", content: prompt }],
        max_tokens: Number($("inp-max").value) || 256,
        temperature: 0.0,
        stream: $("sel-model").value !== "forkmind-council",
        engram: $("sel-engram").value,
        rescue: $("sel-rescue").value,
      }),
    });
    const ct = resp.headers.get("content-type") || "";
    if (ct.includes("application/json")) {
      const obj = await resp.json();
      const txt = obj.choices && obj.choices[0] && obj.choices[0].message && obj.choices[0].message.content || JSON.stringify(obj);
      $("out-box").textContent = txt;
      const elapsed = ((performance.now() - t0) / 1000).toFixed(2);
      const fm = obj.forkmind_meta || obj.forkmind_council || {};
      $("out-meta").textContent = `elapsed=${elapsed}s | preset=${fm.preset || "-"} | judge=${fm.judge || "-"} | branches=${fm.branches || "-"}`;
      return;
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    let lastMeta = null;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop();
      for (const ln of lines) {
        if (!ln.startsWith("data: ")) continue;
        const body = ln.slice(6).trim();
        if (body === "[DONE]") continue;
        const ev = JSON.parse(body);
        const delta = ev.choices && ev.choices[0] && ev.choices[0].delta || {};
        const txt = delta.content || delta.reasoning_content || "";
        if (txt) {
          if (ttft === null) ttft = (performance.now() - t0).toFixed(1);
          $("out-box").textContent += txt;
        }
        if (ev.forkmind_meta) lastMeta = ev.forkmind_meta;
      }
    }
    const elapsed = ((performance.now() - t0) / 1000).toFixed(2);
    const m = lastMeta || {};
    $("out-meta").textContent = `elapsed=${elapsed}s | TTFT=${ttft || "-"}ms | tok/s=${m.tok_per_sec || "-"} | cached=${m.cached_tokens || 0} | batched=${Boolean(m.batched)} | rescue=${m.rescue_source || "none"}`;
  } catch (e) {
    $("out-box").textContent = `Error: ${e}`;
  } finally {
    $("btn-send").disabled = false;
    poll();
  }
}

$("btn-send").addEventListener("click", sendPrompt);
$("btn-sleep").addEventListener("click", runSleep);
$("inp-prompt").addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") sendPrompt();
});
poll();
setInterval(poll, 1500);
</script>
</body>
</html>
"""
